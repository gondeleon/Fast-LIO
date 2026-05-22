#!/usr/bin/env python3
"""
Export Spark/Fast-LIO ROS 2 /path output to the same CSV convention used by the
basic ICP LiDAR odometry + BEV basemap notebook.

Outputs:
  - trajectory_sensor_pose.csv
  - pair_transforms.csv
  - fastlio_path_raw_local.csv
  - config_effective.json

Main convention:
  T_used_forward_json = T_ref_curr = inv(T_map_ref) @ T_map_curr
  T_map_curr = T_map_ref @ T_used_forward_json

This matches the existing notebook logic:
  T_map_sensor = T_map_sensor @ T_used_forward

Run inside a ROS 2 environment, for example:
  source /opt/ros/humble/setup.bash
  python3 export_fastlio_path_to_csv.py --bag fastlio_outputs_0.mcap --storage-id mcap --output-dir fastlio_export --lidar-dir data/points
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Basic SE(2)/SE(3) utilities
# -----------------------------------------------------------------------------

def wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def guess_timestamp_scale_to_seconds(values: Sequence[float]) -> float:
    vals = np.asarray(list(values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    vmax = float(np.max(np.abs(vals)))
    if vmax > 1e17:
        return 1e-9      # nanoseconds
    if vmax > 1e14:
        return 1e-6      # microseconds
    if vmax > 1e11:
        return 1e-3      # milliseconds
    return 1.0           # seconds


def path_timestamp_seconds(path: Path) -> float:
    raw = float(path.stem)
    return raw * guess_timestamp_scale_to_seconds([raw])


def stamp_to_sec(stamp) -> Optional[float]:
    """Return None when a ROS stamp is empty/zero."""
    if stamp is None:
        return None
    sec = int(getattr(stamp, "sec", 0))
    nsec = int(getattr(stamp, "nanosec", 0))
    if sec == 0 and nsec == 0:
        return None
    return float(sec) + 1e-9 * float(nsec)


def quat_xyzw_to_R(x: float, y: float, z: float, w: float) -> np.ndarray:
    q = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if not np.isfinite(n) or n <= 0.0:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array([
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy)],
        [2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
        [2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)],
    ], dtype=np.float64)


def pose_msg_to_T_map_body(pose_msg) -> np.ndarray:
    p = pose_msg.position
    q = pose_msg.orientation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_R(q.x, q.y, q.z, q.w)
    T[0, 3] = float(p.x)
    T[1, 3] = float(p.y)
    T[2, 3] = float(p.z)
    return T


def pose2_to_T(dx: float, dy: float, yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 3] = float(dx)
    T[1, 3] = float(dy)
    return T


def enforce_se2_from_T(T: np.ndarray) -> np.ndarray:
    """Project an SE(3) pose to planar SE(2), preserving x/y and yaw."""
    yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
    return pose2_to_T(float(T[0, 3]), float(T[1, 3]), yaw)


def T_to_dxdy_yaw(T: np.ndarray) -> Tuple[float, float, float]:
    dx = float(T[0, 3])
    dy = float(T[1, 3])
    yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
    return dx, dy, yaw


def summarize_T(T: np.ndarray) -> Dict[str, float]:
    dx, dy, yaw = T_to_dxdy_yaw(T)
    return {
        "dx_m": dx,
        "dy_m": dy,
        "yaw_deg": float(math.degrees(yaw)),
        "trans_norm_m": float(math.hypot(dx, dy)),
    }


# -----------------------------------------------------------------------------
# Config written for compatibility with the BEV notebook
# -----------------------------------------------------------------------------

@dataclass
class CloudConfig:
    min_range_m: float = 2.0
    max_range_m: float = 150.0
    min_z_m: float = -2.0
    max_z_m: float = 3.0
    voxel_size_m: float = 0.4
    max_points: int = 30000
    remove_radius_outlier: bool = False
    outlier_radius_m: float = 1.0
    outlier_min_neighbors: int = 6


# -----------------------------------------------------------------------------
# ROS 2 bag reading
# -----------------------------------------------------------------------------

def read_path_poses_from_bag(
    bag_uri: Path,
    storage_id: str,
    path_topic: str,
    mode: str,
) -> pd.DataFrame:
    """Read poses from nav_msgs/msg/Path.

    Default mode is last_pose_each_message. This is robust for /path topics that
    repeatedly publish the full accumulated path: each message contributes only
    its newest pose, timestamped with the pose stamp, Path header stamp, or bag
    receive time, in that order.
    """
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except Exception as e:
        raise RuntimeError(
            "Could not import ROS 2 Python modules. Run this script inside a sourced ROS 2 environment, e.g.\n"
            "  source /opt/ros/humble/setup.bash\n"
            f"Original import error: {type(e).__name__}: {e}"
        ) from e

    bag_uri = Path(bag_uri)
    storage_options = rosbag2_py.StorageOptions(uri=str(bag_uri), storage_id=str(storage_id))
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")

    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if path_topic not in topic_types:
        available = "\n  ".join(sorted(topic_types))
        raise KeyError(f"Topic {path_topic!r} not found in bag. Available topics:\n  {available}")
    if topic_types[path_topic] != "nav_msgs/msg/Path":
        raise TypeError(f"Topic {path_topic!r} has type {topic_types[path_topic]!r}, expected 'nav_msgs/msg/Path'.")

    PathMsg = get_message(topic_types[path_topic])

    rows: List[Dict[str, object]] = []
    longest_msg = None
    longest_bag_t_nsec = None

    while reader.has_next():
        topic, data, bag_t_nsec = reader.read_next()
        if topic != path_topic:
            continue

        msg = deserialize_message(data, PathMsg)
        if not getattr(msg, "poses", None):
            continue

        if longest_msg is None or len(msg.poses) > len(longest_msg.poses):
            longest_msg = msg
            longest_bag_t_nsec = int(bag_t_nsec)

        if mode == "last_pose_each_message":
            ps = msg.poses[-1]
            t_s = stamp_to_sec(ps.header.stamp)
            if t_s is None:
                t_s = stamp_to_sec(msg.header.stamp)
            if t_s is None:
                t_s = float(bag_t_nsec) * 1e-9

            T_abs = pose_msg_to_T_map_body(ps.pose)
            rows.append({
                "source_idx": len(rows),
                "t_s": float(t_s),
                "bag_t_s": float(bag_t_nsec) * 1e-9,
                "T_abs_json": json.dumps(T_abs.tolist()),
            })

    if mode == "longest_path_message":
        if longest_msg is None:
            raise RuntimeError(f"No poses found on {path_topic!r}.")
        rows = []
        fallback_t0 = float(longest_bag_t_nsec or 0) * 1e-9
        for i, ps in enumerate(longest_msg.poses):
            t_s = stamp_to_sec(ps.header.stamp)
            if t_s is None:
                # Last resort: use monotonic index time. This is OK for plotting shape,
                # but not for GPS synchronization.
                t_s = fallback_t0 + float(i) * 1e-3
            T_abs = pose_msg_to_T_map_body(ps.pose)
            rows.append({
                "source_idx": i,
                "t_s": float(t_s),
                "bag_t_s": float("nan"),
                "T_abs_json": json.dumps(T_abs.tolist()),
            })

    if not rows:
        raise RuntimeError(f"No poses found on {path_topic!r}.")

    df = pd.DataFrame(rows)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["t_s"]).copy()
    df = df.sort_values("t_s").reset_index(drop=True)

    # Remove duplicated timestamps, keeping the latest occurrence.
    df = df.drop_duplicates(subset=["t_s"], keep="last").sort_values("t_s").reset_index(drop=True)
    return df


# -----------------------------------------------------------------------------
# Pose normalization and interpolation
# -----------------------------------------------------------------------------

def add_local_se2_columns(df_abs: pd.DataFrame) -> pd.DataFrame:
    if len(df_abs) == 0:
        raise RuntimeError("Empty FAST-LIO pose table.")

    T0 = np.asarray(json.loads(df_abs.iloc[0]["T_abs_json"]), dtype=np.float64)
    T0_inv = np.linalg.inv(T0)

    rows = []
    for i, row in df_abs.iterrows():
        T_abs = np.asarray(json.loads(row["T_abs_json"]), dtype=np.float64)
        T_local_se3 = T0_inv @ T_abs
        T_local = enforce_se2_from_T(T_local_se3)
        x, y, yaw = T_to_dxdy_yaw(T_local)
        rows.append({
            "source_idx": int(row["source_idx"]),
            "t_s": float(row["t_s"]),
            "bag_t_s": float(row["bag_t_s"]),
            "x_m": float(x),
            "y_m": float(y),
            "yaw_deg": float(math.degrees(yaw)),
            "T_map_sensor_json": json.dumps(T_local.tolist()),
            "T_abs_json": row["T_abs_json"],
        })

    out = pd.DataFrame(rows)
    out = out.sort_values("t_s").reset_index(drop=True)
    return out


def interpolate_fastlio_to_lidar_frames(
    df_local: pd.DataFrame,
    lidar_dir: Path,
    suffix: str,
    stride: int,
    max_frames: Optional[int],
    time_offset_s: float,
    max_extrapolate_s: float,
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = sorted(Path(lidar_dir).glob(f"*{suffix}"), key=lambda p: float(p.stem))
    if stride < 1:
        raise ValueError("--n / stride must be >= 1")
    frames = frames[::stride]
    if max_frames is not None and max_frames > 0:
        frames = frames[: int(max_frames)]
    if len(frames) < 2:
        raise RuntimeError(f"Need at least two LiDAR frames in {lidar_dir} with suffix {suffix!r}.")

    frame_times = np.asarray([path_timestamp_seconds(p) + float(time_offset_s) for p in frames], dtype=np.float64)

    pose_times = df_local["t_s"].to_numpy(dtype=np.float64)
    xmin = float(pose_times[0] - max_extrapolate_s)
    xmax = float(pose_times[-1] + max_extrapolate_s)
    mask = (frame_times >= xmin) & (frame_times <= xmax)

    if int(mask.sum()) < 2:
        raise RuntimeError(
            "After time matching, fewer than two LiDAR frames overlap the FAST-LIO /path time range.\n"
            f"LiDAR time range: {frame_times[0]:.6f} -> {frame_times[-1]:.6f}\n"
            f"FAST-LIO range : {pose_times[0]:.6f} -> {pose_times[-1]:.6f}\n"
            "Try --time-offset-s, check whether filenames use header time or bag time, or use --no-lidar-dir for trajectory-only export."
        )

    frames = [str(p) for p, keep in zip(frames, mask) if keep]
    q_times = frame_times[mask]

    x = np.interp(q_times, pose_times, df_local["x_m"].to_numpy(dtype=np.float64))
    y = np.interp(q_times, pose_times, df_local["y_m"].to_numpy(dtype=np.float64))
    yaw_rad = np.unwrap(np.deg2rad(df_local["yaw_deg"].to_numpy(dtype=np.float64)))
    yaw = np.interp(q_times, pose_times, yaw_rad)
    yaw = np.asarray([wrap_pi(a) for a in yaw], dtype=np.float64)

    return frames, q_times, x, y, yaw


def use_fastlio_pose_times(df_local: pd.DataFrame) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = [f"fastlio_pose_{i:06d}" for i in range(len(df_local))]
    times = df_local["t_s"].to_numpy(dtype=np.float64)
    x = df_local["x_m"].to_numpy(dtype=np.float64)
    y = df_local["y_m"].to_numpy(dtype=np.float64)
    yaw = np.deg2rad(df_local["yaw_deg"].to_numpy(dtype=np.float64))
    yaw = np.asarray([wrap_pi(a) for a in yaw], dtype=np.float64)
    return frames, times, x, y, yaw


# -----------------------------------------------------------------------------
# CSV writers
# -----------------------------------------------------------------------------

def build_outputs(
    frames: Sequence[str],
    times: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    yaws: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not (len(frames) == len(times) == len(xs) == len(ys) == len(yaws)):
        raise ValueError("frames/times/x/y/yaw lengths do not match.")
    if len(frames) < 2:
        raise ValueError("Need at least two poses to build pair_transforms.csv.")

    Ts = [pose2_to_T(x, y, yaw) for x, y, yaw in zip(xs, ys, yaws)]

    traj_rows = []
    for i, (frame, t, T) in enumerate(zip(frames, times, Ts)):
        x, y, yaw = T_to_dxdy_yaw(T)
        traj_rows.append({
            "node_idx": int(i),
            "frame": str(frame),
            "t_s": float(t),
            "x_m": float(x),
            "y_m": float(y),
            "yaw_deg": float(math.degrees(yaw)),
            "n_points_used": -1,
            "n_points_raw": -1,
            "source": "fast_lio_path",
        })

    pair_rows = []
    for i in range(1, len(Ts)):
        T_prev = Ts[i - 1]
        T_curr = Ts[i]

        # Existing notebook convention: T_forward = T_ref_curr.
        T_forward = np.linalg.inv(T_prev) @ T_curr
        T_forward = enforce_se2_from_T(T_forward)
        T_inverse = np.linalg.inv(T_forward)

        s = summarize_T(T_forward)
        pair_rows.append({
            "pair_idx": int(i - 1),
            "frame_ref": str(frames[i - 1]),
            "frame_curr": str(frames[i]),
            "t_ref_s": float(times[i - 1]),
            "t_curr_s": float(times[i]),
            "dt_s": float(times[i] - times[i - 1]),
            "reference_mode": "fast_lio_absolute_path",
            "reg_method": "fast_lio",
            "init_mode": "absolute_pose",
            "init_dx_m": 0.0,
            "init_dy_m": 0.0,
            "init_yaw_deg": 0.0,
            "init_trans_norm_m": 0.0,
            "n_ref_used": -1,
            "n_curr_used": -1,
            "used_dx_m": float(s["dx_m"]),
            "used_dy_m": float(s["dy_m"]),
            "used_yaw_deg": float(s["yaw_deg"]),
            "used_trans_norm_m": float(s["trans_norm_m"]),
            "fitness": float("nan"),
            "rmse": float("nan"),
            "curr_n_raw": -1,
            "curr_n_after_finite": -1,
            "curr_n_after_z": -1,
            "curr_n_after_range": -1,
            "curr_n_after_voxel": -1,
            "curr_n_final": -1,
            "T_used_forward_json": json.dumps(T_forward.tolist()),
            "T_used_inverse_json": json.dumps(T_inverse.tolist()),
            "T_used_align_json": json.dumps(T_inverse.tolist()),
            "reg_history": json.dumps({"source": "fast_lio_path", "note": "relative transform synthesized from absolute /path poses"}),
        })

    return pd.DataFrame(pair_rows), pd.DataFrame(traj_rows)


def write_config(
    out_dir: Path,
    args: argparse.Namespace,
    cloud_cfg: CloudConfig,
    selected_poses: int,
    matched_to_lidar: bool,
) -> None:
    cfg = {
        "source": "fast_lio_path_export",
        "bag": str(args.bag),
        "storage_id": str(args.storage_id),
        "path_topic": str(args.path_topic),
        "path_read_mode": str(args.path_mode),
        "lidar_dir": str(args.lidar_dir) if args.lidar_dir is not None else None,
        "suffix": str(args.frame_suffix),
        "n": int(args.n),
        "max_frames": int(args.max_frames) if args.max_frames is not None else None,
        "selected_frames": int(selected_poses),
        "matched_to_lidar_frames": bool(matched_to_lidar),
        "time_offset_s": float(args.time_offset_s),
        "max_extrapolate_s": float(args.max_extrapolate_s),
        "cloud": asdict(cloud_cfg),
        "registration": {
            "method": "fast_lio",
            "reference_mode": "absolute_path_to_relative_pairs",
            "init_mode": "absolute_pose",
            "reg_thresholds_m": [],
            "max_iters_per_stage": [],
            "submap_size": 0,
            "min_points": 0,
        },
        "convention": {
            "absolute_pose_assumption": "ROS Path pose is interpreted as T_map_sensor: sensor/body coordinates -> FAST-LIO map coordinates.",
            "normalization": "First FAST-LIO pose is removed: T_local_i = inv(T_abs_0) @ T_abs_i. The exported local frame therefore starts at identity, like the ICP odometry output.",
            "projection": "FAST-LIO SE(3) poses are projected to SE(2) using x, y, and yaw from the local pose matrix.",
            "T_used_forward_json": "T_ref_curr = inv(T_map_ref) @ T_map_curr. This is compatible with T_map_sensor = T_map_sensor @ T_used_forward in the BEV notebook.",
            "T_used_inverse_json": "Inverse of T_used_forward_json; written for diagnostics/backward compatibility.",
            "trajectory_accumulation": "The synthesized pair_transforms.csv should reconstruct the same local trajectory as trajectory_sensor_pose.csv.",
            "frame": "Same LiDAR/Ouster body frame used by FAST-LIO input. No mirror, axis swap, or yaw correction is applied in this export script.",
        },
    }
    (out_dir / "config_effective.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export FAST-LIO /path to ICP-compatible CSVs for BEV basemap visualization.")
    ap.add_argument("--bag", type=Path, required=True, help="ROS 2 bag URI or MCAP file path.")
    ap.add_argument("--storage-id", type=str, default="mcap", help="rosbag2 storage id, usually 'mcap' or 'sqlite3'.")
    ap.add_argument("--path-topic", type=str, default="/path")
    ap.add_argument("--path-mode", type=str, default="last_pose_each_message", choices=["last_pose_each_message", "longest_path_message"])
    ap.add_argument("--output-dir", type=Path, required=True)

    ap.add_argument("--lidar-dir", type=Path, default=None, help="Optional directory with timestamp-named .bin LiDAR frames. Required for reusing the BEV map accumulation notebook unchanged.")
    ap.add_argument("--frame-suffix", type=str, default=".bin")
    ap.add_argument("--n", type=int, default=1, help="LiDAR frame stride when --lidar-dir is used.")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--time-offset-s", type=float, default=0.0, help="Added to LiDAR filename timestamps before interpolation. Use this if bag/path time and extracted frame filename time differ by a constant offset.")
    ap.add_argument("--max-extrapolate-s", type=float, default=0.05, help="Allowed time margin outside the FAST-LIO pose range when selecting LiDAR frames.")

    # These only affect later BEV rendering, because the notebook reads them from config_effective.json.
    ap.add_argument("--min-range-m", type=float, default=2.0)
    ap.add_argument("--max-range-m", type=float, default=150.0)
    ap.add_argument("--min-z-m", type=float, default=-2.0)
    ap.add_argument("--max-z-m", type=float, default=3.0)
    ap.add_argument("--voxel-size-m", type=float, default=0.4)
    ap.add_argument("--max-points", type=int, default=30000)
    ap.add_argument("--remove-radius-outlier", action="store_true")
    ap.add_argument("--outlier-radius-m", type=float, default=1.0)
    ap.add_argument("--outlier-min-neighbors", type=int, default=6)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cloud_cfg = CloudConfig(
        min_range_m=args.min_range_m,
        max_range_m=args.max_range_m,
        min_z_m=args.min_z_m,
        max_z_m=args.max_z_m,
        voxel_size_m=args.voxel_size_m,
        max_points=args.max_points,
        remove_radius_outlier=args.remove_radius_outlier,
        outlier_radius_m=args.outlier_radius_m,
        outlier_min_neighbors=args.outlier_min_neighbors,
    )

    print(f"[INFO] Reading FAST-LIO path from bag: {args.bag}")
    df_abs = read_path_poses_from_bag(
        bag_uri=args.bag,
        storage_id=args.storage_id,
        path_topic=args.path_topic,
        mode=args.path_mode,
    )
    print(f"[INFO] Raw path poses: {len(df_abs)}")
    print(f"[INFO] Raw time range: {df_abs['t_s'].iloc[0]:.6f} -> {df_abs['t_s'].iloc[-1]:.6f}")

    df_local = add_local_se2_columns(df_abs)
    df_local.to_csv(args.output_dir / "fastlio_path_raw_local.csv", index=False)

    matched_to_lidar = args.lidar_dir is not None
    if matched_to_lidar:
        frames, times, xs, ys, yaws = interpolate_fastlio_to_lidar_frames(
            df_local=df_local,
            lidar_dir=args.lidar_dir,
            suffix=args.frame_suffix,
            stride=args.n,
            max_frames=args.max_frames,
            time_offset_s=args.time_offset_s,
            max_extrapolate_s=args.max_extrapolate_s,
        )
        print(f"[INFO] Interpolated FAST-LIO poses to LiDAR frames: {len(frames)}")
        print(f"[INFO] Matched time range: {times[0]:.6f} -> {times[-1]:.6f}")
    else:
        frames, times, xs, ys, yaws = use_fastlio_pose_times(df_local)
        print("[INFO] No --lidar-dir provided: exported trajectory-only synthetic frame names.")

    df_pairs, df_traj = build_outputs(frames, times, xs, ys, yaws)

    pair_csv = args.output_dir / "pair_transforms.csv"
    traj_csv = args.output_dir / "trajectory_sensor_pose.csv"
    df_pairs.to_csv(pair_csv, index=False)
    df_traj.to_csv(traj_csv, index=False)
    write_config(args.output_dir, args, cloud_cfg, len(df_traj), matched_to_lidar)

    print(f"[INFO] wrote: {pair_csv}")
    print(f"[INFO] wrote: {traj_csv}")
    print(f"[INFO] wrote: {args.output_dir / 'fastlio_path_raw_local.csv'}")
    print(f"[INFO] wrote: {args.output_dir / 'config_effective.json'}")
    print(f"[INFO] pairs: {len(df_pairs)} | trajectory nodes: {len(df_traj)}")

    if matched_to_lidar:
        print("[OK] This output directory can be used as RUN_DIR in your BEV basemap notebook.")
    else:
        print("[WARN] This is trajectory-only. For cumulative BEV map rendering with raw scans, rerun with --lidar-dir.")


if __name__ == "__main__":
    main()
