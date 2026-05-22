#!/usr/bin/env python3
"""
Debug whether raw timestamp-named LiDAR .bin scans can be reconstructed using
FAST-LIO /path poses and aligned with /cloud_registered.

Main diagnostic:
  raw .bin scan + FAST-LIO /path pose + candidate raw->FASTLIO-body correction
  versus nearest /cloud_registered cloud.

If no candidate aligns for a single frame, the issue is not a simple 2D yaw/mirror
convention. It means raw .bin + /path is missing FAST-LIO's internal convention,
extrinsic, deskewing, or timestamp choice.

Run inside a sourced ROS 2 environment:
  source /opt/ros/humble/setup.bash

Example:
  python3 debug_fastlio_raw_vs_cloud_registered.py \
    --bag /mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/fastlio_outputs \
    --storage-id mcap \
    --lidar-dir /mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/data/data/points \
    --output-dir /mnt/c/Users/gdele/Gonzalo/SLGreen/Campain_Harbour/November_2025/output_final/fastlio_debug_raw_vs_registered \
    --frame-index 600 \
    --time-offset-s 14903962.471085 \
    --body-yaw-patch-deg 180
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Matplotlib is only needed for outputs.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------------------------------------------------------
# Basic geometry utilities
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
        return 1e-9      # ns
    if vmax > 1e14:
        return 1e-6      # us
    if vmax > 1e11:
        return 1e-3      # ms
    return 1.0           # s


def path_timestamp_seconds(path: Path) -> float:
    raw = float(path.stem)
    return raw * guess_timestamp_scale_to_seconds([raw])


def stamp_to_sec(stamp) -> Optional[float]:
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
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    return np.array([
        [1.0 - 2.0*(yy + zz), 2.0*(xy - wz),       2.0*(xz + wy)],
        [2.0*(xy + wz),       1.0 - 2.0*(xx + zz), 2.0*(yz - wx)],
        [2.0*(xz - wy),       2.0*(yz + wx),       1.0 - 2.0*(xx + yy)],
    ], dtype=np.float64)


def pose_msg_to_T(pose_msg) -> np.ndarray:
    p = pose_msg.position
    q = pose_msg.orientation
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_R(q.x, q.y, q.z, q.w)
    T[0, 3] = float(p.x)
    T[1, 3] = float(p.y)
    T[2, 3] = float(p.z)
    return T


def Rz(deg: float) -> np.ndarray:
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    E = np.eye(4, dtype=np.float64)
    E[0, 0] = c
    E[0, 1] = -s
    E[1, 0] = s
    E[1, 1] = c
    return E


def make_candidate_E(yaw_deg: float, mirror_x: bool, mirror_y: bool) -> np.ndarray:
    # E maps raw .bin LiDAR coordinates into the FAST-LIO pose/body frame candidate.
    M = np.eye(4, dtype=np.float64)
    if mirror_x:
        M[0, 0] = -1.0
    if mirror_y:
        M[1, 1] = -1.0
    return Rz(yaw_deg) @ M


def transform_points(T: np.ndarray, pts_xyz: np.ndarray) -> np.ndarray:
    if len(pts_xyz) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    P = np.ones((4, len(pts_xyz)), dtype=np.float64)
    P[:3, :] = pts_xyz[:, :3].T
    Q = T @ P
    return Q[:3, :].T


def apply_pose_frame_patch(T: np.ndarray, body_yaw_patch_deg: float) -> np.ndarray:
    """Patch a pose basis as E^{-1} T E, same idea used in the CSV patch."""
    if abs(float(body_yaw_patch_deg)) < 1e-12:
        return T
    E = Rz(float(body_yaw_patch_deg))
    return np.linalg.inv(E) @ T @ E


# -----------------------------------------------------------------------------
# Raw .bin LiDAR IO and filtering
# -----------------------------------------------------------------------------

def read_bin_auto(path: Path) -> np.ndarray:
    data = np.fromfile(path, dtype=np.float32)
    n = data.size
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)
    if n % 4 == 0:
        return data.reshape(-1, 4)[:, :4].astype(np.float32, copy=False)
    if n % 7 == 0:
        return data.reshape(-1, 7)[:, :4].astype(np.float32, copy=False)
    raise ValueError(f"Unsupported .bin layout: {path} | float count={n}")


def preprocess_raw_points(
    pts_xyzi: np.ndarray,
    min_range_m: float,
    max_range_m: float,
    min_z_m: float,
    max_z_m: float,
    max_points: int,
) -> np.ndarray:
    if pts_xyzi.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    pts = pts_xyzi[:, :3].astype(np.float64, copy=False)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return pts
    zmask = (pts[:, 2] >= min_z_m) & (pts[:, 2] <= max_z_m)
    pts = pts[zmask]
    if len(pts) == 0:
        return pts
    r = np.linalg.norm(pts[:, :2], axis=1)
    rmask = (r >= min_range_m) & (r <= max_range_m)
    pts = pts[rmask]
    if max_points > 0 and len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, int(max_points)).astype(np.int64)
        pts = pts[idx]
    return pts


def voxel_downsample_xy(pts: np.ndarray, voxel_size_m: float) -> np.ndarray:
    if len(pts) == 0 or voxel_size_m <= 0:
        return pts
    xy = pts[:, :2]
    keys = np.floor(xy / float(voxel_size_m)).astype(np.int64)
    _, unique_idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(unique_idx)]


# -----------------------------------------------------------------------------
# ROS bag reading
# -----------------------------------------------------------------------------

@dataclass
class PoseRow:
    t_s: float
    bag_t_s: float
    T_abs: np.ndarray


@dataclass
class CloudRow:
    t_s: float
    bag_t_s: float
    xyz: np.ndarray


def import_ros_modules():
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
        from sensor_msgs_py import point_cloud2
    except Exception as e:
        raise RuntimeError(
            "Could not import ROS 2 Python modules. Run inside a sourced ROS 2 environment:\n"
            "  source /opt/ros/humble/setup.bash\n"
            f"Original error: {type(e).__name__}: {e}"
        ) from e
    return rosbag2_py, deserialize_message, get_message, point_cloud2


def open_reader(bag_uri: Path, storage_id: str):
    rosbag2_py, _, _, _ = import_ros_modules()
    storage_options = rosbag2_py.StorageOptions(uri=str(bag_uri), storage_id=str(storage_id))
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    return reader


def read_path_poses(bag_uri: Path, storage_id: str, path_topic: str, path_mode: str) -> List[PoseRow]:
    _, deserialize_message, get_message, _ = import_ros_modules()
    reader = open_reader(bag_uri, storage_id)
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if path_topic not in topic_types:
        raise KeyError(f"Path topic {path_topic!r} not found. Available topics: {sorted(topic_types)}")
    PathMsg = get_message(topic_types[path_topic])

    rows: List[PoseRow] = []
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
        if path_mode == "last_pose_each_message":
            ps = msg.poses[-1]
            t_s = stamp_to_sec(ps.header.stamp)
            if t_s is None:
                t_s = stamp_to_sec(msg.header.stamp)
            if t_s is None:
                t_s = float(bag_t_nsec) * 1e-9
            rows.append(PoseRow(t_s=float(t_s), bag_t_s=float(bag_t_nsec)*1e-9, T_abs=pose_msg_to_T(ps.pose)))

    if path_mode == "longest_path_message":
        if longest_msg is None:
            raise RuntimeError(f"No poses found on {path_topic!r}")
        rows = []
        fallback_t0 = float(longest_bag_t_nsec or 0) * 1e-9
        for i, ps in enumerate(longest_msg.poses):
            t_s = stamp_to_sec(ps.header.stamp)
            if t_s is None:
                t_s = fallback_t0 + float(i) * 1e-3
            rows.append(PoseRow(t_s=float(t_s), bag_t_s=float('nan'), T_abs=pose_msg_to_T(ps.pose)))

    if not rows:
        raise RuntimeError(f"No poses found on {path_topic!r}")

    rows = sorted(rows, key=lambda r: r.t_s)
    # Drop duplicate timestamps, keep last.
    dedup: Dict[float, PoseRow] = {r.t_s: r for r in rows}
    return [dedup[k] for k in sorted(dedup)]


def normalize_poses_to_first(rows: List[PoseRow], body_yaw_patch_deg: float) -> List[PoseRow]:
    T0_inv = np.linalg.inv(rows[0].T_abs)
    out: List[PoseRow] = []
    for r in rows:
        T_local = T0_inv @ r.T_abs
        T_local = apply_pose_frame_patch(T_local, body_yaw_patch_deg)
        out.append(PoseRow(t_s=r.t_s, bag_t_s=r.bag_t_s, T_abs=T_local))
    return out


def nearest_pose(rows: List[PoseRow], t_s: float) -> Tuple[PoseRow, float, int]:
    times = np.asarray([r.t_s for r in rows], dtype=np.float64)
    idx = int(np.argmin(np.abs(times - float(t_s))))
    return rows[idx], float(times[idx] - float(t_s)), idx


def read_nearest_cloud(
    bag_uri: Path,
    storage_id: str,
    cloud_topic: str,
    target_t_s: float,
    max_clouds_to_scan: int,
    cloud_time_mode: str,
) -> Tuple[CloudRow, float]:
    _, deserialize_message, get_message, point_cloud2 = import_ros_modules()
    reader = open_reader(bag_uri, storage_id)
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if cloud_topic not in topic_types:
        raise KeyError(f"Cloud topic {cloud_topic!r} not found. Available topics: {sorted(topic_types)}")
    CloudMsg = get_message(topic_types[cloud_topic])

    best_msg = None
    best_t = None
    best_bag_t = None
    best_abs_dt = float("inf")
    n_seen = 0

    while reader.has_next():
        topic, data, bag_t_nsec = reader.read_next()
        if topic != cloud_topic:
            continue
        n_seen += 1
        msg = deserialize_message(data, CloudMsg)
        t_header = stamp_to_sec(msg.header.stamp)
        t_bag = float(bag_t_nsec) * 1e-9
        if cloud_time_mode == "bag":
            t_s = t_bag
        elif cloud_time_mode == "header":
            t_s = t_header if t_header is not None else t_bag
        else:  # auto
            t_s = t_header if t_header is not None else t_bag
        abs_dt = abs(float(t_s) - float(target_t_s))
        if abs_dt < best_abs_dt:
            best_msg = msg
            best_t = float(t_s)
            best_bag_t = float(t_bag)
            best_abs_dt = abs_dt
        # Since bag is chronological, once we are far beyond target and already found something, stop.
        if best_msg is not None and float(t_s) > float(target_t_s) + 5.0:
            break
        if max_clouds_to_scan > 0 and n_seen >= max_clouds_to_scan:
            break

    if best_msg is None:
        raise RuntimeError(f"No clouds found on {cloud_topic!r}")

    arr = pointcloud2.read_points_numpy(best_msg, field_names=("x", "y", "z"), skip_nans=True)
    xyz = np.asarray(arr, dtype=np.float64).reshape(-1, 3)
    return CloudRow(t_s=float(best_t), bag_t_s=float(best_bag_t), xyz=xyz), float(best_t - target_t_s)


# -----------------------------------------------------------------------------
# Diagnostics and plotting
# -----------------------------------------------------------------------------

def crop_cloud(pts: np.ndarray, min_z: float, max_z: float, min_range: float, max_range: float, max_points: int) -> np.ndarray:
    if len(pts) == 0:
        return pts
    pts = pts[np.isfinite(pts).all(axis=1)]
    pts = pts[(pts[:, 2] >= min_z) & (pts[:, 2] <= max_z)]
    if len(pts) == 0:
        return pts
    xy = pts[:, :2]
    r = np.linalg.norm(xy, axis=1)
    pts = pts[(r >= min_range) & (r <= max_range)]
    if max_points > 0 and len(pts) > max_points:
        idx = np.linspace(0, len(pts) - 1, int(max_points)).astype(np.int64)
        pts = pts[idx]
    return pts


def xy_quantile_limits(*clouds: np.ndarray, q: float = 0.995, pad: float = 10.0) -> Tuple[float, float, float, float]:
    vals = []
    for c in clouds:
        if c is not None and len(c) > 0:
            vals.append(c[:, :2])
    if not vals:
        return -50, 50, -50, 50
    xy = np.vstack(vals)
    lo = np.quantile(xy, 1.0 - q, axis=0)
    hi = np.quantile(xy, q, axis=0)
    return float(lo[0] - pad), float(hi[0] + pad), float(lo[1] - pad), float(hi[1] + pad)


def simple_chamfer_xy(a: np.ndarray, b: np.ndarray, max_samples: int = 5000) -> float:
    """Approximate symmetric NN distance in XY. Uses scipy if installed; falls back to slow chunks."""
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    a2 = a[:, :2]
    b2 = b[:, :2]
    if len(a2) > max_samples:
        a2 = a2[np.linspace(0, len(a2)-1, max_samples).astype(np.int64)]
    if len(b2) > max_samples:
        b2 = b2[np.linspace(0, len(b2)-1, max_samples).astype(np.int64)]
    try:
        from scipy.spatial import cKDTree
        ta = cKDTree(a2)
        tb = cKDTree(b2)
        da, _ = tb.query(a2, k=1)
        db, _ = ta.query(b2, k=1)
        return float(0.5 * (np.median(da) + np.median(db)))
    except Exception:
        def nn_median(src, dst, chunk=512):
            out = []
            for i in range(0, len(src), chunk):
                d = src[i:i+chunk, None, :] - dst[None, :, :]
                d2 = np.sum(d*d, axis=2)
                out.append(np.sqrt(np.min(d2, axis=1)))
            return float(np.median(np.concatenate(out)))
        return 0.5 * (nn_median(a2, b2) + nn_median(b2, a2))


def plot_overlay(
    raw_map: np.ndarray,
    reg_map: np.ndarray,
    out_png: Path,
    title: str,
    zoom_m: Optional[float] = None,
    center: Optional[Tuple[float, float]] = None,
):
    fig, ax = plt.subplots(figsize=(9, 9))
    if len(reg_map) > 0:
        ax.scatter(reg_map[:, 0], reg_map[:, 1], s=0.25, alpha=0.50, label="nearest /cloud_registered")
    if len(raw_map) > 0:
        ax.scatter(raw_map[:, 0], raw_map[:, 1], s=0.25, alpha=0.50, label="raw .bin transformed by /path")
    ax.set_title(title)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linewidth=0.3)
    ax.legend(loc="best")

    if zoom_m is not None and zoom_m > 0:
        if center is None:
            allxy = []
            if len(reg_map) > 0:
                allxy.append(reg_map[:, :2])
            if len(raw_map) > 0:
                allxy.append(raw_map[:, :2])
            if allxy:
                c = np.median(np.vstack(allxy), axis=0)
            else:
                c = np.array([0.0, 0.0])
        else:
            c = np.asarray(center, dtype=np.float64)
        ax.set_xlim(c[0] - zoom_m, c[0] + zoom_m)
        ax.set_ylim(c[1] - zoom_m, c[1] + zoom_m)
    else:
        xmin, xmax, ymin, ymax = xy_quantile_limits(raw_map, reg_map, q=0.995, pad=10.0)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_float_list(text: str) -> List[float]:
    if text is None or str(text).strip() == "":
        return []
    return [float(v.strip()) for v in str(text).split(",") if v.strip()]


def parse_mirror_list(text: str) -> List[Tuple[str, bool, bool]]:
    out = []
    for token in str(text).split(","):
        t = token.strip().lower()
        if not t:
            continue
        if t in ("none", "no", "identity", "id"):
            out.append(("none", False, False))
        elif t == "x":
            out.append(("mirror_x", True, False))
        elif t == "y":
            out.append(("mirror_y", False, True))
        elif t in ("xy", "yx"):
            out.append(("mirror_xy", True, True))
        else:
            raise ValueError(f"Unknown mirror candidate {t!r}. Use none,x,y,xy")
    return out


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Debug FAST-LIO raw .bin + /path versus /cloud_registered for one frame.")
    ap.add_argument("--bag", type=Path, required=True, help="ROS 2 bag URI/folder or MCAP file.")
    ap.add_argument("--storage-id", type=str, default="mcap")
    ap.add_argument("--path-topic", type=str, default="/path")
    ap.add_argument("--cloud-topic", type=str, default="/cloud_registered")
    ap.add_argument("--path-mode", type=str, default="last_pose_each_message", choices=["last_pose_each_message", "longest_path_message"])
    ap.add_argument("--cloud-time-mode", type=str, default="auto", choices=["auto", "header", "bag"])

    ap.add_argument("--lidar-dir", type=Path, required=True, help="Directory with timestamp-named .bin raw LiDAR frames.")
    ap.add_argument("--frame-suffix", type=str, default=".bin")
    ap.add_argument("--frame-index", type=int, default=600, help="Index in sorted LiDAR frame list after --n stride.")
    ap.add_argument("--n", type=int, default=1, help="Frame stride for selecting from raw LiDAR folder.")
    ap.add_argument("--time-offset-s", type=float, default=0.0, help="Added to raw filename time to match FAST-LIO bag/path time.")
    ap.add_argument("--time-shift-candidates-s", type=str, default="0", help="Comma list added on top of --time-offset-s, e.g. '-0.1,0,0.1'.")

    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--body-yaw-patch-deg", type=float, default=0.0, help="Patch /path pose basis with E^-1 T E before testing candidates. Use 180 if you already found trajectory direction needed it.")
    ap.add_argument("--candidate-yaws-deg", type=str, default="0,90,180,-90,200,-160", help="Comma-list for raw->FASTLIO-body point correction candidates.")
    ap.add_argument("--candidate-mirrors", type=str, default="none,x,y,xy", help="Comma-list: none,x,y,xy")

    ap.add_argument("--min-range-m", type=float, default=2.0)
    ap.add_argument("--max-range-m", type=float, default=150.0)
    ap.add_argument("--raw-min-z-m", type=float, default=-2.0)
    ap.add_argument("--raw-max-z-m", type=float, default=3.0)
    ap.add_argument("--registered-min-z-m", type=float, default=-3.0)
    ap.add_argument("--registered-max-z-m", type=float, default=5.0)
    ap.add_argument("--max-raw-points", type=int, default=80000)
    ap.add_argument("--max-registered-points", type=int, default=100000)
    ap.add_argument("--voxel-size-m", type=float, default=0.30)
    ap.add_argument("--zoom-m", type=float, default=90.0, help="Half-width for saved overlay plots. Set <=0 for auto quantile limits.")
    ap.add_argument("--max-clouds-to-scan", type=int, default=0, help="0 means scan all clouds until target+5s early stop.")
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(args.lidar_dir.glob(f"*{args.frame_suffix}"), key=lambda p: float(p.stem))
    if args.n < 1:
        raise ValueError("--n must be >= 1")
    frames = frames[::args.n]
    if not frames:
        raise FileNotFoundError(f"No frames found in {args.lidar_dir} with suffix {args.frame_suffix!r}")
    if args.frame_index < 0 or args.frame_index >= len(frames):
        raise IndexError(f"--frame-index {args.frame_index} out of range for {len(frames)} selected frames")

    selected_frame = frames[args.frame_index]
    raw_time = path_timestamp_seconds(selected_frame)

    print(f"[INFO] Selected raw frame index: {args.frame_index}/{len(frames)-1}")
    print(f"[INFO] Selected raw frame: {selected_frame}")
    print(f"[INFO] Raw filename time: {raw_time:.9f}")
    print(f"[INFO] Base time offset: {args.time_offset_s:.9f} s")

    print(f"[INFO] Reading /path poses from: {args.bag}")
    pose_rows = read_path_poses(args.bag, args.storage_id, args.path_topic, args.path_mode)
    print(f"[INFO] Path poses: {len(pose_rows)}")
    print(f"[INFO] Path time range: {pose_rows[0].t_s:.9f} -> {pose_rows[-1].t_s:.9f}")
    pose_rows_local = normalize_poses_to_first(pose_rows, args.body_yaw_patch_deg)

    raw_xyzi = read_bin_auto(selected_frame)
    raw_pts = preprocess_raw_points(
        raw_xyzi,
        min_range_m=args.min_range_m,
        max_range_m=args.max_range_m,
        min_z_m=args.raw_min_z_m,
        max_z_m=args.raw_max_z_m,
        max_points=args.max_raw_points,
    )
    raw_pts = voxel_downsample_xy(raw_pts, args.voxel_size_m)
    print(f"[INFO] Raw points after filter/voxel: {len(raw_pts)}")

    time_shift_candidates = parse_float_list(args.time_shift_candidates_s)
    yaw_candidates = parse_float_list(args.candidate_yaws_deg)
    mirror_candidates = parse_mirror_list(args.candidate_mirrors)

    summary_rows = []
    best = None

    for dt_extra in time_shift_candidates:
        query_t = raw_time + float(args.time_offset_s) + float(dt_extra)
        pose, pose_dt, pose_idx = nearest_pose(pose_rows_local, query_t)
        cloud, cloud_dt = read_nearest_cloud(
            bag_uri=args.bag,
            storage_id=args.storage_id,
            cloud_topic=args.cloud_topic,
            target_t_s=query_t,
            max_clouds_to_scan=args.max_clouds_to_scan,
            cloud_time_mode=args.cloud_time_mode,
        )
        reg_pts = crop_cloud(
            cloud.xyz,
            min_z=args.registered_min_z_m,
            max_z=args.registered_max_z_m,
            min_range=0.0,  # registered cloud is in map coordinates; do not radial crop around origin by default.
            max_range=1e9,
            max_points=args.max_registered_points,
        )
        reg_pts = voxel_downsample_xy(reg_pts, args.voxel_size_m)

        print("\n[INFO] Candidate time shift:", dt_extra)
        print(f"       query_t       = {query_t:.9f}")
        print(f"       nearest pose  = idx {pose_idx}, dt={pose_dt:+.6f} s")
        print(f"       nearest cloud = dt={cloud_dt:+.6f} s, points={len(reg_pts)}")

        for yaw in yaw_candidates:
            for mirror_name, mirror_x, mirror_y in mirror_candidates:
                E_raw_to_pose = make_candidate_E(yaw, mirror_x, mirror_y)
                raw_body = transform_points(E_raw_to_pose, raw_pts)
                raw_map = transform_points(pose.T_abs, raw_body)
                raw_map = voxel_downsample_xy(raw_map, args.voxel_size_m)
                score = simple_chamfer_xy(raw_map, reg_pts, max_samples=5000)

                tag = f"dt_{dt_extra:+.3f}_yaw_{yaw:+.1f}_{mirror_name}"
                safe_tag = tag.replace("+", "p").replace("-", "m").replace(".", "p")
                out_png = args.output_dir / f"overlay_{safe_tag}.png"
                title = (
                    f"raw + /path vs /cloud_registered | {tag}\n"
                    f"pose_dt={pose_dt:+.4f}s cloud_dt={cloud_dt:+.4f}s score={score:.3f}m"
                )
                plot_overlay(
                    raw_map=raw_map,
                    reg_map=reg_pts,
                    out_png=out_png,
                    title=title,
                    zoom_m=args.zoom_m if args.zoom_m > 0 else None,
                )

                row = {
                    "time_shift_s": float(dt_extra),
                    "query_t_s": float(query_t),
                    "pose_dt_s": float(pose_dt),
                    "cloud_dt_s": float(cloud_dt),
                    "pose_idx": int(pose_idx),
                    "yaw_deg": float(yaw),
                    "mirror": mirror_name,
                    "mirror_x": bool(mirror_x),
                    "mirror_y": bool(mirror_y),
                    "score_median_nn_m": float(score),
                    "raw_points": int(len(raw_map)),
                    "registered_points": int(len(reg_pts)),
                    "png": str(out_png),
                }
                summary_rows.append(row)
                if best is None or score < best["score_median_nn_m"]:
                    best = row

    summary_csv = args.output_dir / "debug_scores.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    config = vars(args).copy()
    config["bag"] = str(args.bag)
    config["lidar_dir"] = str(args.lidar_dir)
    config["selected_frame"] = str(selected_frame)
    config["raw_time_s"] = raw_time
    config["best"] = best
    (args.output_dir / "debug_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("\n[OK] Wrote diagnostic outputs to:", args.output_dir)
    print("[OK] Scores:", summary_csv)
    if best is not None:
        print("\n[BEST CANDIDATE]")
        for k, v in best.items():
            print(f"  {k}: {v}")
        print("\nOpen the corresponding PNG first:")
        print(f"  {best['png']}")

    print("\nInterpretation:")
    print("  - If one candidate visually aligns with /cloud_registered, use that yaw/mirror/time correction.")
    print("  - If none aligns even for one frame, raw .bin + /path is missing FAST-LIO internal extrinsic/deskew/timestamp convention.")
    print("  - In that case use /cloud_registered for FAST-LIO map visualization, and /path only for trajectory.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}", file=sys.stderr)
        raise
