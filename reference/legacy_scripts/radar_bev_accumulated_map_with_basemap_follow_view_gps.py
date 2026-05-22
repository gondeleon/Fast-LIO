#!/usr/bin/env python3
r"""
Accumulated Radar BEV map + optional OSM basemap/GPS overlay/video.

This is the radar analogue of the LiDAR accumulation notebook.

Core convention
---------------
The cleaned radar odometry script exports:

    T_used_forward = T_previous_or_reference_current

meaning it maps current radar-scan coordinates into the previous/reference frame.
For a fixed static accumulated map with poses interpreted as point transforms
sensor -> map/frame-0, the only correct accumulation is:

    T_map_sensor_k = T_map_sensor_{k-1} @ T_used_forward_k

Do not invert T_used_forward here.

Radar map points
----------------
By default this script visualizes the same sparse structural radar points used by
the hybrid FMT+GICP odometry branch. It imports the radar odometry script and
reuses its preprocessing/mask/point-extraction functions, but avoids computing a
full Cartesian radar image for each frame, which makes map/video rendering faster.

Typical usage from PowerShell
-----------------------------
python .\scripts\radar_odometry\radar_bev_accumulated_map_with_basemap_follow_view_gps.py `
  --run-dir C:\Users\gdele\Gonzalo\SLGreen\Campain_Harbour\November_2025\output_final\radar_odometry\good_one `
  --radar-odom-script C:\Users\gdele\Gonzalo\SLGreen\Campain_Harbour\November_2025\scripts\radar_odometry\radar_odometry_fmt_gicp_submap_clean.py `
  --gps-csv C:\Users\gdele\Gonzalo\SLGreen\Campain_Harbour\November_2025\data\data\gps_new.csv `
  --start-lat 55.6742309 `
  --start-lon 12.5867385 `
  --end-lat 55.6722001 `
  --end-lon 12.5809930 `
  --body-to-enu-yaw-deg -186.5 `
  --gps-to-body-x-m -13.0 `
  --gps-to-body-y-m -1.0 `
  --view-mode zoom_out
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer

try:
    import contextily as cx
    HAS_CONTEXTILY = True
except Exception:
    cx = None
    HAS_CONTEXTILY = False


# -----------------------------------------------------------------------------
# Basic SE(2), IO, and georeferencing helpers
# -----------------------------------------------------------------------------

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


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        raise ValueError(f"Expected points with shape (N,2) or (N,3), got {pts.shape}")

    if pts.shape[1] == 2:
        pts3 = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts), dtype=np.float64)])
    else:
        pts3 = pts[:, :3]

    P = np.ones((4, len(pts3)), dtype=np.float64)
    P[0, :] = pts3[:, 0]
    P[1, :] = pts3[:, 1]
    P[2, :] = pts3[:, 2]
    Q = np.asarray(T, dtype=np.float64) @ P
    return Q[:3, :].T


def guess_timestamp_scale_to_seconds(values: Sequence[float]) -> float:
    vals = np.asarray(list(values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    vmax = float(np.max(np.abs(vals)))
    if vmax > 1e17:
        return 1e-9
    if vmax > 1e14:
        return 1e-6
    if vmax > 1e11:
        return 1e-3
    return 1.0


def path_timestamp_seconds(path: Path) -> float:
    raw = float(Path(path).stem)
    return raw * guess_timestamp_scale_to_seconds([raw])


def rot2d_deg(yaw_deg: float) -> np.ndarray:
    a = np.deg2rad(float(yaw_deg))
    c = np.cos(a)
    s = np.sin(a)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def utm_crs_from_lonlat(lon: float, lat: float) -> CRS:
    zone = int((float(lon) + 180.0) // 6.0) + 1
    epsg = 32600 + zone if float(lat) >= 0.0 else 32700 + zone
    return CRS.from_epsg(epsg)


def lonlat_to_metric_xy(lon: float, lat: float, metric_crs: CRS) -> Tuple[float, float]:
    tf = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
    x, y = tf.transform(float(lon), float(lat))
    return float(x), float(y)


def metric_xy_to_lonlat(x: float, y: float, metric_crs: CRS) -> Tuple[float, float]:
    tf = Transformer.from_crs(metric_crs, "EPSG:4326", always_xy=True)
    lon, lat = tf.transform(float(x), float(y))
    return float(lon), float(lat)


def sensor_points_to_body_xy(
    points_sensor_xy: np.ndarray,
    sensor_to_body_yaw_deg: float,
    sensor_to_body_xy_m: np.ndarray,
) -> np.ndarray:
    """Map points from the accumulated radar frame-0 coordinates into body coordinates.

    Default is identity. Keep it identity if your radar odometry geometry
    (az_offset/mirror/transpose) already reports a body/LiDAR-aligned frame.
    """
    points_sensor_xy = np.asarray(points_sensor_xy, dtype=np.float64)
    if len(points_sensor_xy) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    R = rot2d_deg(sensor_to_body_yaw_deg)
    return (R @ points_sensor_xy[:, :2].T).T + sensor_to_body_xy_m.reshape(1, 2)


def body_points_to_metric_enu(
    points_body_xy: np.ndarray,
    body_to_enu_yaw_deg: float,
    body_origin_xy_metric: np.ndarray,
) -> np.ndarray:
    points_body_xy = np.asarray(points_body_xy, dtype=np.float64)
    if len(points_body_xy) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    R = rot2d_deg(body_to_enu_yaw_deg)
    out = (R @ points_body_xy[:, :2].T).T
    out[:, 0] += float(body_origin_xy_metric[0])
    out[:, 1] += float(body_origin_xy_metric[1])
    return out


def body_origin_metric_xy(
    body_to_enu_yaw_deg: float,
    gps_to_body_xy_m: np.ndarray,
    gps_x_metric: float,
    gps_y_metric: float,
) -> np.ndarray:
    gps_metric_xy = np.array([gps_x_metric, gps_y_metric], dtype=np.float64)
    R = rot2d_deg(body_to_enu_yaw_deg)
    return gps_metric_xy + (R @ gps_to_body_xy_m)


def downsample_xy_voxel(points_xy: np.ndarray, voxel_size_m: float) -> np.ndarray:
    points_xy = np.asarray(points_xy, dtype=np.float64)
    if len(points_xy) == 0 or float(voxel_size_m) <= 0.0:
        return points_xy
    ij = np.floor(points_xy[:, :2] / float(voxel_size_m)).astype(np.int64)
    _, keep_idx = np.unique(ij, axis=0, return_index=True)
    keep_idx = np.sort(keep_idx)
    return points_xy[keep_idx]


def maybe_limit_points(points_xy: np.ndarray, max_points: Optional[int]) -> np.ndarray:
    points_xy = np.asarray(points_xy, dtype=np.float64)
    if max_points is None or int(max_points) <= 0 or len(points_xy) <= int(max_points):
        return points_xy
    idx = np.linspace(0, len(points_xy) - 1, int(max_points)).astype(np.int64)
    return points_xy[idx]


def compute_view_bounds_from_points(
    point_sets: List[np.ndarray],
    padding_m: float,
    min_half_size_m: float,
    square_view: bool,
) -> Tuple[float, float, float, float, Dict[str, float]]:
    valid_sets: List[np.ndarray] = []
    for P in point_sets:
        if P is None:
            continue
        P = np.asarray(P, dtype=np.float64)
        if P.ndim != 2 or P.shape[1] != 2 or len(P) == 0:
            continue
        P = P[np.isfinite(P).all(axis=1)]
        if len(P) > 0:
            valid_sets.append(P)

    if not valid_sets:
        raise RuntimeError("No valid point sets were provided to compute view bounds.")

    all_xy = np.concatenate(valid_sets, axis=0)
    raw_minx = float(np.min(all_xy[:, 0]))
    raw_maxx = float(np.max(all_xy[:, 0]))
    raw_miny = float(np.min(all_xy[:, 1]))
    raw_maxy = float(np.max(all_xy[:, 1]))

    cx0 = 0.5 * (raw_minx + raw_maxx)
    cy0 = 0.5 * (raw_miny + raw_maxy)
    half_x = max(0.5 * (raw_maxx - raw_minx) + float(padding_m), float(min_half_size_m))
    half_y = max(0.5 * (raw_maxy - raw_miny) + float(padding_m), float(min_half_size_m))

    if square_view:
        half = max(half_x, half_y)
        half_x = half
        half_y = half

    xmin = cx0 - half_x
    xmax = cx0 + half_x
    ymin = cy0 - half_y
    ymax = cy0 + half_y
    info = {
        "raw_minx": raw_minx,
        "raw_maxx": raw_maxx,
        "raw_miny": raw_miny,
        "raw_maxy": raw_maxy,
        "center_x": float(cx0),
        "center_y": float(cy0),
        "width_m": float(xmax - xmin),
        "height_m": float(ymax - ymin),
        "raw_width_m": float(raw_maxx - raw_minx),
        "raw_height_m": float(raw_maxy - raw_miny),
        "padding_m": float(padding_m),
    }
    return float(xmin), float(xmax), float(ymin), float(ymax), info


def add_basemap_safe(ax, metric_crs: CRS, provider=None, zoom: Optional[int] = None) -> None:
    if not HAS_CONTEXTILY:
        ax.text(
            0.02, 0.98,
            "contextily not installed; showing radar/GPS overlays without basemap.",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round", fc="white", alpha=0.85),
            zorder=100,
        )
        return

    if provider is None:
        provider = cx.providers.OpenStreetMap.Mapnik

    try:
        if zoom is None:
            cx.add_basemap(ax, crs=str(metric_crs), source=provider, attribution_size=6, zorder=0)
        else:
            cx.add_basemap(ax, crs=str(metric_crs), source=provider, zoom=int(zoom), attribution_size=6, zorder=0)
    except Exception as exc:
        print(f"[WARN] Basemap fetch failed: {type(exc).__name__}: {exc}")


# -----------------------------------------------------------------------------
# Pair-transform loading
# -----------------------------------------------------------------------------

def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def _find_col(df: pd.DataFrame, candidates: Sequence[str], required_name: str, *, required: bool = True) -> Optional[str]:
    cols = list(df.columns)
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in df.columns:
            return cand
        if cand.lower() in lower:
            return lower[cand.lower()]
    if required:
        raise KeyError(
            f"Could not find required column for '{required_name}'.\n"
            f"Accepted names: {list(candidates)}\n"
            f"Columns found: {cols}"
        )
    return None


def load_T_from_json(text: str) -> np.ndarray:
    return np.asarray(json.loads(text), dtype=np.float64)


def load_map_poses_from_pair_transforms(pair_csv: Path) -> Tuple[List[Path], List[np.ndarray], pd.DataFrame, np.ndarray]:
    df_pairs = pd.read_csv(pair_csv)
    df_pairs = _clean_columns(df_pairs)
    if len(df_pairs) == 0:
        raise RuntimeError(f"pair_transforms.csv is empty: {pair_csv}")

    frame_ref_col = _find_col(df_pairs, ["frame_ref", "ref_frame", "frame0", "frame_ref_path"], "reference frame")
    frame_curr_col = _find_col(df_pairs, ["frame_curr", "curr_frame", "frame1", "frame_curr_path"], "current frame")

    t_ref_col = _find_col(df_pairs, ["t_ref_s", "t0_s", "time_ref_s"], "reference timestamp", required=False)
    t_curr_col = _find_col(df_pairs, ["t_curr_s", "t1_s", "time_curr_s"], "current timestamp", required=False)

    has_json = "T_used_forward_json" in df_pairs.columns
    has_numeric = all(c in df_pairs.columns for c in ["used_dx_m", "used_dy_m", "used_yaw_deg"])
    if not has_json and not has_numeric:
        raise KeyError(
            "Could not find transform columns. Expected T_used_forward_json or "
            "used_dx_m, used_dy_m, used_yaw_deg. Columns found: "
            f"{list(df_pairs.columns)}"
        )

    frames: List[Path] = [Path(df_pairs.iloc[0][frame_ref_col])]
    poses: List[np.ndarray] = [np.eye(4, dtype=np.float64)]
    T_map_sensor = np.eye(4, dtype=np.float64)

    for _, row in df_pairs.iterrows():
        curr_frame = Path(row[frame_curr_col])
        if has_json:
            T_forward = load_T_from_json(row["T_used_forward_json"])
        else:
            T_forward = pose2_to_T(
                float(row["used_dx_m"]),
                float(row["used_dy_m"]),
                math.radians(float(row["used_yaw_deg"])),
            )

        # Correct static-map accumulation: no inverse here.
        T_map_sensor = T_map_sensor @ T_forward
        frames.append(curr_frame)
        poses.append(T_map_sensor.copy())

    if t_ref_col is not None and t_curr_col is not None:
        times = [float(df_pairs.iloc[0][t_ref_col])]
        times.extend(float(v) for v in df_pairs[t_curr_col].tolist())
        keyframe_times_s = np.asarray(times[: len(frames)], dtype=np.float64)
    else:
        keyframe_times_s = np.asarray([path_timestamp_seconds(p) for p in frames], dtype=np.float64)

    return frames, poses, df_pairs, keyframe_times_s


# -----------------------------------------------------------------------------
# Radar odometry module/config loading and structural point extraction
# -----------------------------------------------------------------------------

def import_python_file(path: Path, module_name: str = "radar_odom_module") -> ModuleType:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Radar odometry script not found: {path}")
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import Python file: {path}")
    mod = importlib.util.module_from_spec(spec)

    # Important for Python 3.11+ dataclasses:
    # dataclass processing resolves annotations through sys.modules[cls.__module__].
    # If the dynamically imported module is not registered before exec_module(),
    # @dataclass classes in the radar odometry script can fail with:
    # AttributeError: 'NoneType' object has no attribute '__dict__'
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        # Avoid leaving a half-imported module behind after a failed import.
        sys.modules.pop(module_name, None)
        raise
    return mod


def resolve_radar_odom_script(explicit: Optional[Path]) -> Path:
    if explicit is not None:
        return Path(explicit)

    candidates = [
        Path(__file__).with_name("radar_odometry_fmt_gicp_submap_clean.py"),
        Path.cwd() / "radar_odometry_fmt_gicp_submap_clean.py",
        Path.cwd() / "scripts" / "radar_odometry" / "radar_odometry_fmt_gicp_submap_clean.py",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not locate radar_odometry_fmt_gicp_submap_clean.py automatically. "
        "Pass it explicitly with --radar-odom-script."
    )


def _dataclass_from_dict(cls, values: Dict[str, object]):
    fields = set(getattr(cls, "__dataclass_fields__", {}).keys())
    kwargs = {k: v for k, v in values.items() if k in fields}
    return cls(**kwargs)


def load_radar_configs(config_json: Path, radar_mod: ModuleType):
    cfg = json.loads(Path(config_json).read_text(encoding="utf-8"))
    if "geometry" not in cfg or "preprocess" not in cfg:
        raise KeyError(
            f"Expected 'geometry' and 'preprocess' in {config_json}. "
            f"Top-level keys found: {list(cfg.keys())}"
        )
    geom = _dataclass_from_dict(radar_mod.GeometryConfig, cfg["geometry"])
    pre_cfg = _dataclass_from_dict(radar_mod.PreprocessConfig, cfg["preprocess"])
    return geom, pre_cfg, cfg


def extract_radar_structural_points_fast(frame_path: Path, radar_mod: ModuleType, geom, pre_cfg) -> np.ndarray:
    """Extract exactly the structural points used by the radar hybrid branch.

    This mirrors extract_radar_frame_data(...)["pts"] but skips polar_to_cart_bilinear,
    which is unnecessary for plotting a sparse accumulated BEV map.
    """
    I_full = radar_mod.load_radar_png(Path(frame_path), transpose_after_load=geom.transpose_after_load)
    I, used_rmax_m = radar_mod.crop_polar_to_use_range(I_full, geom.r_max_m, geom.use_max_range_m)

    branch_raw = radar_mod.preprocess_branch(I, pre_cfg, use_wiener=False)
    mask = radar_mod.build_baseline_zscore_mask(branch_raw, pre_cfg)

    points_max_range_m = pre_cfg.points_max_range_m if pre_cfg.points_max_range_m is not None else 0.92 * float(used_rmax_m)
    points_max_range_m = min(float(points_max_range_m), float(used_rmax_m))

    pts = radar_mod.polar_indices_to_points(
        mask["mask"],
        mask["weight"],
        r_max_m=float(used_rmax_m),
        azimuth_ccw=bool(geom.azimuth_ccw),
        az_offset_deg=float(geom.az_offset_deg),
        min_range_m=float(pre_cfg.points_min_range_m),
        max_range_m=float(points_max_range_m),
        max_points=int(pre_cfg.max_points),
        mirror_x=bool(geom.mirror_x),
    )
    return np.asarray(pts, dtype=np.float64)


# -----------------------------------------------------------------------------
# GPS helpers
# -----------------------------------------------------------------------------

def load_gps_csv_flexible(gps_csv: Path) -> pd.DataFrame:
    gps_csv = Path(gps_csv)
    if not gps_csv.exists():
        raise FileNotFoundError(f"GPS CSV not found: {gps_csv}")

    df = pd.read_csv(gps_csv, sep=";", engine="python")
    if len(df.columns) == 1 and ";" in str(df.columns[0]):
        col = str(df.columns[0])
        cols = [c.strip() for c in col.split(";")]
        raw = pd.read_csv(gps_csv, header=None, names=["raw"], dtype=str)
        split = raw["raw"].str.split(";", expand=True)
        split.columns = cols[: split.shape[1]]
        df = split

    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    required = ["latitude", "longitude", "time"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"GPS CSV is missing required column '{col}'. Columns found: {list(df.columns)}")

    for col in ["latitude", "longitude", "time", "accuracy", "altitude", "speed", "bearing"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "time"]).sort_values("time").reset_index(drop=True)
    return df


def compute_course_deg_from_metric_xy(xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) == 0:
        return np.zeros((0,), dtype=np.float64)
    if len(xy) == 1:
        return np.zeros((1,), dtype=np.float64)
    dx = np.gradient(xy[:, 0])
    dy = np.gradient(xy[:, 1])
    return np.degrees(np.arctan2(dy, dx)).astype(np.float64)


def bearing_north_cw_to_enu_yaw_deg(bearing_deg: np.ndarray) -> np.ndarray:
    return 90.0 - np.asarray(bearing_deg, dtype=np.float64)


def gps_metric_to_body_metric(gps_metric_xy: np.ndarray, yaw_deg: np.ndarray, gps_to_body_xy_m: np.ndarray) -> np.ndarray:
    gps_metric_xy = np.asarray(gps_metric_xy, dtype=np.float64)
    yaw_deg = np.asarray(yaw_deg, dtype=np.float64)
    out = np.zeros_like(gps_metric_xy)
    for i in range(len(gps_metric_xy)):
        out[i] = gps_metric_xy[i] + (rot2d_deg(yaw_deg[i]) @ gps_to_body_xy_m)
    return out


def interp_xy_series(t_src: np.ndarray, xy_src: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    t_src = np.asarray(t_src, dtype=np.float64)
    xy_src = np.asarray(xy_src, dtype=np.float64)
    t_query = np.asarray(t_query, dtype=np.float64)
    if len(t_src) == 0 or len(xy_src) == 0:
        return np.zeros((len(t_query), 2), dtype=np.float64)
    xq = np.interp(t_query, t_src, xy_src[:, 0], left=xy_src[0, 0], right=xy_src[-1, 0])
    yq = np.interp(t_query, t_src, xy_src[:, 1], left=xy_src[0, 1], right=xy_src[-1, 1])
    return np.column_stack([xq, yq])


def clip_history_by_time(t_src: np.ndarray, xy_src: np.ndarray, t_end: float) -> np.ndarray:
    t_src = np.asarray(t_src, dtype=np.float64)
    xy_src = np.asarray(xy_src, dtype=np.float64)
    mask = t_src <= float(t_end)
    if not np.any(mask):
        return xy_src[:1]
    return xy_src[mask]


# -----------------------------------------------------------------------------
# Plotting/video helpers
# -----------------------------------------------------------------------------

def make_static_figure(
    final_map_metric_xy: np.ndarray,
    traj_metric_xy: np.ndarray,
    gps_metric_xy: np.ndarray,
    gps_body_metric_xy: np.ndarray,
    args: argparse.Namespace,
    metric_crs: CRS,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    view_info: Dict[str, float],
    center_xy_metric: np.ndarray,
    body_origin_xy_metric_: np.ndarray,
    end_metric_xy: Optional[np.ndarray],
    start_end_distance_m: Optional[float],
    out_png: Path,
) -> None:
    view_center_lon, view_center_lat = metric_xy_to_lonlat(view_info["center_x"], view_info["center_y"], metric_crs)

    fig, ax = plt.subplots(figsize=(13, 13))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if not args.no_basemap:
        add_basemap_safe(ax, metric_crs=metric_crs, provider=None, zoom=args.basemap_zoom)

    if len(final_map_metric_xy) > 0:
        ax.scatter(
            final_map_metric_xy[:, 0], final_map_metric_xy[:, 1],
            s=args.point_size_bg, alpha=0.35, c="black", linewidths=0, zorder=10,
            label="Accumulated radar structural map",
        )

    if len(traj_metric_xy) > 0:
        ax.plot(
            traj_metric_xy[:, 0], traj_metric_xy[:, 1],
            linewidth=1.8, alpha=0.9, c="blue", zorder=20,
            label="Radar odometry path",
        )

    if args.plot_gps_raw and len(gps_metric_xy) > 0:
        ax.plot(gps_metric_xy[:, 0], gps_metric_xy[:, 1], linewidth=1.8, alpha=0.95, c="orange", zorder=22, label="GPS raw path")
        ax.scatter(gps_metric_xy[:, 0], gps_metric_xy[:, 1], s=10, alpha=0.6, c="orange", linewidths=0, zorder=23)

    if args.plot_gps_body_reference and len(gps_body_metric_xy) > 0:
        ax.plot(gps_body_metric_xy[:, 0], gps_body_metric_xy[:, 1], linewidth=1.8, alpha=0.95, c="limegreen", zorder=24, label="GPS body-reference path")
        ax.scatter(gps_body_metric_xy[:, 0], gps_body_metric_xy[:, 1], s=10, alpha=0.6, c="limegreen", linewidths=0, zorder=25)

    ax.scatter([center_xy_metric[0]], [center_xy_metric[1]], marker="+", s=180, linewidths=2.0, c="red", zorder=30, label="Start GPS / AOI center")
    ax.scatter([body_origin_xy_metric_[0]], [body_origin_xy_metric_[1]], marker="x", s=140, linewidths=2.0, c="cyan", zorder=32, label="Body/radar origin")

    if end_metric_xy is not None:
        ax.scatter([end_metric_xy[0]], [end_metric_xy[1]], marker="*", s=180, linewidths=1.5, c="magenta", zorder=31, label="End GPS coordinate")
        ax.plot([center_xy_metric[0], end_metric_xy[0]], [center_xy_metric[1], end_metric_xy[1]], linestyle="--", linewidth=1.2, c="magenta", alpha=0.85, zorder=29, label="Start→End GPS chord")

    dim_text = (
        f"mode: {args.view_mode}\n"
        f"view: {view_info['width_m']:.1f} m × {view_info['height_m']:.1f} m\n"
        f"center xy: ({view_info['center_x']:.1f}, {view_info['center_y']:.1f})\n"
        f"raw bbox: {view_info['raw_width_m']:.1f} m × {view_info['raw_height_m']:.1f} m"
    )
    if start_end_distance_m is not None and np.isfinite(start_end_distance_m):
        dim_text += f"\nstart-end: {start_end_distance_m:.1f} m"
    ax.text(0.02, 0.02, dim_text, transform=ax.transAxes, va="bottom", ha="left", fontsize=10, bbox=dict(boxstyle="round", fc="white", alpha=0.85), zorder=100)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Projected x [m]")
    ax.set_ylabel("Projected y [m]")
    ax.set_title(
        "Accumulated radar structural map + OSM basemap + GPS\n"
        f"view={args.view_mode} | Body→ENU={args.body_to_enu_yaw_deg:.1f}° | "
        f"GPS→Body=({args.gps_to_body_x_m:.1f}, {args.gps_to_body_y_m:.1f}) m | "
        f"view center=({view_center_lat:.7f}, {view_center_lon:.7f})"
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=args.static_dpi, bbox_inches="tight")
    plt.close(fig)


def make_frame_figure(
    cumulative_xy: np.ndarray,
    current_xy: np.ndarray,
    traj_xy: np.ndarray,
    gps_raw_hist_xy: Optional[np.ndarray],
    gps_raw_curr_xy: Optional[np.ndarray],
    gps_body_hist_xy: Optional[np.ndarray],
    gps_body_curr_xy: Optional[np.ndarray],
    frame_idx: int,
    total_frames: int,
    out_png: Path,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    args: argparse.Namespace,
    metric_crs: CRS,
    center_xy_metric: np.ndarray,
    body_origin_xy_metric_: np.ndarray,
    end_metric_xy: Optional[np.ndarray],
    view_info: Dict[str, float],
    start_end_distance_m: Optional[float],
) -> None:
    fig, ax = plt.subplots(figsize=(args.video_figsize, args.video_figsize))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    if not args.no_basemap and not args.no_basemap_video:
        add_basemap_safe(ax, metric_crs=metric_crs, provider=None, zoom=args.basemap_zoom)

    if len(cumulative_xy) > 0:
        ax.scatter(cumulative_xy[:, 0], cumulative_xy[:, 1], s=args.point_size_bg, alpha=args.alpha_bg, c="black", linewidths=0, zorder=10, label="accumulated radar map")
    if len(current_xy) > 0:
        ax.scatter(current_xy[:, 0], current_xy[:, 1], s=args.point_size_curr, alpha=args.alpha_curr, c="red", linewidths=0, zorder=20, label="current radar frame")
    if len(traj_xy) > 0:
        ax.plot(traj_xy[:, 0], traj_xy[:, 1], linewidth=1.6, alpha=0.95, c="blue", zorder=25, label="radar trajectory")
        ax.scatter(traj_xy[-1, 0], traj_xy[-1, 1], s=45, c="blue", alpha=1.0, zorder=26)

    if args.plot_gps_raw and gps_raw_hist_xy is not None and len(gps_raw_hist_xy) > 0:
        ax.plot(gps_raw_hist_xy[:, 0], gps_raw_hist_xy[:, 1], linewidth=1.6, alpha=0.95, c="orange", zorder=21, label="GPS raw")
    if args.plot_gps_raw and gps_raw_curr_xy is not None and len(gps_raw_curr_xy) > 0:
        ax.scatter(gps_raw_curr_xy[:, 0], gps_raw_curr_xy[:, 1], s=55, c="orange", alpha=1.0, edgecolors="black", linewidths=0.5, zorder=27)

    if args.plot_gps_body_reference and gps_body_hist_xy is not None and len(gps_body_hist_xy) > 0:
        ax.plot(gps_body_hist_xy[:, 0], gps_body_hist_xy[:, 1], linewidth=1.6, alpha=0.95, c="limegreen", zorder=22, label="GPS body-ref")
    if args.plot_gps_body_reference and gps_body_curr_xy is not None and len(gps_body_curr_xy) > 0:
        ax.scatter(gps_body_curr_xy[:, 0], gps_body_curr_xy[:, 1], s=55, c="limegreen", alpha=1.0, edgecolors="black", linewidths=0.5, zorder=28)

    ax.scatter([center_xy_metric[0]], [center_xy_metric[1]], marker="+", s=120, linewidths=2.0, c="red", zorder=30, label="Start GPS")
    ax.scatter([body_origin_xy_metric_[0]], [body_origin_xy_metric_[1]], marker="x", s=100, linewidths=2.0, c="cyan", zorder=32, label="Body/radar origin")
    if end_metric_xy is not None:
        ax.scatter([end_metric_xy[0]], [end_metric_xy[1]], marker="*", s=130, linewidths=1.3, c="magenta", zorder=31, label="End GPS")
        ax.plot([center_xy_metric[0], end_metric_xy[0]], [center_xy_metric[1], end_metric_xy[1]], linestyle="--", linewidth=1.0, c="magenta", alpha=0.85, zorder=29)

    dim_text = (
        f"mode: {args.view_mode}\n"
        f"view: {view_info['width_m']:.1f} m × {view_info['height_m']:.1f} m\n"
        f"center xy: ({view_info['center_x']:.1f}, {view_info['center_y']:.1f})\n"
        f"raw bbox: {view_info['raw_width_m']:.1f} m × {view_info['raw_height_m']:.1f} m"
    )
    if start_end_distance_m is not None and np.isfinite(start_end_distance_m):
        dim_text += f"\nstart-end: {start_end_distance_m:.1f} m"
    ax.text(0.02, 0.02, dim_text, transform=ax.transAxes, va="bottom", ha="left", fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.85), zorder=100)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Projected x [m]")
    ax.set_ylabel("Projected y [m]")
    ax.set_title(
        f"Accumulated radar + basemap + GPS | frame {frame_idx + 1}/{total_frames} | view={args.view_mode}\n"
        f"Body→ENU={args.body_to_enu_yaw_deg:.1f}° | GPS→Body=({args.gps_to_body_x_m:.1f}, {args.gps_to_body_y_m:.1f}) m"
    )
    ax.grid(True, linewidth=0.3, alpha=0.45)
    ax.legend(loc="upper right")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.08, top=0.90)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(out_png, dpi=args.video_dpi)
    finally:
        plt.close(fig)
        plt.close("all")
        if args.gc_every_frame:
            gc.collect()


def assemble_video_from_pngs(png_paths: List[Path], out_mp4: Optional[Path], out_gif: Optional[Path], fps: int) -> None:
    if out_mp4 is not None:
        try:
            with imageio.get_writer(out_mp4, fps=int(fps), codec="libx264", quality=8) as writer:
                for p in png_paths:
                    writer.append_data(imageio.imread(p))
            print("Saved MP4:", out_mp4)
        except Exception as exc:
            print(f"[WARN] MP4 writing failed: {type(exc).__name__}: {exc}")
            print("[WARN] PNG frames were still written; assemble with ffmpeg if needed.")

    if out_gif is not None:
        with imageio.get_writer(out_gif, mode="I", fps=int(fps)) as writer:
            for p in png_paths:
                writer.append_data(imageio.imread(p))
        print("Saved GIF:", out_gif)


# -----------------------------------------------------------------------------
# CLI and main
# -----------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Build an accumulated Radar BEV map from radar pair_transforms.csv")
    ap.add_argument("--run-dir", type=Path, required=True, help="Radar odometry output directory containing pair_transforms.csv and config_effective.json")
    ap.add_argument("--pair-csv", type=Path, default=None)
    ap.add_argument("--config-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--radar-odom-script", type=Path, default=None, help="Path to radar_odometry_fmt_gicp_submap_clean.py")

    ap.add_argument("--start-lat", type=float, required=True)
    ap.add_argument("--start-lon", type=float, required=True)
    ap.add_argument("--end-lat", type=float, default=None)
    ap.add_argument("--end-lon", type=float, default=None)
    ap.add_argument("--body-to-enu-yaw-deg", type=float, required=True, help="Yaw from body/radar x-axis to ENU East axis, positive CCW")
    ap.add_argument("--gps-to-body-x-m", type=float, default=0.0, help="GPS origin -> body origin x, expressed in body coordinates")
    ap.add_argument("--gps-to-body-y-m", type=float, default=0.0, help="GPS origin -> body origin y, expressed in body coordinates")
    ap.add_argument("--sensor-to-body-yaw-deg", type=float, default=0.0, help="Extra radar-map frame -> body yaw. Keep 0 if radar geometry is already body-aligned.")
    ap.add_argument("--sensor-to-body-x-m", type=float, default=0.0, help="Extra radar-map frame -> body x translation. Usually 0.")
    ap.add_argument("--sensor-to-body-y-m", type=float, default=0.0, help="Extra radar-map frame -> body y translation. Usually 0.")

    ap.add_argument("--gps-csv", type=Path, default=None)
    ap.add_argument("--gps-heading-source", type=str, default="course_from_positions", choices=["course_from_positions", "bearing_column"])
    ap.add_argument("--no-gps", action="store_true")
    ap.add_argument("--plot-gps-raw", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--plot-gps-body-reference", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--use-gps-bounds-for-view", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--show-gps-history-in-video", action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument("--view-mode", type=str, default="zoom_out", choices=["zoom_out", "follow_vehicle"])
    ap.add_argument("--view-padding-m", type=float, default=60.0)
    ap.add_argument("--min-view-half-size-m", type=float, default=150.0)
    ap.add_argument("--square-view", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--map-radius-m", type=float, default=220.0, help="Fallback view radius if all automatic bounds are disabled")
    ap.add_argument("--follow-vehicle-radius-m", type=float, default=70.0)
    ap.add_argument("--follow-extra-padding-m", type=float, default=0.0)
    ap.add_argument("--use-end-coordinate-for-view", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-radar-map-bounds-for-view", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--use-trajectory-bounds-for-view", action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument("--max-keyframes", type=int, default=None)
    ap.add_argument("--display-voxel-size-m", type=float, default=0.20)
    ap.add_argument("--max-display-points-per-frame", type=int, default=12000)
    ap.add_argument("--max-cumulative-points", type=int, default=300000)
    ap.add_argument("--point-size-bg", type=float, default=0.35)
    ap.add_argument("--point-size-curr", type=float, default=0.90)
    ap.add_argument("--alpha-bg", type=float, default=0.28)
    ap.add_argument("--alpha-curr", type=float, default=0.90)

    ap.add_argument("--no-basemap", action="store_true")
    ap.add_argument("--no-basemap-video", action="store_true")
    ap.add_argument("--basemap-zoom", type=int, default=None)
    ap.add_argument("--static-dpi", type=int, default=200)
    ap.add_argument("--video-dpi", type=int, default=110)
    ap.add_argument("--video-figsize", type=float, default=12.0)
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--save-gif", action="store_true")
    ap.add_argument("--resume-rendering", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--gc-every-frame", action=argparse.BooleanOptionalAction, default=True)
    return ap


def main() -> None:
    args = build_argparser().parse_args()

    run_dir = Path(args.run_dir)
    pair_csv = Path(args.pair_csv) if args.pair_csv is not None else run_dir / "pair_transforms.csv"
    config_json = Path(args.config_json) if args.config_json is not None else run_dir / "config_effective.json"
    out_dir = Path(args.out_dir) if args.out_dir is not None else run_dir / "radar_bev_basemap_overlay"
    out_dir.mkdir(parents=True, exist_ok=True)

    radar_script = resolve_radar_odom_script(args.radar_odom_script)
    radar_mod = import_python_file(radar_script)
    geom, pre_cfg, raw_config = load_radar_configs(config_json, radar_mod)

    frames, map_poses, df_pairs, keyframe_times_s = load_map_poses_from_pair_transforms(pair_csv)
    if args.max_keyframes is not None and args.max_keyframes > 0:
        frames = frames[: int(args.max_keyframes)]
        map_poses = map_poses[: int(args.max_keyframes)]
        keyframe_times_s = keyframe_times_s[: int(args.max_keyframes)]

    print("PAIR_CSV          =", pair_csv)
    print("CONFIG_JSON       =", config_json)
    print("RADAR_ODOM_SCRIPT =", radar_script)
    print("OUT_DIR           =", out_dir)
    print("Loaded keyframes  =", len(frames))
    print("First frame       =", frames[0])
    print("Last frame        =", frames[-1])
    print("Geometry az offset=", getattr(geom, "az_offset_deg", None), "deg")
    print("Geometry mirror_x =", getattr(geom, "mirror_x", None))

    metric_crs = utm_crs_from_lonlat(args.start_lon, args.start_lat)
    center_x, center_y = lonlat_to_metric_xy(args.start_lon, args.start_lat, metric_crs)
    center_xy_metric = np.array([center_x, center_y], dtype=np.float64)

    end_metric_xy = None
    start_end_distance_m: Optional[float] = None
    if args.use_end_coordinate_for_view and args.end_lat is not None and args.end_lon is not None:
        end_x, end_y = lonlat_to_metric_xy(args.end_lon, args.end_lat, metric_crs)
        end_metric_xy = np.array([end_x, end_y], dtype=np.float64)
        start_end_distance_m = float(np.linalg.norm(end_metric_xy - center_xy_metric))

    gps_to_body_xy_m = np.array([args.gps_to_body_x_m, args.gps_to_body_y_m], dtype=np.float64)
    body_origin_xy_metric_ = body_origin_metric_xy(args.body_to_enu_yaw_deg, gps_to_body_xy_m, center_x, center_y)
    sensor_to_body_xy_m = np.array([args.sensor_to_body_x_m, args.sensor_to_body_y_m], dtype=np.float64)

    print("metric_crs        =", metric_crs)
    print("Start GPS metric  =", center_xy_metric)
    print("Body/radar origin =", body_origin_xy_metric_)
    if start_end_distance_m is not None:
        print("Start-end chord   = %.2f m" % start_end_distance_m)

    # ------------------------------------------------------------
    # Radar accumulation data
    # ------------------------------------------------------------
    map_frames_metric_xy: List[np.ndarray] = []
    traj_body_xy_list: List[Tuple[float, float]] = []

    for k, (frame_path, T_map_sensor) in enumerate(zip(frames, map_poses)):
        pts_sensor = extract_radar_structural_points_fast(frame_path, radar_mod, geom, pre_cfg)
        pts_map_sensor0 = transform_points(T_map_sensor, pts_sensor)

        pts_body_xy = sensor_points_to_body_xy(
            pts_map_sensor0[:, :2],
            sensor_to_body_yaw_deg=args.sensor_to_body_yaw_deg,
            sensor_to_body_xy_m=sensor_to_body_xy_m,
        )
        pts_body_xy = downsample_xy_voxel(pts_body_xy, args.display_voxel_size_m)
        pts_body_xy = maybe_limit_points(pts_body_xy, args.max_display_points_per_frame)

        pts_metric_xy = body_points_to_metric_enu(pts_body_xy, args.body_to_enu_yaw_deg, body_origin_xy_metric_)
        map_frames_metric_xy.append(pts_metric_xy)

        traj_sensor_xy = np.array([[float(T_map_sensor[0, 3]), float(T_map_sensor[1, 3])]], dtype=np.float64)
        traj_body_xy = sensor_points_to_body_xy(traj_sensor_xy, args.sensor_to_body_yaw_deg, sensor_to_body_xy_m)
        traj_body_xy_list.append((float(traj_body_xy[0, 0]), float(traj_body_xy[0, 1])))

        if (k + 1) % 25 == 0 or k == 0 or k == len(frames) - 1:
            print(f"[LOAD] {k + 1:04d}/{len(frames):04d} | points={len(pts_metric_xy):6d} | {Path(frame_path).name}")

    traj_body_xy_all = np.asarray(traj_body_xy_list, dtype=np.float64)
    traj_metric_xy_all = body_points_to_metric_enu(traj_body_xy_all, args.body_to_enu_yaw_deg, body_origin_xy_metric_)

    # ------------------------------------------------------------
    # GPS data
    # ------------------------------------------------------------
    gps_enabled = (args.gps_csv is not None) and (not args.no_gps)
    gps_times_s = np.zeros((0,), dtype=np.float64)
    gps_metric_xy = np.zeros((0, 2), dtype=np.float64)
    gps_body_metric_xy = np.zeros((0, 2), dtype=np.float64)
    gps_interp_metric_xy = np.zeros((len(frames), 2), dtype=np.float64)
    gps_body_interp_metric_xy = np.zeros((len(frames), 2), dtype=np.float64)

    if gps_enabled:
        gps_df = load_gps_csv_flexible(Path(args.gps_csv))
        gps_times_s = gps_df["time"].to_numpy(dtype=np.float64)
        gps_metric_xy = np.array(
            [lonlat_to_metric_xy(lon, lat, metric_crs) for lon, lat in zip(gps_df["longitude"], gps_df["latitude"])],
            dtype=np.float64,
        )
        if args.gps_heading_source == "bearing_column" and "bearing" in gps_df.columns:
            gps_heading_deg = bearing_north_cw_to_enu_yaw_deg(gps_df["bearing"].to_numpy(dtype=np.float64))
        else:
            gps_heading_deg = compute_course_deg_from_metric_xy(gps_metric_xy)
        gps_body_metric_xy = gps_metric_to_body_metric(gps_metric_xy, gps_heading_deg, gps_to_body_xy_m)
        gps_interp_metric_xy = interp_xy_series(gps_times_s, gps_metric_xy, keyframe_times_s)
        gps_body_interp_metric_xy = interp_xy_series(gps_times_s, gps_body_metric_xy, keyframe_times_s)
        print("GPS samples       =", len(gps_df))
        print("GPS time range    =", gps_times_s[0], "->", gps_times_s[-1])

    # ------------------------------------------------------------
    # View bounds
    # ------------------------------------------------------------
    view_point_sets: List[np.ndarray] = [center_xy_metric.reshape(1, 2), body_origin_xy_metric_.reshape(1, 2)]
    if end_metric_xy is not None:
        view_point_sets.append(end_metric_xy.reshape(1, 2))
    if args.use_trajectory_bounds_for_view:
        view_point_sets.append(traj_metric_xy_all)
    if args.use_radar_map_bounds_for_view and map_frames_metric_xy:
        final_for_bounds = np.concatenate(map_frames_metric_xy, axis=0)
        final_for_bounds = maybe_limit_points(final_for_bounds, args.max_cumulative_points)
        view_point_sets.append(final_for_bounds)
    if gps_enabled and args.use_gps_bounds_for_view:
        if args.plot_gps_raw and len(gps_metric_xy) > 0:
            view_point_sets.append(gps_metric_xy)
        if args.plot_gps_body_reference and len(gps_body_metric_xy) > 0:
            view_point_sets.append(gps_body_metric_xy)

    global_xmin, global_xmax, global_ymin, global_ymax, global_view_info = compute_view_bounds_from_points(
        point_sets=view_point_sets,
        padding_m=args.view_padding_m,
        min_half_size_m=args.min_view_half_size_m,
        square_view=args.square_view,
    )

    if args.view_mode == "follow_vehicle":
        static_center_xy = traj_metric_xy_all[-1]
        half = float(args.follow_vehicle_radius_m + args.follow_extra_padding_m)
        xmin, xmax = float(static_center_xy[0] - half), float(static_center_xy[0] + half)
        ymin, ymax = float(static_center_xy[1] - half), float(static_center_xy[1] + half)
        view_info = {
            "center_x": float(static_center_xy[0]),
            "center_y": float(static_center_xy[1]),
            "width_m": float(xmax - xmin),
            "height_m": float(ymax - ymin),
            "raw_width_m": float(global_view_info["raw_width_m"]),
            "raw_height_m": float(global_view_info["raw_height_m"]),
            "padding_m": float(args.follow_extra_padding_m),
        }
    else:
        xmin, xmax, ymin, ymax = global_xmin, global_xmax, global_ymin, global_ymax
        view_info = global_view_info

    print("View bounds:")
    print("  xmin/xmax    = %.2f / %.2f" % (xmin, xmax))
    print("  ymin/ymax    = %.2f / %.2f" % (ymin, ymax))
    print("  width/height = %.2f m / %.2f m" % (view_info["width_m"], view_info["height_m"]))

    # ------------------------------------------------------------
    # Static figure
    # ------------------------------------------------------------
    final_map_metric_xy = np.concatenate(map_frames_metric_xy, axis=0) if map_frames_metric_xy else np.zeros((0, 2), dtype=np.float64)
    final_map_metric_xy = maybe_limit_points(final_map_metric_xy, args.max_cumulative_points)

    static_png = out_dir / f"final_accumulated_radar_basemap_overlay_{args.view_mode}_with_gps.png"
    make_static_figure(
        final_map_metric_xy=final_map_metric_xy,
        traj_metric_xy=traj_metric_xy_all,
        gps_metric_xy=gps_metric_xy if gps_enabled else np.zeros((0, 2), dtype=np.float64),
        gps_body_metric_xy=gps_body_metric_xy if gps_enabled else np.zeros((0, 2), dtype=np.float64),
        args=args,
        metric_crs=metric_crs,
        xlim=(xmin, xmax),
        ylim=(ymin, ymax),
        view_info=view_info,
        center_xy_metric=center_xy_metric,
        body_origin_xy_metric_=body_origin_xy_metric_,
        end_metric_xy=end_metric_xy,
        start_end_distance_m=start_end_distance_m,
        out_png=static_png,
    )
    print("Saved static PNG:", static_png)

    mp4_path = None
    gif_path = None
    video_frames_dir = None

    if not args.no_video:
        video_frames_dir = out_dir / f"video_frames_{args.view_mode}_with_gps"
        if video_frames_dir.exists() and not args.resume_rendering:
            shutil.rmtree(video_frames_dir)
        video_frames_dir.mkdir(parents=True, exist_ok=True)

        png_paths: List[Path] = []
        cumulative_chunks: List[np.ndarray] = []

        for k, pts_xy in enumerate(map_frames_metric_xy):
            cumulative_chunks.append(pts_xy)
            cumulative_xy = np.concatenate(cumulative_chunks, axis=0)
            cumulative_xy = maybe_limit_points(cumulative_xy, args.max_cumulative_points)
            traj_xy = traj_metric_xy_all[: k + 1]
            t_curr = float(keyframe_times_s[k])

            gps_raw_hist_xy = None
            gps_raw_curr_xy = None
            gps_body_hist_xy = None
            gps_body_curr_xy = None
            if gps_enabled and len(gps_times_s) > 0:
                if args.show_gps_history_in_video:
                    if args.plot_gps_raw and len(gps_metric_xy) > 0:
                        gps_raw_hist_xy = clip_history_by_time(gps_times_s, gps_metric_xy, t_curr)
                    if args.plot_gps_body_reference and len(gps_body_metric_xy) > 0:
                        gps_body_hist_xy = clip_history_by_time(gps_times_s, gps_body_metric_xy, t_curr)
                else:
                    if args.plot_gps_raw and len(gps_metric_xy) > 0:
                        gps_raw_hist_xy = gps_metric_xy
                    if args.plot_gps_body_reference and len(gps_body_metric_xy) > 0:
                        gps_body_hist_xy = gps_body_metric_xy

                if args.plot_gps_raw and len(gps_interp_metric_xy) > 0:
                    gps_raw_curr_xy = gps_interp_metric_xy[k : k + 1]
                if args.plot_gps_body_reference and len(gps_body_interp_metric_xy) > 0:
                    gps_body_curr_xy = gps_body_interp_metric_xy[k : k + 1]

            if args.view_mode == "follow_vehicle":
                current_center_xy = traj_xy[-1]
                half = float(args.follow_vehicle_radius_m + args.follow_extra_padding_m)
                frame_xmin = float(current_center_xy[0] - half)
                frame_xmax = float(current_center_xy[0] + half)
                frame_ymin = float(current_center_xy[1] - half)
                frame_ymax = float(current_center_xy[1] + half)
                frame_view_info = {
                    "center_x": float(current_center_xy[0]),
                    "center_y": float(current_center_xy[1]),
                    "width_m": float(frame_xmax - frame_xmin),
                    "height_m": float(frame_ymax - frame_ymin),
                    "raw_width_m": float(global_view_info["raw_width_m"]),
                    "raw_height_m": float(global_view_info["raw_height_m"]),
                    "padding_m": float(args.follow_extra_padding_m),
                }
            else:
                frame_xmin, frame_xmax, frame_ymin, frame_ymax = xmin, xmax, ymin, ymax
                frame_view_info = view_info

            out_png = video_frames_dir / f"frame_{k:05d}.png"
            if args.resume_rendering and out_png.exists():
                png_paths.append(out_png)
                print(f"[SKIP]   {k + 1:04d}/{len(map_frames_metric_xy):04d} -> {out_png.name}")
                continue

            make_frame_figure(
                cumulative_xy=cumulative_xy,
                current_xy=pts_xy,
                traj_xy=traj_xy,
                gps_raw_hist_xy=gps_raw_hist_xy,
                gps_raw_curr_xy=gps_raw_curr_xy,
                gps_body_hist_xy=gps_body_hist_xy,
                gps_body_curr_xy=gps_body_curr_xy,
                frame_idx=k,
                total_frames=len(map_frames_metric_xy),
                out_png=out_png,
                xlim=(frame_xmin, frame_xmax),
                ylim=(frame_ymin, frame_ymax),
                args=args,
                metric_crs=metric_crs,
                center_xy_metric=center_xy_metric,
                body_origin_xy_metric_=body_origin_xy_metric_,
                end_metric_xy=end_metric_xy,
                view_info=frame_view_info,
                start_end_distance_m=start_end_distance_m,
            )
            png_paths.append(out_png)
            print(f"[RENDER] {k + 1:04d}/{len(map_frames_metric_xy):04d} -> {out_png.name}")

        mp4_path = out_dir / f"radar_bev_accumulation_basemap_{args.view_mode}_with_gps.mp4"
        gif_path = out_dir / f"radar_bev_accumulation_basemap_{args.view_mode}_with_gps.gif" if args.save_gif else None
        assemble_video_from_pngs(png_paths=png_paths, out_mp4=mp4_path, out_gif=gif_path, fps=args.fps)

    summary = {
        "pair_csv": str(pair_csv),
        "config_json": str(config_json),
        "radar_odom_script": str(radar_script),
        "output_dir": str(out_dir),
        "view_mode": args.view_mode,
        "num_keyframes": int(len(map_frames_metric_xy)),
        "start_lat": float(args.start_lat),
        "start_lon": float(args.start_lon),
        "end_lat": float(args.end_lat) if args.end_lat is not None else None,
        "end_lon": float(args.end_lon) if args.end_lon is not None else None,
        "metric_crs": str(metric_crs),
        "center_x": float(center_x),
        "center_y": float(center_y),
        "body_origin_x": float(body_origin_xy_metric_[0]),
        "body_origin_y": float(body_origin_xy_metric_[1]),
        "body_to_enu_yaw_deg": float(args.body_to_enu_yaw_deg),
        "gps_to_body_x_m": float(args.gps_to_body_x_m),
        "gps_to_body_y_m": float(args.gps_to_body_y_m),
        "sensor_to_body_yaw_deg": float(args.sensor_to_body_yaw_deg),
        "sensor_to_body_x_m": float(args.sensor_to_body_x_m),
        "sensor_to_body_y_m": float(args.sensor_to_body_y_m),
        "gps_enabled": bool(gps_enabled),
        "num_gps_samples": int(len(gps_times_s)),
        "view_bounds": {
            "xmin": float(xmin),
            "xmax": float(xmax),
            "ymin": float(ymin),
            "ymax": float(ymax),
            "width_m": float(view_info["width_m"]),
            "height_m": float(view_info["height_m"]),
            "raw_width_m": float(view_info["raw_width_m"]),
            "raw_height_m": float(view_info["raw_height_m"]),
            "view_center_x": float(view_info["center_x"]),
            "view_center_y": float(view_info["center_y"]),
        },
        "start_end_distance_m": float(start_end_distance_m) if start_end_distance_m is not None and np.isfinite(start_end_distance_m) else None,
        "display_voxel_size_m": float(args.display_voxel_size_m),
        "max_display_points_per_frame": int(args.max_display_points_per_frame),
        "max_cumulative_points": int(args.max_cumulative_points),
        "static_png": str(static_png),
        "video_frames_dir": str(video_frames_dir) if video_frames_dir is not None else None,
        "mp4": str(mp4_path) if mp4_path is not None else None,
        "gif": str(gif_path) if gif_path is not None else None,
        "radar_geometry": raw_config.get("geometry", {}),
        "radar_preprocess": raw_config.get("preprocess", {}),
        "convention": {
            "pair_transform_used": "T_used_forward_json",
            "accumulation": "T_map_sensor_k = T_map_sensor_{k-1} @ T_used_forward_k",
            "important": "Do not invert T_used_forward for this static-map accumulation.",
        },
    }
    summary_path = out_dir / f"radar_basemap_overlay_summary_{args.view_mode}_with_gps.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved summary:", summary_path)


if __name__ == "__main__":
    main()
