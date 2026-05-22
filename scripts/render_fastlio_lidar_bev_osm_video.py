#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from tqdm import tqdm

try:
    import contextily as ctx
except Exception:
    ctx = None


# ----------------------------
# Geometry helpers
# ----------------------------

def wrap_pi(a: float) -> float:
    return (float(a) + math.pi) % (2.0 * math.pi) - math.pi


def pose2_to_T(x: float, y: float, yaw_rad: float) -> np.ndarray:
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    T = np.eye(3, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 2] = float(x)
    T[1, 2] = float(y)
    return T


def apply_T_xy(T: np.ndarray, xy: np.ndarray) -> np.ndarray:
    if xy.size == 0:
        return xy.reshape(-1, 2)
    ones = np.ones((xy.shape[0], 1), dtype=np.float64)
    homo = np.hstack([xy, ones])
    out = (T @ homo.T).T
    return out[:, :2]


def invert_T2(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    t = T[:2, 2]
    Ti = np.eye(3, dtype=np.float64)
    Ti[:2, :2] = R.T
    Ti[:2, 2] = -R.T @ t
    return Ti


def translation_T(tx: float, ty: float) -> np.ndarray:
    T = np.eye(3, dtype=np.float64)
    T[0, 2] = float(tx)
    T[1, 2] = float(ty)
    return T


def centered_yaw_T(center_xy: np.ndarray, yaw_deg: float, tx_m: float = 0.0, ty_m: float = 0.0) -> np.ndarray:
    """Manual global correction in map coordinates.

    The yaw is applied around center_xy, not around the EPSG:3857 origin.
    This avoids catastrophic rotations around huge Web-Mercator coordinates.
    Then tx/ty are applied in map meters.
    """
    center_xy = np.asarray(center_xy, dtype=np.float64).reshape(2)
    T_to_center = translation_T(center_xy[0], center_xy[1])
    T_from_center = translation_T(-center_xy[0], -center_xy[1])
    R = pose2_to_T(0.0, 0.0, math.radians(float(yaw_deg)))
    Tr = translation_T(float(tx_m), float(ty_m))
    return Tr @ T_to_center @ R @ T_from_center


def select_xyz_from_points(pts: np.ndarray, point_layout: str,
                           point_x_sign: float,
                           point_y_sign: float,
                           point_z_sign: float) -> np.ndarray:
    """Extract xyz from a flat point array according to a compact layout string.

    Examples:
      xyzi -> columns x=0, y=1, z=2
      xzyi -> columns x=0, y=2, z=1
      yxzi -> columns x=1, y=0, z=2

    Extra columns in the binary point stride are allowed and ignored.
    """
    layout = str(point_layout).lower().strip()
    if not layout:
        raise ValueError('Empty --point-layout.')
    for ch in 'xyz':
        if ch not in layout:
            raise ValueError(f'--point-layout must contain {ch!r}. Got: {point_layout!r}')
    max_idx = max(layout.index('x'), layout.index('y'), layout.index('z'))
    if pts.shape[1] <= max_idx:
        raise ValueError(
            f'Point layout {point_layout!r} requires column index {max_idx}, '
            f'but loaded point stride has only {pts.shape[1]} columns.'
        )
    xyz = np.empty((pts.shape[0], 3), dtype=np.float64)
    xyz[:, 0] = pts[:, layout.index('x')].astype(np.float64) * float(point_x_sign)
    xyz[:, 1] = pts[:, layout.index('y')].astype(np.float64) * float(point_y_sign)
    xyz[:, 2] = pts[:, layout.index('z')].astype(np.float64) * float(point_z_sign)
    return xyz


def estimate_se2(src_xy: np.ndarray, dst_xy: np.ndarray) -> Tuple[np.ndarray, dict]:
    if len(src_xy) < 2 or len(dst_xy) < 2 or len(src_xy) != len(dst_xy):
        raise ValueError('Need at least 2 matched points with same length.')

    src_cent = src_xy.mean(axis=0)
    dst_cent = dst_xy.mean(axis=0)
    src0 = src_xy - src_cent
    dst0 = dst_xy - dst_cent

    H = src0.T @ dst0
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    t = dst_cent - R @ src_cent
    T = np.eye(3, dtype=np.float64)
    T[:2, :2] = R
    T[:2, 2] = t

    src_aligned = (R @ src_xy.T).T + t
    errs = np.linalg.norm(src_aligned - dst_xy, axis=1)
    yaw = math.atan2(R[1, 0], R[0, 0])
    info = {
        'rmse_m': float(np.sqrt(np.mean(errs ** 2))),
        'mean_err_m': float(np.mean(errs)),
        'median_err_m': float(np.median(errs)),
        'max_err_m': float(np.max(errs)),
        'yaw_deg': float(math.degrees(yaw)),
        'tx_m': float(t[0]),
        'ty_m': float(t[1]),
        'n_matches': int(len(src_xy)),
    }
    return T, info


# ----------------------------
# IO
# ----------------------------

def load_traj_df(fastlio_dir: Path, fastlio_time_shift_s: float) -> pd.DataFrame:
    traj_csv = fastlio_dir / 'trajectory_sensor_pose.csv'
    if not traj_csv.exists():
        raise FileNotFoundError(f'Missing file: {traj_csv}')
    df = pd.read_csv(traj_csv)
    needed = {'frame', 't_s', 'x_m', 'y_m', 'yaw_deg'}
    missing = needed - set(df.columns)
    if missing:
        raise RuntimeError(f'{traj_csv} missing columns: {sorted(missing)}')

    df = df.copy()
    df['t_s_raw'] = df['t_s'].astype(float)
    if abs(fastlio_time_shift_s) > 0.0:
        print(f'[INFO] Applying Fast-LIO time shift: -{fastlio_time_shift_s:.6f} s')
        df['t_s'] = df['t_s'].astype(float) - float(fastlio_time_shift_s)
    else:
        df['t_s'] = df['t_s'].astype(float)
    df = df.sort_values('t_s').reset_index(drop=True)
    return df


def load_effective_config(fastlio_dir: Path) -> dict:
    cfg_path = fastlio_dir / 'config_effective.json'
    if not cfg_path.exists():
        return {}
    return json.loads(cfg_path.read_text(encoding='utf-8'))


def load_gps_csv(gps_csv: Path, sep: str) -> pd.DataFrame:
    if not gps_csv.exists():
        raise FileNotFoundError(f'Missing GPS CSV: {gps_csv}')

    df = pd.read_csv(gps_csv, sep=sep)
    lower = {c.lower(): c for c in df.columns}
    required = ['latitude', 'longitude', 'time']
    for c in required:
        if c not in lower:
            raise RuntimeError(f'GPS CSV missing column {c!r}. Found: {list(df.columns)}')

    lat_col = lower['latitude']
    lon_col = lower['longitude']
    time_col = lower['time']
    speed_col = lower.get('speed', None)

    g = pd.DataFrame({
        't_s': pd.to_numeric(df[time_col], errors='coerce').astype(float),
        'latitude': pd.to_numeric(df[lat_col], errors='coerce').astype(float),
        'longitude': pd.to_numeric(df[lon_col], errors='coerce').astype(float),
    })
    if speed_col is not None:
        g['speed_mps'] = pd.to_numeric(df[speed_col], errors='coerce').fillna(0.0).astype(float)
    else:
        g['speed_mps'] = 0.0

    g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=['t_s', 'latitude', 'longitude']).copy()
    g = g.sort_values('t_s').drop_duplicates('t_s', keep='last').reset_index(drop=True)

    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    x, y = transformer.transform(g['longitude'].to_numpy(), g['latitude'].to_numpy())
    g['x_map'] = x
    g['y_map'] = y
    return g


def infer_pointcloud_stride_floats(raw: np.ndarray) -> int:
    n = raw.size
    for stride in [9, 8, 7, 6, 5, 4, 3]:
        if n % stride == 0:
            return stride
    raise RuntimeError(f'Cannot infer point stride from flat array of length {n}.')


def load_lidar_xy(frame_path: str, min_range_m: float, max_range_m: float,
                  min_z_m: float, max_z_m: float,
                  max_points_per_frame: int,
                  point_layout: str,
                  point_x_sign: float,
                  point_y_sign: float,
                  point_z_sign: float) -> np.ndarray:
    p = Path(frame_path)
    if not p.exists():
        raise FileNotFoundError(f'LiDAR frame not found: {p}')

    raw = np.fromfile(str(p), dtype=np.float32)
    stride = infer_pointcloud_stride_floats(raw)
    pts = raw.reshape(-1, stride)
    if pts.shape[1] < 3:
        raise RuntimeError(f'Frame {p} has invalid point shape {pts.shape}')

    xyz = select_xyz_from_points(
        pts=pts,
        point_layout=point_layout,
        point_x_sign=point_x_sign,
        point_y_sign=point_y_sign,
        point_z_sign=point_z_sign,
    )
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]
    r = np.hypot(x, y)
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    mask &= (r >= float(min_range_m)) & (r <= float(max_range_m))
    mask &= (z >= float(min_z_m)) & (z <= float(max_z_m))
    xy = np.stack([x[mask], y[mask]], axis=1)

    if max_points_per_frame > 0 and len(xy) > max_points_per_frame:
        idx = np.linspace(0, len(xy) - 1, max_points_per_frame).astype(int)
        xy = xy[idx]
    return xy


# ----------------------------
# Matching / alignment
# ----------------------------

def build_alignment_matches(traj_df: pd.DataFrame, gps_df: pd.DataFrame,
                            min_speed_for_alignment: float,
                            max_time_gap_s: float) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    gps_use = gps_df[gps_df['speed_mps'] >= float(min_speed_for_alignment)].copy()
    if len(gps_use) < 2:
        gps_use = gps_df.copy()

    t_traj = traj_df['t_s'].to_numpy(dtype=np.float64)
    t_gps = gps_use['t_s'].to_numpy(dtype=np.float64)

    overlap_start = max(float(t_traj.min()), float(t_gps.min()))
    overlap_end = min(float(t_traj.max()), float(t_gps.max()))
    if overlap_end <= overlap_start:
        raise RuntimeError(
            'Fast-LIO trajectory and GPS time ranges do not overlap enough.\n'
            f'Fast-LIO: {t_traj.min():.3f} -> {t_traj.max():.3f}\n'
            f'GPS     : {t_gps.min():.3f} -> {t_gps.max():.3f}'
        )

    mask = (t_traj >= overlap_start) & (t_traj <= overlap_end)
    q_times = t_traj[mask]
    if len(q_times) < 2:
        raise RuntimeError('Not enough Fast-LIO poses inside the GPS overlap interval.')

    left = np.searchsorted(t_gps, q_times, side='left') - 1
    left = np.clip(left, 0, len(t_gps) - 1)
    right = np.clip(left + 1, 0, len(t_gps) - 1)
    dt_l = np.abs(q_times - t_gps[left])
    dt_r = np.abs(q_times - t_gps[right])
    nearest = np.where(dt_l <= dt_r, left, right)
    nearest_dt = np.abs(q_times - t_gps[nearest])
    keep = nearest_dt <= float(max_time_gap_s)

    if int(keep.sum()) < 2:
        raise RuntimeError(
            f'Found overlap, but too few Fast-LIO/GPS matches within max_time_gap_s={max_time_gap_s}.\n'
            f'Overlap interval: {overlap_start:.3f} -> {overlap_end:.3f}\n'
            f'Candidate Fast-LIO poses in overlap: {len(q_times)}\n'
            f'Accepted matches: {int(keep.sum())}'
        )

    traj_use = traj_df.loc[mask].reset_index(drop=True).loc[keep].reset_index(drop=True)
    gps_idx = nearest[keep]
    gps_match = gps_use.iloc[gps_idx].reset_index(drop=True)

    src_xy = traj_use[['x_m', 'y_m']].to_numpy(dtype=np.float64)
    dst_xy = gps_match[['x_map', 'y_map']].to_numpy(dtype=np.float64)

    match_df = pd.DataFrame({
        'fastlio_t_s': traj_use['t_s'],
        'gps_t_s': gps_match['t_s'],
        'gps_dt_s': np.abs(traj_use['t_s'].to_numpy() - gps_match['t_s'].to_numpy()),
        'fastlio_x_m': traj_use['x_m'],
        'fastlio_y_m': traj_use['y_m'],
        'gps_x_map': gps_match['x_map'],
        'gps_y_map': gps_match['y_map'],
        'gps_speed_mps': gps_match['speed_mps'],
    })
    return src_xy, dst_xy, match_df


# ----------------------------
# Plotting / rendering
# ----------------------------

def compute_view_bounds(gps_xy: np.ndarray, traj_xy: np.ndarray, pad_m: float) -> Tuple[float, float, float, float]:
    all_xy = np.vstack([gps_xy, traj_xy])
    xmin = float(np.min(all_xy[:, 0])) - pad_m
    xmax = float(np.max(all_xy[:, 0])) + pad_m
    ymin = float(np.min(all_xy[:, 1])) - pad_m
    ymax = float(np.max(all_xy[:, 1])) + pad_m
    return xmin, xmax, ymin, ymax


def plot_alignment_debug(out_png: Path, gps_df: pd.DataFrame,
                         traj_xy_aligned: np.ndarray,
                         match_src_aligned: np.ndarray,
                         match_dst: np.ndarray,
                         zoom: int,
                         title_extra: str = '') -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.plot(gps_df['x_map'], gps_df['y_map'], label='GPS', linewidth=2)
    ax.plot(traj_xy_aligned[:, 0], traj_xy_aligned[:, 1], label='Fast-LIO aligned', linewidth=2)
    ax.scatter(match_dst[:, 0], match_dst[:, 1], s=8, label='GPS matches')
    ax.scatter(match_src_aligned[:, 0], match_src_aligned[:, 1], s=8, label='Fast-LIO matches (aligned)')
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(f'Fast-LIO vs GPS alignment {title_extra}'.strip())
    ax.legend()
    try:
        if ctx is not None:
            ctx.add_basemap(ax, crs='EPSG:3857', source=ctx.providers.OpenStreetMap.Mapnik, zoom=zoom)
    except Exception as e:
        print(f'[WARN] Could not add OSM basemap to debug plot: {e}')
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def render_video_frames(traj_df: pd.DataFrame, gps_df: pd.DataFrame, T_align: np.ndarray,
                        cfg: dict, out_dir: Path, video_every: int,
                        max_points_per_frame: int, max_accumulated_points: int,
                        zoom: int,
                        point_layout: str,
                        point_x_sign: float,
                        point_y_sign: float,
                        point_z_sign: float,
                        lidar_to_body_yaw_deg: float,
                        lidar_to_body_tx_m: float,
                        lidar_to_body_ty_m: float,
                        trajectory_pose_convention: str,
                        view_mode: str,
                        view_padding_m: float,
                        follow_radius_m: float) -> list[Path]:
    frames_dir = out_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)

    cloud = cfg.get('cloud', {}) if isinstance(cfg, dict) else {}
    min_range_m = float(cloud.get('min_range_m', 2.0))
    max_range_m = float(cloud.get('max_range_m', 150.0))
    min_z_m = float(cloud.get('min_z_m', -2.0))
    max_z_m = float(cloud.get('max_z_m', 3.0))

    T_lidar_to_body = pose2_to_T(
        float(lidar_to_body_tx_m),
        float(lidar_to_body_ty_m),
        math.radians(float(lidar_to_body_yaw_deg)),
    )

    traj_local = traj_df[['x_m', 'y_m']].to_numpy(dtype=np.float64)
    traj_aligned = apply_T_xy(T_align, traj_local)
    gps_xy = gps_df[['x_map', 'y_map']].to_numpy(dtype=np.float64)
    xmin, xmax, ymin, ymax = compute_view_bounds(gps_xy, traj_aligned, pad_m=float(view_padding_m))

    accum_xy = np.zeros((0, 2), dtype=np.float64)
    out_paths: list[Path] = []

    iter_idx = list(range(0, len(traj_df), max(1, int(video_every))))
    if len(traj_df) - 1 not in iter_idx:
        iter_idx.append(len(traj_df) - 1)

    for out_k, end_idx in enumerate(tqdm(iter_idx, desc='Rendering frames')):
        start_idx = 0 if out_k == 0 else iter_idx[out_k - 1] + 1
        for j in range(start_idx, end_idx + 1):
            row = traj_df.iloc[j]
            yaw = math.radians(float(row['yaw_deg']))
            T_pose = pose2_to_T(float(row['x_m']), float(row['y_m']), yaw)
            if trajectory_pose_convention == 'map_from_body':
                T_local = T_pose
            elif trajectory_pose_convention == 'body_from_map':
                T_local = invert_T2(T_pose)
            else:
                raise ValueError(f'Unknown trajectory_pose_convention: {trajectory_pose_convention}')
            xy_sensor = load_lidar_xy(
                frame_path=str(row['frame']),
                min_range_m=min_range_m,
                max_range_m=max_range_m,
                min_z_m=min_z_m,
                max_z_m=max_z_m,
                max_points_per_frame=max_points_per_frame,
                point_layout=point_layout,
                point_x_sign=point_x_sign,
                point_y_sign=point_y_sign,
                point_z_sign=point_z_sign,
            )
            xy_body = apply_T_xy(T_lidar_to_body, xy_sensor)
            xy_local = apply_T_xy(T_local, xy_body)
            xy_map = apply_T_xy(T_align, xy_local)
            if len(xy_map) > 0:
                accum_xy = np.vstack([accum_xy, xy_map])
                if max_accumulated_points > 0 and len(accum_xy) > max_accumulated_points:
                    keep_idx = np.linspace(0, len(accum_xy) - 1, max_accumulated_points).astype(int)
                    accum_xy = accum_xy[keep_idx]

        curr_traj = traj_aligned[: end_idx + 1]
        curr_gps = gps_xy[(gps_df['t_s'] >= traj_df.iloc[0]['t_s']) & (gps_df['t_s'] <= traj_df.iloc[end_idx]['t_s'])]

        fig, ax = plt.subplots(figsize=(10, 10))
        if len(accum_xy) > 0:
            ax.scatter(accum_xy[:, 0], accum_xy[:, 1], s=0.2, alpha=0.65, label='LiDAR BEV accumulated')
        if len(curr_gps) > 1:
            ax.plot(curr_gps[:, 0], curr_gps[:, 1], linewidth=2, label='GPS')
        if len(curr_traj) > 1:
            ax.plot(curr_traj[:, 0], curr_traj[:, 1], linewidth=2, label='Fast-LIO aligned')
        if len(curr_traj) > 0:
            ax.scatter(curr_traj[-1, 0], curr_traj[-1, 1], s=30, label='Current pose')

        if view_mode == 'full':
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
        elif view_mode == 'follow':
            if len(curr_traj) > 0:
                cx, cy = float(curr_traj[-1, 0]), float(curr_traj[-1, 1])
            else:
                cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
            r = float(follow_radius_m)
            ax.set_xlim(cx - r, cx + r)
            ax.set_ylim(cy - r, cy + r)
        else:
            raise ValueError(f'Unknown view_mode: {view_mode}')
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f'Fast-LIO LiDAR BEV over OSM | frame {end_idx+1}/{len(traj_df)}')
        ax.legend(loc='best')

        try:
            if ctx is not None:
                ctx.add_basemap(ax, crs='EPSG:3857', source=ctx.providers.OpenStreetMap.Mapnik, zoom=zoom)
        except Exception as e:
            if out_k == 0:
                print(f'[WARN] Could not add OSM basemap while rendering frames: {e}')

        fig.tight_layout()
        out_png = frames_dir / f'frame_{out_k:05d}.png'
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        out_paths.append(out_png)

    return out_paths


def write_video(frame_paths: list[Path], out_mp4: Path, fps: int) -> None:
    if not frame_paths:
        raise RuntimeError('No frame images to encode.')
    with imageio.get_writer(str(out_mp4), fps=int(fps), codec='libx264') as writer:
        for p in frame_paths:
            writer.append_data(imageio.imread(p))


def slice_traj_df(traj_df: pd.DataFrame, start_idx: int, end_idx: Optional[int]) -> pd.DataFrame:
    if len(traj_df) == 0:
        raise RuntimeError('Empty trajectory dataframe.')
    n = len(traj_df)
    sidx = int(start_idx)
    eidx = n - 1 if end_idx is None else int(end_idx)
    if sidx < 0 or sidx >= n:
        raise ValueError(f'--start-frame-idx out of range: {sidx}. Valid range: 0..{n-1}')
    if eidx < 0 or eidx >= n:
        raise ValueError(f'--end-frame-idx out of range: {eidx}. Valid range: 0..{n-1}')
    if eidx < sidx:
        raise ValueError(f'--end-frame-idx ({eidx}) must be >= --start-frame-idx ({sidx})')
    out = traj_df.iloc[sidx:eidx+1].copy().reset_index(drop=True)
    out['original_row_idx'] = np.arange(sidx, eidx + 1, dtype=int)
    return out


# ----------------------------
# Main
# ----------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Render Fast-LIO LiDAR BEV over OSM and compare against GPS.')
    ap.add_argument('--fastlio-dir', type=Path, required=True,
                    help='Directory containing trajectory_sensor_pose.csv and config_effective.json')
    ap.add_argument('--gps-csv', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--gps-sep', type=str, default=';')
    ap.add_argument('--fastlio-time-shift-s', type=float, default=0.0,
                    help='Value subtracted from Fast-LIO timestamps before GPS matching.')
    ap.add_argument('--video-every', type=int, default=10,
                    help='Render one output frame every N trajectory nodes.')
    ap.add_argument('--max-points-per-frame', type=int, default=12000)
    ap.add_argument('--max-accumulated-points', type=int, default=1500000)
    ap.add_argument('--min-speed-for-alignment', type=float, default=0.3)
    ap.add_argument('--alignment-mode', type=str, default='se2', choices=['se2'])
    ap.add_argument('--max-time-gap-s', type=float, default=1.5,
                    help='Maximum allowed GPS/Fast-LIO timestamp mismatch for alignment pairs.')
    ap.add_argument('--zoom', type=int, default=18)
    ap.add_argument('--fps', type=int, default=12)
    ap.add_argument('--start-frame-idx', type=int, default=0,
                    help='First trajectory/frame row index to process (0-based, inclusive).')
    ap.add_argument('--end-frame-idx', type=int, default=None,
                    help='Last trajectory/frame row index to process (0-based, inclusive). Default: last row.')

    # Raw LiDAR .bin interpretation. Use these when the exported raw scans are
    # not in the exact same frame/layout expected by the Fast-LIO pose.
    ap.add_argument('--point-layout', type=str, default='xyzi',
                    help='Column layout for raw .bin points. Examples: xyzi, xzyi, yxzi. Extra binary columns are ignored.')
    ap.add_argument('--point-x-sign', type=float, default=1.0,
                    help='Sign multiplier applied to extracted x before filtering/accumulation.')
    ap.add_argument('--point-y-sign', type=float, default=1.0,
                    help='Sign multiplier applied to extracted y before filtering/accumulation.')
    ap.add_argument('--point-z-sign', type=float, default=1.0,
                    help='Sign multiplier applied to extracted z before z filtering.')

    # Rigid correction from raw LiDAR scan coordinates to the body/frame used by
    # the Fast-LIO trajectory. Applied before T_fastlio_pose.
    ap.add_argument('--lidar-to-body-yaw-deg', type=float, default=0.0,
                    help='Planar yaw correction applied to raw LiDAR points before Fast-LIO pose accumulation.')
    ap.add_argument('--lidar-to-body-tx-m', type=float, default=0.0,
                    help='Planar x translation from raw LiDAR frame to Fast-LIO body frame.')
    ap.add_argument('--lidar-to-body-ty-m', type=float, default=0.0,
                    help='Planar y translation from raw LiDAR frame to Fast-LIO body frame.')

    # Manual final correction in OSM/EPSG:3857 coordinates. Yaw is applied around
    # the GPS-match centroid, then tx/ty in meters.
    ap.add_argument('--manual-global-yaw-deg', type=float, default=0.0,
                    help='Manual final yaw correction in map coordinates, around scene center.')
    ap.add_argument('--manual-global-tx-m', type=float, default=0.0,
                    help='Manual final x translation in map meters after global yaw correction.')
    ap.add_argument('--manual-global-ty-m', type=float, default=0.0,
                    help='Manual final y translation in map meters after global yaw correction.')

    # Accumulation/debug controls. If raw scans do not accumulate like /cloud_registered,
    # testing body_from_map is a fast way to check whether the pose convention is inverted.
    ap.add_argument('--trajectory-pose-convention', type=str, default='map_from_body',
                    choices=['map_from_body', 'body_from_map'],
                    help='Interpret trajectory_sensor_pose.csv as T_map_body or T_body_map. Default matches export_fastlio_path_to_csv.py.')
    ap.add_argument('--view-mode', type=str, default='full', choices=['full', 'follow'],
                    help='full shows the complete selected map from start to end; follow follows the current pose.')
    ap.add_argument('--view-padding-m', type=float, default=40.0,
                    help='Padding around GPS/Fast-LIO bounds when --view-mode full.')
    ap.add_argument('--follow-radius-m', type=float, default=80.0,
                    help='Half-width/half-height in meters for --view-mode follow.')

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print('[INFO] Loading Fast-LIO trajectory...')
    traj_df = load_traj_df(args.fastlio_dir, args.fastlio_time_shift_s)
    print(f'[INFO] Fast-LIO range: {traj_df["t_s"].iloc[0]:.3f} -> {traj_df["t_s"].iloc[-1]:.3f}')

    traj_df = slice_traj_df(traj_df, args.start_frame_idx, args.end_frame_idx)
    first_row_idx = int(traj_df["original_row_idx"].iloc[0])
    last_row_idx = int(traj_df["original_row_idx"].iloc[-1])
    print(f"[INFO] Using trajectory rows: {first_row_idx} -> {last_row_idx} ({len(traj_df)} poses/frames)")

    print(f'[INFO] Point layout: {args.point_layout} | signs: x={args.point_x_sign}, y={args.point_y_sign}, z={args.point_z_sign}')
    print(f'[INFO] LiDAR->body correction: yaw={args.lidar_to_body_yaw_deg:.3f} deg, tx={args.lidar_to_body_tx_m:.3f} m, ty={args.lidar_to_body_ty_m:.3f} m')
    print(f'[INFO] Manual global correction: yaw={args.manual_global_yaw_deg:.3f} deg, tx={args.manual_global_tx_m:.3f} m, ty={args.manual_global_ty_m:.3f} m')
    print(f'[INFO] Trajectory pose convention: {args.trajectory_pose_convention}')
    print(f'[INFO] View mode: {args.view_mode} | padding={args.view_padding_m:.1f} m | follow_radius={args.follow_radius_m:.1f} m')

    print('[INFO] Loading effective config...')
    cfg = load_effective_config(args.fastlio_dir)

    print('[INFO] Loading GPS and converting to EPSG:3857...')
    gps_df = load_gps_csv(args.gps_csv, sep=args.gps_sep)
    print(f'[INFO] GPS range: {gps_df["t_s"].iloc[0]:.3f} -> {gps_df["t_s"].iloc[-1]:.3f}')

    print('[INFO] Building Fast-LIO/GPS alignment matches...')
    src_xy, dst_xy, match_df = build_alignment_matches(
        traj_df=traj_df,
        gps_df=gps_df,
        min_speed_for_alignment=args.min_speed_for_alignment,
        max_time_gap_s=args.max_time_gap_s,
    )
    match_csv = args.output_dir / 'fastlio_gps_matches.csv'
    match_df.to_csv(match_csv, index=False)
    print(f'[INFO] Accepted matches: {len(match_df)}')

    print('[INFO] Estimating SE(2) alignment Fast-LIO -> GPS/OSM...')
    T_align_auto, align_info = estimate_se2(src_xy, dst_xy)

    manual_center_xy = dst_xy.mean(axis=0)
    T_manual_global = centered_yaw_T(
        center_xy=manual_center_xy,
        yaw_deg=args.manual_global_yaw_deg,
        tx_m=args.manual_global_tx_m,
        ty_m=args.manual_global_ty_m,
    )
    T_align = T_manual_global @ T_align_auto

    (args.output_dir / 'T_fastlio_to_osm.json').write_text(
        json.dumps({
            'T_3x3_final': T_align.tolist(),
            'T_3x3_auto_se2_fastlio_to_osm': T_align_auto.tolist(),
            'T_3x3_manual_global': T_manual_global.tolist(),
            'manual_global_center_xy_epsg3857': manual_center_xy.tolist(),
            'summary_auto_alignment': align_info,
        }, indent=2),
        encoding='utf-8',
    )

    traj_aligned = apply_T_xy(T_align, traj_df[['x_m', 'y_m']].to_numpy(dtype=np.float64))
    match_src_aligned = apply_T_xy(T_align, src_xy)
    dbg_png = args.output_dir / 'fastlio_gps_alignment_debug.png'
    plot_alignment_debug(dbg_png, gps_df, traj_aligned, match_src_aligned, dst_xy,
                         zoom=args.zoom,
                         title_extra=f"| RMSE={align_info['rmse_m']:.2f} m")

    alignment_summary = {
        'selected_frame_row_range': [int(traj_df['original_row_idx'].iloc[0]), int(traj_df['original_row_idx'].iloc[-1])],
        'fastlio_time_range_after_shift_s': [float(traj_df['t_s'].iloc[0]), float(traj_df['t_s'].iloc[-1])],
        'gps_time_range_s': [float(gps_df['t_s'].iloc[0]), float(gps_df['t_s'].iloc[-1])],
        'fastlio_time_shift_s': float(args.fastlio_time_shift_s),
        'point_layout': str(args.point_layout),
        'point_signs': {
            'x': float(args.point_x_sign),
            'y': float(args.point_y_sign),
            'z': float(args.point_z_sign),
        },
        'lidar_to_body': {
            'yaw_deg': float(args.lidar_to_body_yaw_deg),
            'tx_m': float(args.lidar_to_body_tx_m),
            'ty_m': float(args.lidar_to_body_ty_m),
        },
        'manual_global': {
            'yaw_deg': float(args.manual_global_yaw_deg),
            'tx_m': float(args.manual_global_tx_m),
            'ty_m': float(args.manual_global_ty_m),
            'center_xy_epsg3857': manual_center_xy.tolist(),
        },
        'trajectory_pose_convention': str(args.trajectory_pose_convention),
        'view': {
            'mode': str(args.view_mode),
            'padding_m': float(args.view_padding_m),
            'follow_radius_m': float(args.follow_radius_m),
        },
        'alignment': align_info,
        'match_csv': str(match_csv),
        'debug_plot': str(dbg_png),
    }
    (args.output_dir / 'alignment_summary.json').write_text(json.dumps(alignment_summary, indent=2), encoding='utf-8')

    print('[INFO] Rendering BEV frames...')
    frame_paths = render_video_frames(
        traj_df=traj_df,
        gps_df=gps_df,
        T_align=T_align,
        cfg=cfg,
        out_dir=args.output_dir,
        video_every=args.video_every,
        max_points_per_frame=args.max_points_per_frame,
        max_accumulated_points=args.max_accumulated_points,
        zoom=args.zoom,
        point_layout=args.point_layout,
        point_x_sign=args.point_x_sign,
        point_y_sign=args.point_y_sign,
        point_z_sign=args.point_z_sign,
        lidar_to_body_yaw_deg=args.lidar_to_body_yaw_deg,
        lidar_to_body_tx_m=args.lidar_to_body_tx_m,
        lidar_to_body_ty_m=args.lidar_to_body_ty_m,
        trajectory_pose_convention=args.trajectory_pose_convention,
        view_mode=args.view_mode,
        view_padding_m=args.view_padding_m,
        follow_radius_m=args.follow_radius_m,
    )

    out_mp4 = args.output_dir / 'fastlio_lidar_bev_osm.mp4'
    print('[INFO] Encoding video...')
    write_video(frame_paths, out_mp4, fps=args.fps)

    print(f'[OK] Wrote debug plot: {dbg_png}')
    print(f'[OK] Wrote video:      {out_mp4}')
    print(f'[OK] Wrote summary:    {args.output_dir / "alignment_summary.json"}')


if __name__ == '__main__':
    main()
