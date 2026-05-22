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


def make_T_from_R_t(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(3, dtype=np.float64)
    T[:2, :2] = R
    T[:2, 2] = t
    return T


def apply_T_xy(T: np.ndarray, xy: np.ndarray) -> np.ndarray:
    if xy.size == 0:
        return xy.reshape(-1, 2)
    homo = np.hstack([xy.astype(np.float64, copy=False), np.ones((len(xy), 1), dtype=np.float64)])
    return (T @ homo.T).T[:, :2]


def rotate_about_center_then_translate(xy: np.ndarray, center_xy: np.ndarray, yaw_deg: float, tx_m: float, ty_m: float) -> np.ndarray:
    if xy.size == 0:
        return xy.reshape(-1, 2)
    yaw = math.radians(float(yaw_deg))
    c = math.cos(yaw)
    s = math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return ((R @ (xy - center_xy).T).T + center_xy + np.array([tx_m, ty_m], dtype=np.float64))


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
    T = make_T_from_R_t(R, t)
    aligned = (R @ src_xy.T).T + t
    err = np.linalg.norm(aligned - dst_xy, axis=1)
    yaw = math.atan2(R[1, 0], R[0, 0])
    return T, {
        'mode': 'gps_auto',
        'n_matches': int(len(src_xy)),
        'yaw_deg': float(math.degrees(yaw)),
        'tx_m': float(t[0]),
        'ty_m': float(t[1]),
        'scale': 1.0,
        'rmse_m': float(np.sqrt(np.mean(err ** 2))),
        'mean_err_m': float(np.mean(err)),
        'median_err_m': float(np.median(err)),
        'max_err_m': float(np.max(err)),
    }


def latlon_to_epsg3857(lat: float, lon: float) -> np.ndarray:
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    x, y = transformer.transform(float(lon), float(lat))
    return np.array([x, y], dtype=np.float64)


def build_refline_alignment(
    src_start: np.ndarray,
    src_end: np.ndarray,
    dst_start: np.ndarray,
    dst_end: np.ndarray,
    scale_mode: str,
    fixed_scale: float,
) -> Tuple[np.ndarray, dict]:
    v_src = src_end - src_start
    v_dst = dst_end - dst_start
    n_src = float(np.linalg.norm(v_src))
    n_dst = float(np.linalg.norm(v_dst))
    if n_src <= 1e-6:
        raise RuntimeError('Local reference line has near-zero length. Pick a different --manual-local-end-idx.')
    if n_dst <= 1e-6:
        raise RuntimeError('Geographic reference line has near-zero length. Check start/end lat/lon.')
    yaw_src = math.atan2(v_src[1], v_src[0])
    yaw_dst = math.atan2(v_dst[1], v_dst[0])
    yaw = yaw_dst - yaw_src
    c = math.cos(yaw)
    s = math.sin(yaw)
    if scale_mode == 'match_length':
        scale = n_dst / n_src
    elif scale_mode == 'fixed':
        scale = float(fixed_scale)
    else:
        scale = 1.0
    R = scale * np.array([[c, -s], [s, c]], dtype=np.float64)
    t = dst_start - R @ src_start
    T = make_T_from_R_t(R, t)
    pred_end = R @ src_end + t
    end_err = float(np.linalg.norm(pred_end - dst_end))
    info = {
        'mode': 'manual_start_end',
        'yaw_deg': float(math.degrees(yaw)),
        'tx_m': float(t[0]),
        'ty_m': float(t[1]),
        'scale': float(scale),
        'src_start_xy': src_start.tolist(),
        'src_end_xy': src_end.tolist(),
        'dst_start_epsg3857': dst_start.tolist(),
        'dst_end_epsg3857': dst_end.tolist(),
        'src_length_m': n_src,
        'dst_length_m_epsg3857': n_dst,
        'end_error_m_after_alignment': end_err,
    }
    return T, info


def load_traj_df(fastlio_dir: Path, fastlio_time_shift_s: float) -> pd.DataFrame:
    path = fastlio_dir / 'trajectory_sensor_pose.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing Fast-LIO trajectory: {path}')
    df = pd.read_csv(path)
    required = {'t_s', 'x_m', 'y_m', 'yaw_deg'}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f'{path} missing columns: {sorted(missing)}')
    df = df.copy()
    df['t_s_raw'] = df['t_s'].astype(float)
    df['t_s'] = df['t_s'].astype(float) - float(fastlio_time_shift_s)
    return df.sort_values('t_s').reset_index(drop=True)


def load_gps_csv(gps_csv: Path, sep: str) -> pd.DataFrame:
    df = pd.read_csv(gps_csv, sep=sep)
    lower = {c.lower(): c for c in df.columns}
    for name in ['time', 'latitude', 'longitude']:
        if name not in lower:
            raise RuntimeError(f'GPS CSV missing {name!r}. Found columns: {list(df.columns)}')
    speed_col = lower.get('speed')
    g = pd.DataFrame({
        't_s': pd.to_numeric(df[lower['time']], errors='coerce'),
        'latitude': pd.to_numeric(df[lower['latitude']], errors='coerce'),
        'longitude': pd.to_numeric(df[lower['longitude']], errors='coerce'),
    })
    if speed_col:
        g['speed_mps'] = pd.to_numeric(df[speed_col], errors='coerce').fillna(0.0)
    else:
        g['speed_mps'] = 0.0
    g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=['t_s', 'latitude', 'longitude']).copy()
    g = g.sort_values('t_s').drop_duplicates('t_s', keep='last').reset_index(drop=True)
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    x, y = transformer.transform(g['longitude'].to_numpy(), g['latitude'].to_numpy())
    g['x_map'] = x
    g['y_map'] = y
    return g


def build_alignment_matches(traj_df: pd.DataFrame, gps_df: pd.DataFrame, min_speed: float, max_gap: float) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    gps_use = gps_df[gps_df['speed_mps'] >= float(min_speed)].copy()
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
    q = t_traj[mask]
    left = np.searchsorted(t_gps, q, side='left') - 1
    left = np.clip(left, 0, len(t_gps) - 1)
    right = np.clip(left + 1, 0, len(t_gps) - 1)
    nearest = np.where(np.abs(q - t_gps[left]) <= np.abs(q - t_gps[right]), left, right)
    keep = np.abs(q - t_gps[nearest]) <= float(max_gap)
    if int(keep.sum()) < 2:
        raise RuntimeError(f'Too few Fast-LIO/GPS matches. Accepted {int(keep.sum())}. Try larger --max-time-gap-s.')
    traj_use = traj_df.loc[mask].reset_index(drop=True).loc[keep].reset_index(drop=True)
    gps_match = gps_use.iloc[nearest[keep]].reset_index(drop=True)
    src = traj_use[['x_m', 'y_m']].to_numpy(dtype=np.float64)
    dst = gps_match[['x_map', 'y_map']].to_numpy(dtype=np.float64)
    match = pd.DataFrame({
        'fastlio_t_s': traj_use['t_s'],
        'gps_t_s': gps_match['t_s'],
        'gps_dt_s': np.abs(traj_use['t_s'].to_numpy() - gps_match['t_s'].to_numpy()),
        'fastlio_x_m': traj_use['x_m'],
        'fastlio_y_m': traj_use['y_m'],
        'gps_x_map': gps_match['x_map'],
        'gps_y_map': gps_match['y_map'],
        'gps_speed_mps': gps_match['speed_mps'],
    })
    return src, dst, match


def load_cloud_manifest(cloud_export_dir: Path, fastlio_time_shift_s: float) -> pd.DataFrame:
    path = cloud_export_dir / 'cloud_registered_manifest.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing cloud manifest: {path}')
    df = pd.read_csv(path)
    if 'cloud_idx' not in df.columns:
        if 'export_idx' in df.columns:
            df['cloud_idx'] = df['export_idx'].astype(int)
        else:
            df['cloud_idx'] = np.arange(len(df), dtype=int)
    required = {'cloud_idx', 't_s', 'npz_path'}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f'{path} missing columns: {sorted(missing)}')
    df = df.copy()
    df['t_s_raw'] = df['t_s'].astype(float)
    df['t_s'] = df['t_s'].astype(float) - float(fastlio_time_shift_s)
    df['npz_path'] = df['npz_path'].astype(str)
    return df.sort_values('cloud_idx').reset_index(drop=True)


def slice_df_by_idx(df: pd.DataFrame, start_idx: int, end_idx: Optional[int]) -> pd.DataFrame:
    n = len(df)
    if n == 0:
        raise RuntimeError('Empty dataframe.')
    sidx = int(start_idx)
    eidx = n - 1 if end_idx is None else int(end_idx)
    if sidx < 0 or sidx >= n:
        raise ValueError(f'start index out of range: {sidx}. Valid 0..{n-1}')
    if eidx < 0 or eidx >= n:
        raise ValueError(f'end index out of range: {eidx}. Valid 0..{n-1}')
    if eidx < sidx:
        raise ValueError(f'end index {eidx} must be >= start index {sidx}')
    out = df.iloc[sidx:eidx+1].copy().reset_index(drop=True)
    out['selected_row_idx'] = np.arange(sidx, eidx + 1)
    return out


def nearest_traj_index_for_time(traj_df: pd.DataFrame, t_s: float) -> int:
    return int(np.argmin(np.abs(traj_df['t_s'].to_numpy(dtype=np.float64) - float(t_s))))


def resolve_local_ref_indices(args: argparse.Namespace, traj_df: pd.DataFrame, cloud_df: Optional[pd.DataFrame]) -> Tuple[int, int]:
    n = len(traj_df)
    if args.manual_local_start_idx is not None:
        i0 = int(args.manual_local_start_idx)
    elif args.refline_use_cloud_time and cloud_df is not None and len(cloud_df) > 0:
        i0 = nearest_traj_index_for_time(traj_df, float(cloud_df.iloc[0]['t_s']))
    else:
        i0 = 0

    if args.manual_local_end_idx is not None:
        i1 = int(args.manual_local_end_idx)
        if i1 < 0:
            i1 = n + i1
    elif args.refline_use_cloud_time and cloud_df is not None and len(cloud_df) > 0:
        i1 = nearest_traj_index_for_time(traj_df, float(cloud_df.iloc[-1]['t_s']))
    else:
        i1 = n - 1

    if not (0 <= i0 < n):
        raise ValueError(f'Invalid local start index {i0}. Valid 0..{n-1}')
    if not (0 <= i1 < n):
        raise ValueError(f'Invalid local end index {i1}. Valid 0..{n-1}')
    if i0 == i1:
        raise ValueError('Local start/end indices are equal; cannot determine yaw.')
    return i0, i1


def compute_bounds(gps_xy: np.ndarray, traj_xy: np.ndarray, pad: float) -> Tuple[float, float, float, float]:
    xy = np.vstack([gps_xy, traj_xy])
    return float(xy[:, 0].min() - pad), float(xy[:, 0].max() + pad), float(xy[:, 1].min() - pad), float(xy[:, 1].max() + pad)


def plot_alignment_debug(path: Path, gps_df: pd.DataFrame, traj_aligned: np.ndarray, zoom: int, title: str,
                         ref_start: Optional[np.ndarray] = None, ref_end: Optional[np.ndarray] = None) -> None:
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.plot(gps_df['x_map'], gps_df['y_map'], label='GPS CSV', linewidth=2)
    ax.plot(traj_aligned[:, 0], traj_aligned[:, 1], label='Fast-LIO trajectory aligned', linewidth=2)
    if ref_start is not None:
        ax.scatter([ref_start[0]], [ref_start[1]], s=80, marker='x', label='manual start')
    if ref_end is not None:
        ax.scatter([ref_end[0]], [ref_end[1]], s=80, marker='x', label='manual end')
    ax.set_aspect('equal', adjustable='box')
    ax.legend()
    ax.set_title(title)
    try:
        if ctx is not None:
            ctx.add_basemap(ax, crs='EPSG:3857', source=ctx.providers.OpenStreetMap.Mapnik, zoom=zoom)
    except Exception as e:
        print(f'[WARN] Could not add OSM basemap to debug plot: {e}')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def encode_video(frame_paths: list[Path], out_mp4: Path, fps: int) -> None:
    with imageio.get_writer(str(out_mp4), fps=int(fps), codec='libx264') as writer:
        for p in frame_paths:
            writer.append_data(imageio.imread(p))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='Render FAST-LIO /cloud_registered BEV over OSM/GPS, with ref-line alignment.')
    ap.add_argument('--cloud-export-dir', type=Path, required=True)
    ap.add_argument('--fastlio-dir', type=Path, required=True)
    ap.add_argument('--gps-csv', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--gps-sep', type=str, default=';')
    ap.add_argument('--fastlio-time-shift-s', type=float, default=0.0)
    ap.add_argument('--start-cloud-idx', type=int, default=0)
    ap.add_argument('--end-cloud-idx', type=int, default=None)
    ap.add_argument('--video-every', type=int, default=1)
    ap.add_argument('--max-accumulated-points', type=int, default=2000000)

    ap.add_argument('--alignment-mode', type=str, default='manual_start_end', choices=['manual_start_end', 'gps_auto'])
    ap.add_argument('--start-lat', type=float, default=None)
    ap.add_argument('--start-lon', type=float, default=None)
    ap.add_argument('--end-lat', type=float, default=None)
    ap.add_argument('--end-lon', type=float, default=None)
    ap.add_argument('--refline-scale-mode', type=str, default='none', choices=['none', 'match_length', 'fixed'])
    ap.add_argument('--refline-fixed-scale', type=float, default=1.77,
                    help='Fixed scale used when --refline-scale-mode fixed. For EPSG:3857 near Copenhagen, 1.77 is a reasonable value.')
    ap.add_argument('--manual-local-start-idx', type=int, default=None)
    ap.add_argument('--manual-local-end-idx', type=int, default=None,
                    help='Use -1 for the final trajectory row. Default: final row, or cloud-time row if --refline-use-cloud-time.')
    ap.add_argument('--refline-use-cloud-time', action='store_true',
                    help='Use trajectory poses nearest selected first/last cloud times as local reference line.')
    ap.add_argument('--min-speed-for-alignment', type=float, default=0.3)
    ap.add_argument('--max-time-gap-s', type=float, default=1.5)

    ap.add_argument('--manual-global-yaw-deg', type=float, default=0.0)
    ap.add_argument('--manual-global-tx-m', type=float, default=0.0)
    ap.add_argument('--manual-global-ty-m', type=float, default=0.0)
    ap.add_argument('--manual-center-mode', type=str, default='start', choices=['start', 'mean'])

    ap.add_argument('--view-mode', type=str, default='full', choices=['full', 'follow'])
    ap.add_argument('--view-padding-m', type=float, default=80.0)
    ap.add_argument('--follow-radius-m', type=float, default=100.0)
    ap.add_argument('--zoom', type=int, default=18)
    ap.add_argument('--fps', type=int, default=12)
    ap.add_argument('--hide-osm', action='store_true')
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = args.output_dir / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)

    print('[INFO] Loading Fast-LIO trajectory...')
    traj_df = load_traj_df(args.fastlio_dir, args.fastlio_time_shift_s)
    print(f'[INFO] Fast-LIO trajectory range after shift: {traj_df["t_s"].iloc[0]:.3f} -> {traj_df["t_s"].iloc[-1]:.3f}')

    print('[INFO] Loading cloud_registered manifest...')
    cloud_df_full = load_cloud_manifest(args.cloud_export_dir, args.fastlio_time_shift_s)
    cloud_df = slice_df_by_idx(cloud_df_full, args.start_cloud_idx, args.end_cloud_idx)
    print(f'[INFO] Using exported cloud rows: {int(cloud_df["selected_row_idx"].iloc[0])} -> {int(cloud_df["selected_row_idx"].iloc[-1])} ({len(cloud_df)} clouds)')

    print('[INFO] Loading GPS...')
    gps_df = load_gps_csv(args.gps_csv, args.gps_sep)
    print(f'[INFO] GPS range: {gps_df["t_s"].iloc[0]:.3f} -> {gps_df["t_s"].iloc[-1]:.3f}')

    ref_start = None
    ref_end = None
    if args.alignment_mode == 'manual_start_end':
        missing = [name for name in ['start_lat', 'start_lon', 'end_lat', 'end_lon'] if getattr(args, name) is None]
        if missing:
            raise RuntimeError(f'--alignment-mode manual_start_end requires: --start-lat --start-lon --end-lat --end-lon. Missing: {missing}')
        i0, i1 = resolve_local_ref_indices(args, traj_df, cloud_df)
        src_start = traj_df.loc[i0, ['x_m', 'y_m']].to_numpy(dtype=np.float64)
        src_end = traj_df.loc[i1, ['x_m', 'y_m']].to_numpy(dtype=np.float64)
        ref_start = latlon_to_epsg3857(args.start_lat, args.start_lon)
        ref_end = latlon_to_epsg3857(args.end_lat, args.end_lon)
        T_align, align_info = build_refline_alignment(src_start, src_end, ref_start, ref_end, args.refline_scale_mode, args.refline_fixed_scale)
        align_info['local_start_idx'] = int(i0)
        align_info['local_end_idx'] = int(i1)
        print(f'[INFO] Manual start/end alignment: yaw={align_info["yaw_deg"]:.3f} deg | scale={align_info["scale"]:.6f} | end_error={align_info["end_error_m_after_alignment"]:.3f} m')
        pd.DataFrame([align_info]).to_json(args.output_dir / 'manual_start_end_alignment.json', orient='records', indent=2)
    else:
        print('[INFO] Estimating Fast-LIO local map -> OSM/GPS SE(2) from GPS timestamps...')
        src, dst, match_df = build_alignment_matches(traj_df, gps_df, args.min_speed_for_alignment, args.max_time_gap_s)
        T_align, align_info = estimate_se2(src, dst)
        match_df.to_csv(args.output_dir / 'fastlio_gps_matches.csv', index=False)
        print(f'[INFO] Auto alignment RMSE: {align_info["rmse_m"]:.2f} m | yaw: {align_info["yaw_deg"]:.2f} deg')

    traj_local = traj_df[['x_m', 'y_m']].to_numpy(dtype=np.float64)
    traj_aligned_nominal = apply_T_xy(T_align, traj_local)
    manual_center = traj_aligned_nominal[0].copy() if args.manual_center_mode == 'start' else traj_aligned_nominal.mean(axis=0)
    print(f'[INFO] Manual correction center mode: {args.manual_center_mode} | center=({manual_center[0]:.3f}, {manual_center[1]:.3f})')
    traj_aligned = rotate_about_center_then_translate(
        traj_aligned_nominal,
        manual_center,
        args.manual_global_yaw_deg,
        args.manual_global_tx_m,
        args.manual_global_ty_m,
    )

    debug_png = args.output_dir / 'fastlio_gps_alignment_debug.png'
    plot_alignment_debug(
        debug_png,
        gps_df,
        traj_aligned,
        args.zoom,
        title=f'/cloud_registered alignment | mode={align_info.get("mode", args.alignment_mode)}',
        ref_start=ref_start,
        ref_end=ref_end,
    )

    gps_xy = gps_df[['x_map', 'y_map']].to_numpy(dtype=np.float64)
    full_bounds = compute_bounds(gps_xy, traj_aligned, args.view_padding_m)

    accum_xy = np.zeros((0, 2), dtype=np.float64)
    frame_paths: list[Path] = []
    render_indices = list(range(0, len(cloud_df), max(1, int(args.video_every))))
    if len(cloud_df) - 1 not in render_indices:
        render_indices.append(len(cloud_df) - 1)

    print('[INFO] Rendering frames from /cloud_registered...')
    for out_k, end_idx in enumerate(tqdm(render_indices, desc='Rendering')):
        start_idx = 0 if out_k == 0 else render_indices[out_k - 1] + 1
        for j in range(start_idx, end_idx + 1):
            row = cloud_df.iloc[j]
            data = np.load(row['npz_path'])
            xy_local_map = data['xy'].astype(np.float64, copy=False)
            xy_osm_nominal = apply_T_xy(T_align, xy_local_map)
            xy_osm = rotate_about_center_then_translate(
                xy_osm_nominal,
                manual_center,
                args.manual_global_yaw_deg,
                args.manual_global_tx_m,
                args.manual_global_ty_m,
            )
            if len(xy_osm) > 0:
                accum_xy = np.vstack([accum_xy, xy_osm])
                if args.max_accumulated_points > 0 and len(accum_xy) > args.max_accumulated_points:
                    keep = np.linspace(0, len(accum_xy) - 1, int(args.max_accumulated_points)).astype(np.int64)
                    accum_xy = accum_xy[keep]

        curr_t = float(cloud_df.iloc[end_idx]['t_s'])
        traj_mask = traj_df['t_s'].to_numpy() <= curr_t
        gps_mask = gps_df['t_s'].to_numpy() <= curr_t
        curr_traj = traj_aligned[traj_mask]
        curr_gps = gps_xy[gps_mask]

        fig, ax = plt.subplots(figsize=(10, 10))
        if len(accum_xy) > 0:
            ax.scatter(accum_xy[:, 0], accum_xy[:, 1], s=0.2, alpha=0.65, label='/cloud_registered accumulated')
        if len(curr_gps) > 1:
            ax.plot(curr_gps[:, 0], curr_gps[:, 1], linewidth=2, label='GPS CSV')
        if len(curr_traj) > 1:
            ax.plot(curr_traj[:, 0], curr_traj[:, 1], linewidth=2, label='Fast-LIO trajectory')
        if ref_start is not None:
            ax.scatter([ref_start[0]], [ref_start[1]], s=70, marker='x', label='manual start')
        if ref_end is not None:
            ax.scatter([ref_end[0]], [ref_end[1]], s=70, marker='x', label='manual end')
        if len(curr_traj) > 0:
            ax.scatter(curr_traj[-1, 0], curr_traj[-1, 1], s=30, label='Current pose')

        if args.view_mode == 'full':
            xmin, xmax, ymin, ymax = full_bounds
        else:
            if len(curr_traj) > 0:
                cx, cy = curr_traj[-1]
            elif len(accum_xy) > 0:
                cx, cy = accum_xy[-1]
            else:
                cx, cy = traj_aligned[0]
            r = float(args.follow_radius_m)
            xmin, xmax, ymin, ymax = cx - r, cx + r, cy - r, cy + r

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(f'FAST-LIO /cloud_registered BEV over OSM | cloud {end_idx + 1}/{len(cloud_df)}')
        ax.legend(loc='best')
        try:
            if (not args.hide_osm) and ctx is not None:
                ctx.add_basemap(ax, crs='EPSG:3857', source=ctx.providers.OpenStreetMap.Mapnik, zoom=args.zoom)
        except Exception as e:
            if out_k == 0:
                print(f'[WARN] Could not add OSM basemap: {e}')
        fig.tight_layout()
        out_png = frames_dir / f'frame_{out_k:05d}.png'
        fig.savefig(out_png, dpi=140)
        plt.close(fig)
        frame_paths.append(out_png)

    out_mp4 = args.output_dir / 'fastlio_cloud_registered_bev_osm.mp4'
    print('[INFO] Encoding video...')
    encode_video(frame_paths, out_mp4, args.fps)

    summary = {
        'cloud_export_dir': str(args.cloud_export_dir),
        'fastlio_dir': str(args.fastlio_dir),
        'gps_csv': str(args.gps_csv),
        'fastlio_time_shift_s': float(args.fastlio_time_shift_s),
        'alignment': align_info,
        'manual_global': {
            'yaw_deg': float(args.manual_global_yaw_deg),
            'tx_m': float(args.manual_global_tx_m),
            'ty_m': float(args.manual_global_ty_m),
            'center_mode': str(args.manual_center_mode),
            'center_xy_epsg3857': manual_center.tolist(),
        },
        'video': str(out_mp4),
        'debug_plot': str(debug_png),
    }
    (args.output_dir / 'render_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'[OK] Wrote debug plot: {debug_png}')
    print(f'[OK] Wrote video:      {out_mp4}')
    print(f'[OK] Wrote summary:    {args.output_dir / "render_summary.json"}')


if __name__ == '__main__':
    main()
