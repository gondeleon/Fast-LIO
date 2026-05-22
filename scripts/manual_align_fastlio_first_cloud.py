#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
import numpy as np
import pandas as pd
from pyproj import Transformer

try:
    import contextily as ctx
except Exception:
    ctx = None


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


def latlon_to_epsg3857(lat: float, lon: float) -> np.ndarray:
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    x, y = transformer.transform(float(lon), float(lat))
    return np.array([x, y], dtype=np.float64)


def build_refline_alignment(src_start: np.ndarray, src_end: np.ndarray, dst_start: np.ndarray, dst_end: np.ndarray, scale_mode: str, fixed_scale: float) -> Tuple[np.ndarray, dict]:
    v_src = src_end - src_start
    v_dst = dst_end - dst_start
    n_src = float(np.linalg.norm(v_src))
    n_dst = float(np.linalg.norm(v_dst))
    if n_src <= 1e-6:
        raise RuntimeError('Local reference line has near-zero length.')
    if n_dst <= 1e-6:
        raise RuntimeError('Geographic reference line has near-zero length.')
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
    T = np.eye(3, dtype=np.float64)
    T[:2, :2] = R
    T[:2, 2] = t
    pred_end = R @ src_end + t
    end_err = float(np.linalg.norm(pred_end - dst_end))
    info = {
        'mode': 'manual_start_end',
        'yaw_deg': float(math.degrees(yaw)),
        'tx_m': float(t[0]),
        'ty_m': float(t[1]),
        'scale': float(scale),
        'src_length_m': n_src,
        'dst_length_m_epsg3857': n_dst,
        'end_error_m_after_alignment': end_err,
    }
    return T, info


def load_gps_csv(gps_csv: Path, sep: str) -> pd.DataFrame:
    df = pd.read_csv(gps_csv, sep=sep)
    lower = {c.lower(): c for c in df.columns}
    for name in ['time', 'latitude', 'longitude']:
        if name not in lower:
            raise RuntimeError(f'GPS CSV missing column {name!r}. Found: {list(df.columns)}')
    g = pd.DataFrame({
        't_s': pd.to_numeric(df[lower['time']], errors='coerce'),
        'latitude': pd.to_numeric(df[lower['latitude']], errors='coerce'),
        'longitude': pd.to_numeric(df[lower['longitude']], errors='coerce'),
    })
    if 'speed' in lower:
        g['speed_mps'] = pd.to_numeric(df[lower['speed']], errors='coerce').fillna(0.0)
    else:
        g['speed_mps'] = 0.0
    g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=['t_s', 'latitude', 'longitude']).copy()
    g = g.sort_values('t_s').drop_duplicates('t_s', keep='last').reset_index(drop=True)
    transformer = Transformer.from_crs('EPSG:4326', 'EPSG:3857', always_xy=True)
    x, y = transformer.transform(g['longitude'].to_numpy(), g['latitude'].to_numpy())
    g['x_map'] = x
    g['y_map'] = y
    return g


def load_traj_df(fastlio_dir: Path, shift_s: float) -> pd.DataFrame:
    path = fastlio_dir / 'trajectory_sensor_pose.csv'
    df = pd.read_csv(path)
    df = df.copy()
    df['t_s_raw'] = df['t_s'].astype(float)
    df['t_s'] = df['t_s'].astype(float) - float(shift_s)
    return df.sort_values('t_s').reset_index(drop=True)


def load_manifest(cloud_export_dir: Path, shift_s: float) -> pd.DataFrame:
    manifest = cloud_export_dir / 'cloud_registered_manifest.csv'
    if not manifest.exists():
        raise FileNotFoundError(f'Missing manifest: {manifest}')
    df = pd.read_csv(manifest)
    if 'cloud_idx' not in df.columns:
        if 'export_idx' in df.columns:
            df['cloud_idx'] = df['export_idx'].astype(int)
        else:
            df['cloud_idx'] = np.arange(len(df), dtype=int)
    if 't_s' not in df.columns or 'npz_path' not in df.columns:
        raise RuntimeError(f'Manifest must contain t_s and npz_path. Found: {list(df.columns)}')
    df = df.copy()
    df['t_s_raw'] = df['t_s'].astype(float)
    df['t_s'] = df['t_s'].astype(float) - float(shift_s)
    df['npz_path'] = df['npz_path'].astype(str)
    return df.sort_values('cloud_idx').reset_index(drop=True)


def load_cloud_xy(npz_path: Path, max_points: int) -> np.ndarray:
    d = np.load(npz_path)
    if 'xy' in d:
        xy = d['xy'].astype(np.float64)
    else:
        x = d['x'].astype(np.float64)
        y = d['y'].astype(np.float64)
        xy = np.stack([x, y], axis=1)
    if max_points > 0 and len(xy) > max_points:
        idx = np.linspace(0, len(xy) - 1, max_points).astype(int)
        xy = xy[idx]
    return xy


def nearest_traj_index_for_time(traj_df: pd.DataFrame, t_s: float) -> int:
    return int(np.argmin(np.abs(traj_df['t_s'].to_numpy(dtype=np.float64) - float(t_s))))


def resolve_local_indices(args: argparse.Namespace, traj_df: pd.DataFrame, manifest: pd.DataFrame) -> Tuple[int, int]:
    n = len(traj_df)
    if args.manual_local_start_idx is not None:
        i0 = int(args.manual_local_start_idx)
    elif args.refline_use_cloud_time:
        sel0 = manifest[manifest['cloud_idx'] == int(args.cloud_idx)]
        if len(sel0) != 1:
            raise RuntimeError(f'Could not find cloud_idx={args.cloud_idx} in manifest.')
        i0 = nearest_traj_index_for_time(traj_df, float(sel0.iloc[0]['t_s']))
    else:
        i0 = 0

    if args.manual_local_end_idx is not None:
        i1 = int(args.manual_local_end_idx)
        if i1 < 0:
            i1 = n + i1
    else:
        i1 = n - 1

    if not (0 <= i0 < n):
        raise ValueError(f'Invalid start index {i0}. Valid 0..{n-1}')
    if not (0 <= i1 < n):
        raise ValueError(f'Invalid end index {i1}. Valid 0..{n-1}')
    if i0 == i1:
        raise ValueError('Start/end local indices are equal.')
    return i0, i1


def main():
    ap = argparse.ArgumentParser(description='Interactive manual fine alignment of /cloud_registered after start/end lat-lon ref-line alignment.')
    ap.add_argument('--cloud-export-dir', type=Path, required=True)
    ap.add_argument('--fastlio-dir', type=Path, required=True)
    ap.add_argument('--gps-csv', type=Path, required=True)
    ap.add_argument('--gps-sep', type=str, default=';')
    ap.add_argument('--fastlio-time-shift-s', type=float, default=0.0)
    ap.add_argument('--cloud-idx', type=int, default=0)
    ap.add_argument('--start-lat', type=float, required=True)
    ap.add_argument('--start-lon', type=float, required=True)
    ap.add_argument('--end-lat', type=float, required=True)
    ap.add_argument('--end-lon', type=float, required=True)
    ap.add_argument('--refline-scale-mode', type=str, default='none', choices=['none', 'match_length', 'fixed'])
    ap.add_argument('--refline-fixed-scale', type=float, default=1.77,
                    help='Fixed scale used when --refline-scale-mode fixed. For EPSG:3857 near Copenhagen, 1.77 is a reasonable value.')
    ap.add_argument('--manual-local-start-idx', type=int, default=None)
    ap.add_argument('--manual-local-end-idx', type=int, default=None)
    ap.add_argument('--refline-use-cloud-time', action='store_true')
    ap.add_argument('--max-cloud-points', type=int, default=80000)
    ap.add_argument('--zoom', type=int, default=18)
    ap.add_argument('--view-padding-m', type=float, default=120.0)
    ap.add_argument('--focus-mode', type=str, default='full', choices=['full', 'start', 'cloud'],
                    help='View bounds for interactive tuning. full=whole trajectory/GPS, start=center around manual start, cloud=center around selected cloud.')
    ap.add_argument('--focus-radius-m', type=float, default=120.0,
                    help='Half-size of the local view when --focus-mode is start or cloud.')
    ap.add_argument('--init-manual-yaw-deg', type=float, default=0.0)
    ap.add_argument('--init-manual-tx-m', type=float, default=0.0)
    ap.add_argument('--init-manual-ty-m', type=float, default=0.0)
    ap.add_argument('--manual-yaw-range-deg', type=float, default=30.0)
    ap.add_argument('--manual-trans-range-m', type=float, default=250.0)
    ap.add_argument('--save-preview', type=Path, default=None)
    args = ap.parse_args()

    print('[INFO] Loading GPS...')
    gps_df = load_gps_csv(args.gps_csv, args.gps_sep)
    print('[INFO] Loading Fast-LIO trajectory...')
    traj_df = load_traj_df(args.fastlio_dir, args.fastlio_time_shift_s)
    print('[INFO] Loading cloud manifest...')
    manifest = load_manifest(args.cloud_export_dir, args.fastlio_time_shift_s)

    ref_start = latlon_to_epsg3857(args.start_lat, args.start_lon)
    ref_end = latlon_to_epsg3857(args.end_lat, args.end_lon)
    i0, i1 = resolve_local_indices(args, traj_df, manifest)
    src_start = traj_df.loc[i0, ['x_m', 'y_m']].to_numpy(dtype=np.float64)
    src_end = traj_df.loc[i1, ['x_m', 'y_m']].to_numpy(dtype=np.float64)
    T_ref, info = build_refline_alignment(src_start, src_end, ref_start, ref_end, args.refline_scale_mode, args.refline_fixed_scale)
    print(f'[INFO] Ref-line alignment: yaw={info["yaw_deg"]:.3f} deg | scale={info["scale"]:.6f} | local idx {i0}->{i1} | end_err={info["end_error_m_after_alignment"]:.3f} m')

    traj_xy = traj_df[['x_m', 'y_m']].to_numpy(dtype=np.float64)
    traj_ref = apply_T_xy(T_ref, traj_xy)
    anchor_xy = traj_ref[i0].copy()

    sel = manifest[manifest['cloud_idx'] == int(args.cloud_idx)]
    if len(sel) != 1:
        raise RuntimeError(f'Could not find cloud_idx={args.cloud_idx} in manifest.')
    cloud_xy_local = load_cloud_xy(Path(sel.iloc[0]['npz_path']), args.max_cloud_points)
    cloud_ref = apply_T_xy(T_ref, cloud_xy_local)

    gps_xy = gps_df[['x_map', 'y_map']].to_numpy(dtype=np.float64)
    if args.focus_mode == 'full':
        all_xy = np.vstack([gps_xy, traj_ref, cloud_ref, ref_start[None, :], ref_end[None, :]])
        xmin = float(np.min(all_xy[:, 0]) - args.view_padding_m)
        xmax = float(np.max(all_xy[:, 0]) + args.view_padding_m)
        ymin = float(np.min(all_xy[:, 1]) - args.view_padding_m)
        ymax = float(np.max(all_xy[:, 1]) + args.view_padding_m)
    else:
        if args.focus_mode == 'start':
            center_xy = ref_start.copy()
        elif args.focus_mode == 'cloud':
            center_xy = np.median(cloud_ref, axis=0)
        else:
            raise RuntimeError(f'Unhandled focus mode: {args.focus_mode}')
        r = float(args.focus_radius_m)
        xmin = float(center_xy[0] - r)
        xmax = float(center_xy[0] + r)
        ymin = float(center_xy[1] - r)
        ymax = float(center_xy[1] + r)

    fig = plt.figure(figsize=(11, 10))
    ax = fig.add_axes([0.08, 0.26, 0.84, 0.68])
    ax.set_title('Fine manual alignment after start/end lat-lon ref-line')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.plot(gps_df['x_map'], gps_df['y_map'], linewidth=2, label='GPS CSV')
    ax.plot(traj_ref[:, 0], traj_ref[:, 1], linewidth=2, label='Fast-LIO ref-line aligned')
    ax.scatter([ref_start[0]], [ref_start[1]], s=90, marker='x', label='manual start lat/lon')
    ax.scatter([ref_end[0]], [ref_end[1]], s=90, marker='x', label='manual end lat/lon')
    ax.scatter([anchor_xy[0]], [anchor_xy[1]], s=70, marker='o', label='manual rotation anchor')
    cloud_scatter = ax.scatter(cloud_ref[:, 0], cloud_ref[:, 1], s=0.35, alpha=0.8, label='cloud adjustable')

    try:
        if ctx is not None:
            ctx.add_basemap(ax, crs='EPSG:3857', source=ctx.providers.OpenStreetMap.Mapnik, zoom=args.zoom)
    except Exception as e:
        print(f'[WARN] Could not add OSM basemap: {e}')
    ax.legend(loc='best')

    ax_yaw = fig.add_axes([0.12, 0.16, 0.72, 0.03])
    ax_tx = fig.add_axes([0.12, 0.11, 0.72, 0.03])
    ax_ty = fig.add_axes([0.12, 0.06, 0.72, 0.03])
    s_yaw = Slider(ax_yaw, 'fine yaw [deg]', -args.manual_yaw_range_deg, args.manual_yaw_range_deg, valinit=args.init_manual_yaw_deg)
    s_tx = Slider(ax_tx, 'fine tx [m]', -args.manual_trans_range_m, args.manual_trans_range_m, valinit=args.init_manual_tx_m)
    s_ty = Slider(ax_ty, 'fine ty [m]', -args.manual_trans_range_m, args.manual_trans_range_m, valinit=args.init_manual_ty_m)

    ax_print = fig.add_axes([0.86, 0.11, 0.10, 0.08])
    ax_save = fig.add_axes([0.86, 0.02, 0.10, 0.08])
    b_print = Button(ax_print, 'Print\nargs')
    b_save = Button(ax_save, 'Save\npreview')

    def update(_=None):
        cloud_adj = rotate_about_center_then_translate(cloud_ref, anchor_xy, s_yaw.val, s_tx.val, s_ty.val)
        cloud_scatter.set_offsets(cloud_adj)
        fig.canvas.draw_idle()

    def print_args(_=None):
        print('\n[USE THESE VALUES IN THE RENDERER]')
        print(f'--alignment-mode manual_start_end \\\n--start-lat {args.start_lat:.10f} \\\n--start-lon {args.start_lon:.10f} \\\n--end-lat {args.end_lat:.10f} \\\n--end-lon {args.end_lon:.10f} \\\n--refline-scale-mode {args.refline_scale_mode} \\\n--manual-local-start-idx {i0} \\\n--manual-local-end-idx {i1} \\\n--manual-center-mode start \\\n--manual-global-yaw-deg {s_yaw.val:.6f} \\\n--manual-global-tx-m {s_tx.val:.6f} \\\n--manual-global-ty-m {s_ty.val:.6f}')
        print('[INFO] Ref-line base transform:')
        print(json.dumps(info, indent=2))

    def save_preview(_=None):
        out = args.save_preview
        if out is None:
            out = args.cloud_export_dir / f'manual_refline_preview_cloud_{int(args.cloud_idx):06d}.png'
        update()
        fig.savefig(out, dpi=170)
        print(f'[OK] Saved preview: {out}')

    s_yaw.on_changed(update)
    s_tx.on_changed(update)
    s_ty.on_changed(update)
    b_print.on_clicked(print_args)
    b_save.on_clicked(save_preview)

    print('\nInteractive controls:')
    print(' - The large offset should already be gone because start/end lat-lon define the base transform.')
    print(' - Use sliders only for fine correction.')
    print(' - Click Print args and paste those values into the renderer.')
    plt.show()


if __name__ == '__main__':
    main()
