#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


def stamp_to_sec(stamp) -> Optional[float]:
    if stamp is None:
        return None
    sec = int(getattr(stamp, 'sec', 0))
    nsec = int(getattr(stamp, 'nanosec', 0))
    if sec == 0 and nsec == 0:
        return None
    return float(sec) + 1e-9 * float(nsec)


def pointcloud2_xyz_numpy(msg) -> np.ndarray:
    try:
        import sensor_msgs_py.point_cloud2 as pc2
    except Exception as e:
        raise RuntimeError(
            'Could not import sensor_msgs_py.point_cloud2. Run inside a sourced ROS 2 environment.'
        ) from e

    # Fast path available in ROS 2 Humble+.
    try:
        arr = pc2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        arr = np.asarray(arr)
        if arr.ndim == 1 and arr.dtype.names is not None:
            xyz = np.stack([arr['x'], arr['y'], arr['z']], axis=1).astype(np.float32)
        else:
            xyz = arr.reshape(-1, 3).astype(np.float32)
        return xyz
    except Exception:
        # Conservative fallback.
        pts = list(pc2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True))
        if not pts:
            return np.zeros((0, 3), dtype=np.float32)
        return np.asarray(pts, dtype=np.float32).reshape(-1, 3)


def filter_and_sample_xyz(
    xyz: np.ndarray,
    min_range_m: float,
    max_range_m: float,
    min_z_m: float,
    max_z_m: float,
    max_points: int,
) -> np.ndarray:
    if xyz.size == 0:
        return np.zeros((0, 2), dtype=np.float32)

    x = xyz[:, 0].astype(np.float64, copy=False)
    y = xyz[:, 1].astype(np.float64, copy=False)
    z = xyz[:, 2].astype(np.float64, copy=False)
    r = np.hypot(x, y)

    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    mask &= r >= float(min_range_m)
    mask &= r <= float(max_range_m)
    mask &= z >= float(min_z_m)
    mask &= z <= float(max_z_m)

    xy = np.stack([x[mask], y[mask]], axis=1).astype(np.float32)
    if max_points > 0 and len(xy) > max_points:
        idx = np.linspace(0, len(xy) - 1, int(max_points)).astype(np.int64)
        xy = xy[idx]
    return xy


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description='Export FAST-LIO /cloud_registered PointCloud2 messages to compressed XY .npz files.'
    )
    ap.add_argument('--bag', type=Path, required=True, help='ROS 2 bag URI or MCAP path/directory.')
    ap.add_argument('--storage-id', type=str, default='mcap')
    ap.add_argument('--cloud-topic', type=str, default='/cloud_registered')
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--start-msg-idx', type=int, default=0, help='0-based cloud message index, inclusive.')
    ap.add_argument('--end-msg-idx', type=int, default=None, help='0-based cloud message index, inclusive.')
    ap.add_argument('--every', type=int, default=1, help='Export every Nth cloud message after start/end filtering.')
    ap.add_argument('--max-messages', type=int, default=None)
    ap.add_argument('--min-range-m', type=float, default=2.0)
    ap.add_argument('--max-range-m', type=float, default=150.0)
    ap.add_argument('--min-z-m', type=float, default=-2.0)
    ap.add_argument('--max-z-m', type=float, default=3.0)
    ap.add_argument('--max-points-per-msg', type=int, default=30000)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clouds_dir = args.output_dir / 'clouds_npz'
    clouds_dir.mkdir(parents=True, exist_ok=True)

    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except Exception as e:
        raise RuntimeError(
            'Could not import ROS 2 Python modules. Run this script inside a sourced ROS 2 environment, e.g.\n'
            '  source /opt/ros/humble/setup.bash\n'
            f'Original error: {type(e).__name__}: {e}'
        ) from e

    storage_options = rosbag2_py.StorageOptions(uri=str(args.bag), storage_id=str(args.storage_id))
    converter_options = rosbag2_py.ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)

    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if args.cloud_topic not in topic_types:
        available = '\n  '.join(sorted(topic_types))
        raise KeyError(f'Topic {args.cloud_topic!r} not found. Available topics:\n  {available}')
    if topic_types[args.cloud_topic] != 'sensor_msgs/msg/PointCloud2':
        raise TypeError(
            f'Topic {args.cloud_topic!r} has type {topic_types[args.cloud_topic]!r}, expected sensor_msgs/msg/PointCloud2.'
        )

    MsgType = get_message(topic_types[args.cloud_topic])
    manifest_rows = []
    seen_cloud_idx = -1
    exported_count = 0

    print(f'[INFO] Reading {args.cloud_topic} from {args.bag}')
    while reader.has_next():
        topic, data, bag_t_nsec = reader.read_next()
        if topic != args.cloud_topic:
            continue

        seen_cloud_idx += 1
        if seen_cloud_idx < int(args.start_msg_idx):
            continue
        if args.end_msg_idx is not None and seen_cloud_idx > int(args.end_msg_idx):
            break
        if ((seen_cloud_idx - int(args.start_msg_idx)) % max(1, int(args.every))) != 0:
            continue
        if args.max_messages is not None and exported_count >= int(args.max_messages):
            break

        msg = deserialize_message(data, MsgType)
        t_s = stamp_to_sec(msg.header.stamp)
        if t_s is None:
            t_s = float(bag_t_nsec) * 1e-9

        xyz = pointcloud2_xyz_numpy(msg)
        xy = filter_and_sample_xyz(
            xyz,
            min_range_m=args.min_range_m,
            max_range_m=args.max_range_m,
            min_z_m=args.min_z_m,
            max_z_m=args.max_z_m,
            max_points=args.max_points_per_msg,
        )

        npz_name = f'cloud_{exported_count:06d}.npz'
        npz_path = clouds_dir / npz_name
        np.savez_compressed(npz_path, xy=xy, t_s=np.asarray([float(t_s)], dtype=np.float64))

        manifest_rows.append({
            'export_idx': exported_count,
            'cloud_msg_idx': seen_cloud_idx,
            't_s': f'{float(t_s):.9f}',
            'bag_t_s': f'{float(bag_t_nsec) * 1e-9:.9f}',
            'npz_path': str(npz_path),
            'n_points_xy': int(len(xy)),
        })
        exported_count += 1
        if exported_count % 50 == 0:
            print(f'[INFO] exported clouds: {exported_count}')

    manifest_csv = args.output_dir / 'cloud_registered_manifest.csv'
    with manifest_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(
            f,
            fieldnames=['export_idx', 'cloud_msg_idx', 't_s', 'bag_t_s', 'npz_path', 'n_points_xy'],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    cfg = {
        'source': 'fastlio_cloud_registered_export',
        'bag': str(args.bag),
        'storage_id': args.storage_id,
        'cloud_topic': args.cloud_topic,
        'start_msg_idx': args.start_msg_idx,
        'end_msg_idx': args.end_msg_idx,
        'every': args.every,
        'min_range_m': args.min_range_m,
        'max_range_m': args.max_range_m,
        'min_z_m': args.min_z_m,
        'max_z_m': args.max_z_m,
        'max_points_per_msg': args.max_points_per_msg,
        'manifest_csv': str(manifest_csv),
        'clouds_dir': str(clouds_dir),
        'exported_count': exported_count,
        'convention': '/cloud_registered is assumed to already be expressed in the FAST-LIO map/world frame. No per-frame pose transform is applied later.',
    }
    (args.output_dir / 'cloud_registered_export_config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')

    print(f'[OK] Wrote manifest: {manifest_csv}')
    print(f'[OK] Wrote clouds dir: {clouds_dir}')
    print(f'[OK] Exported clouds: {exported_count}')


if __name__ == '__main__':
    main()
