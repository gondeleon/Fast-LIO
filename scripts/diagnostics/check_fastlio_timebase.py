#!/usr/bin/env python3
"""Diagnose Fast-LIO export timebases without pandas.

This script compares:
  - t_frame_s: timestamp extracted from the LiDAR frame filename
  - t_s:       timestamp exported from Fast-LIO /path

For the harbour dataset, t_s - t_frame_s should be almost constant. Radar/GPS
synchronisation should use t_frame_s / filename time as the common timebase.
"""
from __future__ import annotations

import argparse
import csv
import statistics as stats
from pathlib import Path


def guess_timestamp_scale_to_seconds(raw: float) -> float:
    a = abs(float(raw))
    if a > 1e17:
        return 1e-9
    if a > 1e14:
        return 1e-6
    if a > 1e11:
        return 1e-3
    return 1.0


def stamp_from_frame(path_like: str) -> float:
    stem = Path(str(path_like)).stem
    raw = float(stem)
    return raw * guess_timestamp_scale_to_seconds(raw)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check Fast-LIO trajectory timebase offset")
    ap.add_argument("--trajectory-csv", type=Path, required=True, help="Path to trajectory_sensor_pose.csv")
    ap.add_argument("--head", type=int, default=10, help="Rows to print")
    args = ap.parse_args()

    rows = []
    with args.trajectory_csv.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise RuntimeError(f"Empty CSV: {args.trajectory_csv}")
        required = {"frame", "t_s", "x_m", "y_m", "yaw_deg"}
        missing = sorted(required - set(reader.fieldnames))
        if missing:
            raise KeyError(f"Missing columns {missing}; found {reader.fieldnames}")
        for row in reader:
            t_frame_s = stamp_from_frame(row["frame"])
            t_s = float(row["t_s"])
            rows.append({
                "frame": row["frame"],
                "t_frame_s": t_frame_s,
                "t_s": t_s,
                "dt": t_s - t_frame_s,
                "x_m": float(row["x_m"]),
                "y_m": float(row["y_m"]),
                "yaw_deg": float(row["yaw_deg"]),
            })

    if not rows:
        raise RuntimeError("No rows found")

    print("Rows:", len(rows))
    print()
    print(f"First {min(args.head, len(rows))} rows:")
    for r in rows[: args.head]:
        print(
            f"t_frame_s={r['t_frame_s']:.9f} | "
            f"t_s={r['t_s']:.9f} | "
            f"dt={r['dt']:.9f} | "
            f"x={r['x_m']:.3f} | y={r['y_m']:.3f} | yaw={r['yaw_deg']:.3f} | "
            f"frame={Path(r['frame']).name}"
        )

    dts = [r["dt"] for r in rows]
    print()
    print("Offset statistics, FastLIO t_s - frame timestamp:")
    print(f"min    = {min(dts):.9f} s")
    print(f"max    = {max(dts):.9f} s")
    print(f"mean   = {stats.mean(dts):.9f} s")
    print(f"median = {stats.median(dts):.9f} s")
    print(f"std    = {stats.pstdev(dts):.9f} s")

    print()
    print("Time ranges:")
    print(f"frame time : {rows[0]['t_frame_s']:.9f} -> {rows[-1]['t_frame_s']:.9f}")
    print(f"FastLIO t_s: {rows[0]['t_s']:.9f} -> {rows[-1]['t_s']:.9f}")
    print(f"duration frame time : {rows[-1]['t_frame_s'] - rows[0]['t_frame_s']:.3f} s")
    print(f"duration FastLIO t_s: {rows[-1]['t_s'] - rows[0]['t_s']:.3f} s")

    if stats.pstdev(dts) < 1e-3:
        print()
        print("OK: offset is effectively constant. Use filename/frame time as t_common_s for Radar/GPS sync.")
    else:
        print()
        print("WARNING: offset is not constant. Inspect bag timing before interpolating Radar/GPS.")


if __name__ == "__main__":
    main()
