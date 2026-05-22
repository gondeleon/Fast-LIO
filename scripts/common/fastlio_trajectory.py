#!/usr/bin/env python3
"""Load and interpolate Fast-LIO exported trajectories on the common sensor timebase.

The Fast-LIO /path export can contain two useful time notions:

1. ``t_s``: the ROS/path time used by the exported /path messages.
2. ``frame`` basename timestamp: the original LiDAR frame timestamp, e.g.
   ``1763633750706230856.bin`` -> ``1763633750.706230856`` seconds.

For the harbour dataset, Radar and GPS use the same epoch as the frame basename,
while Fast-LIO ``t_s`` is shifted by an almost constant offset. Therefore offline
Radar/LiDAR/GPS synchronisation should use ``t_common_s`` extracted from the
frame basename, not the Fast-LIO ``t_s`` column.
"""
from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

try:
    from .se2_utils import pose2_to_T, wrap_angle_deg
except ImportError:  # allow direct execution: python scripts/common/fastlio_trajectory.py
    from se2_utils import pose2_to_T, wrap_angle_deg


def guess_timestamp_scale_to_seconds(raw_values: Sequence[float]) -> float:
    """Guess whether numeric timestamps are ns/us/ms/s and return scale to seconds."""
    vals = np.asarray(list(raw_values), dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 1.0
    vmax = float(np.max(np.abs(vals)))
    if vmax > 1e17:
        return 1e-9  # nanoseconds, e.g. 1763633750706230856
    if vmax > 1e14:
        return 1e-6  # microseconds
    if vmax > 1e11:
        return 1e-3  # milliseconds
    return 1.0      # seconds


def timestamp_seconds_from_path(path_like: str | Path) -> float:
    """Extract a timestamp in seconds from a filename stem.

    Examples
    --------
    ``/data/points/1763633750706230856.bin`` -> ``1763633750.706230856``.
    """
    stem = Path(str(path_like)).stem
    try:
        raw = float(stem)
    except ValueError as exc:
        raise ValueError(f"Could not parse numeric timestamp from frame path: {path_like}") from exc
    return raw * guess_timestamp_scale_to_seconds([raw])


@dataclass(frozen=True)
class FastLioTrajectory:
    """Fast-LIO local trajectory indexed by common sensor time."""

    t_common_s: np.ndarray
    x_m: np.ndarray
    y_m: np.ndarray
    yaw_deg: np.ndarray
    frame: list[str]
    t_fastlio_s: np.ndarray | None = None

    @property
    def duration_s(self) -> float:
        if len(self.t_common_s) < 2:
            return 0.0
        return float(self.t_common_s[-1] - self.t_common_s[0])

    @property
    def time_range(self) -> tuple[float, float]:
        return float(self.t_common_s[0]), float(self.t_common_s[-1])

    @classmethod
    def from_csv(cls, trajectory_csv: str | Path, *, time_source: str = "frame") -> "FastLioTrajectory":
        """Load ``trajectory_sensor_pose.csv``.

        Parameters
        ----------
        trajectory_csv:
            CSV with at least ``frame,x_m,y_m,yaw_deg``. ``t_s`` is optional.
        time_source:
            ``frame`` is the recommended/default option. ``t_s`` is allowed only
            for debugging with the exported Fast-LIO timebase.
        """
        trajectory_csv = Path(trajectory_csv)
        if not trajectory_csv.exists():
            raise FileNotFoundError(trajectory_csv)
        if time_source not in {"frame", "t_s"}:
            raise ValueError("time_source must be 'frame' or 't_s'")

        rows: list[dict[str, str]] = []
        with trajectory_csv.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise RuntimeError(f"Empty CSV: {trajectory_csv}")
            required = {"frame", "x_m", "y_m", "yaw_deg"}
            missing = sorted(required - set(reader.fieldnames))
            if missing:
                raise KeyError(f"Missing required columns {missing} in {trajectory_csv}; found {reader.fieldnames}")
            for row in reader:
                rows.append(row)

        if not rows:
            raise RuntimeError(f"No rows in {trajectory_csv}")

        frame = [r["frame"] for r in rows]
        x_m = np.asarray([float(r["x_m"]) for r in rows], dtype=np.float64)
        y_m = np.asarray([float(r["y_m"]) for r in rows], dtype=np.float64)
        yaw_deg = np.asarray([float(r["yaw_deg"]) for r in rows], dtype=np.float64)

        has_t_s = "t_s" in rows[0] and rows[0].get("t_s", "") != ""
        t_fastlio_s = np.asarray([float(r["t_s"]) for r in rows], dtype=np.float64) if has_t_s else None

        if time_source == "frame":
            t_common_s = np.asarray([timestamp_seconds_from_path(p) for p in frame], dtype=np.float64)
        else:
            if t_fastlio_s is None:
                raise KeyError("time_source='t_s' requested but CSV has no t_s column")
            t_common_s = t_fastlio_s.copy()

        order = np.argsort(t_common_s)
        t_common_s = t_common_s[order]
        x_m = x_m[order]
        y_m = y_m[order]
        yaw_deg = yaw_deg[order]
        frame = [frame[int(i)] for i in order]
        if t_fastlio_s is not None:
            t_fastlio_s = t_fastlio_s[order]

        # Drop exact duplicate timestamps, keeping the first occurrence.
        keep = np.ones(len(t_common_s), dtype=bool)
        keep[1:] = np.diff(t_common_s) > 0.0
        if not np.all(keep):
            t_common_s = t_common_s[keep]
            x_m = x_m[keep]
            y_m = y_m[keep]
            yaw_deg = yaw_deg[keep]
            frame = [p for p, k in zip(frame, keep) if bool(k)]
            if t_fastlio_s is not None:
                t_fastlio_s = t_fastlio_s[keep]

        if len(t_common_s) < 2:
            raise RuntimeError("Need at least two trajectory samples to interpolate")

        return cls(t_common_s=t_common_s, x_m=x_m, y_m=y_m, yaw_deg=yaw_deg, frame=frame, t_fastlio_s=t_fastlio_s)

    def interpolate(self, query_t_common_s: float | Sequence[float], *, clamp: bool = True) -> dict[str, np.ndarray]:
        """Interpolate x, y, yaw at query times on the common sensor timebase."""
        tq = np.atleast_1d(np.asarray(query_t_common_s, dtype=np.float64))
        if not clamp:
            t0, t1 = self.time_range
            if np.any(tq < t0) or np.any(tq > t1):
                raise ValueError(f"Query outside trajectory range [{t0:.9f}, {t1:.9f}]")

        yaw_rad_unwrapped = np.unwrap(np.deg2rad(self.yaw_deg))
        xq = np.interp(tq, self.t_common_s, self.x_m, left=self.x_m[0], right=self.x_m[-1])
        yq = np.interp(tq, self.t_common_s, self.y_m, left=self.y_m[0], right=self.y_m[-1])
        yaw_q_rad = np.interp(tq, self.t_common_s, yaw_rad_unwrapped, left=yaw_rad_unwrapped[0], right=yaw_rad_unwrapped[-1])
        yaw_q_deg = np.asarray(wrap_angle_deg(np.rad2deg(yaw_q_rad)), dtype=np.float64)
        return {"t_common_s": tq, "x_m": xq, "y_m": yq, "yaw_deg": yaw_q_deg, "yaw_rad": yaw_q_rad}

    def pose_matrices(self, query_t_common_s: float | Sequence[float], *, clamp: bool = True) -> np.ndarray:
        """Return T_map_body/T_map_sensor 4x4 matrices at query times.

        If a scalar query is provided, returns a single 4x4 matrix. Otherwise
        returns an array with shape (N, 4, 4).
        """
        scalar = np.asarray(query_t_common_s).ndim == 0
        q = self.interpolate(query_t_common_s, clamp=clamp)
        Ts = np.stack([pose2_to_T(x, y, yaw) for x, y, yaw in zip(q["x_m"], q["y_m"], q["yaw_rad"])], axis=0)
        return Ts[0] if scalar else Ts

    def nearest_index(self, query_t_common_s: float) -> int:
        """Index of the trajectory sample nearest to query time."""
        return int(np.argmin(np.abs(self.t_common_s - float(query_t_common_s))))

    def offset_stats_fastlio_minus_frame(self) -> dict[str, float] | None:
        """Return stats for t_fastlio_s - t_common_s when both are available."""
        if self.t_fastlio_s is None:
            return None
        dt = np.asarray(self.t_fastlio_s - self.t_common_s, dtype=np.float64)
        return {
            "min_s": float(np.min(dt)),
            "max_s": float(np.max(dt)),
            "mean_s": float(np.mean(dt)),
            "median_s": float(np.median(dt)),
            "std_s": float(np.std(dt)),
        }


def _main() -> None:
    ap = argparse.ArgumentParser(description="Inspect/interpolate a Fast-LIO trajectory export")
    ap.add_argument("--trajectory-csv", type=Path, required=True)
    ap.add_argument("--query-time-s", type=float, default=None, help="Common sensor time to interpolate, e.g. radar filename timestamp in seconds")
    ap.add_argument("--time-source", choices=["frame", "t_s"], default="frame")
    args = ap.parse_args()

    traj = FastLioTrajectory.from_csv(args.trajectory_csv, time_source=args.time_source)
    print(f"Loaded {len(traj.t_common_s)} poses")
    print(f"time_source        : {args.time_source}")
    print(f"common time range  : {traj.t_common_s[0]:.9f} -> {traj.t_common_s[-1]:.9f}")
    print(f"duration           : {traj.duration_s:.3f} s")
    print(f"first pose         : x={traj.x_m[0]:.3f}, y={traj.y_m[0]:.3f}, yaw={traj.yaw_deg[0]:.3f} deg")
    print(f"last pose          : x={traj.x_m[-1]:.3f}, y={traj.y_m[-1]:.3f}, yaw={traj.yaw_deg[-1]:.3f} deg")
    stats = traj.offset_stats_fastlio_minus_frame()
    if stats is not None:
        print("FastLIO t_s - frame timestamp:")
        for k, v in stats.items():
            print(f"  {k:8s}: {v:.9f}")
    if args.query_time_s is not None:
        q = traj.interpolate(args.query_time_s)
        print("Interpolated query:")
        print(f"  t={q['t_common_s'][0]:.9f}, x={q['x_m'][0]:.3f}, y={q['y_m'][0]:.3f}, yaw={q['yaw_deg'][0]:.3f} deg")


if __name__ == "__main__":
    _main()
