#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer


# =============================================================================
# CSV / time utilities
# =============================================================================

def read_csv_auto(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    for sep in [None, ';', ',']:
        try:
            df = pd.read_csv(path) if sep is None else pd.read_csv(path, sep=sep)
            if len(df.columns) > 1:
                return df
        except Exception:
            pass
    raise RuntimeError(f"Could not read CSV: {path}")


def guess_timestamp_scale_to_seconds(values) -> float:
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


def normalize_time_to_seconds(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").astype(float)
    scale = guess_timestamp_scale_to_seconds(vals.dropna().values)
    return vals * scale


# =============================================================================
# Geometry utilities
# =============================================================================

def wrap_deg(a: float) -> float:
    return ((float(a) + 180.0) % 360.0) - 180.0


def path_length(xy: np.ndarray) -> float:
    xy = np.asarray(xy, dtype=float)
    if len(xy) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))


def apply_discrete_transform(
    xy: np.ndarray,
    swap_xy: bool = False,
    mirror_x: bool = False,
    mirror_y: bool = False,
) -> np.ndarray:
    xy = np.asarray(xy, dtype=float).copy()
    if swap_xy:
        xy = xy[:, [1, 0]]
    if mirror_x:
        xy[:, 0] *= -1.0
    if mirror_y:
        xy[:, 1] *= -1.0
    return xy


def apply_rotation(xy: np.ndarray, rot_deg: float) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    th = math.radians(float(rot_deg))
    c, s = math.cos(th), math.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=float)
    return (R @ xy.T).T


def apply_similarity_no_scale(
    xy: np.ndarray,
    swap_xy: bool = False,
    mirror_x: bool = False,
    mirror_y: bool = False,
    rot_deg: float = 0.0,
) -> np.ndarray:
    xy = apply_discrete_transform(xy, swap_xy=swap_xy, mirror_x=mirror_x, mirror_y=mirror_y)
    xy = apply_rotation(xy, rot_deg)
    return xy


def anchor_to_abs(xy_local_enu: np.ndarray, anchor_abs_xy: np.ndarray) -> np.ndarray:
    xy_local_enu = np.asarray(xy_local_enu, dtype=float)
    anchor_abs_xy = np.asarray(anchor_abs_xy, dtype=float)
    if len(xy_local_enu) == 0:
        return xy_local_enu.copy()
    return xy_local_enu + (anchor_abs_xy - xy_local_enu[0])


def compute_error_metrics(est_xy: np.ndarray, ref_xy: np.ndarray) -> Dict[str, float]:
    est_xy = np.asarray(est_xy, dtype=float)
    ref_xy = np.asarray(ref_xy, dtype=float)
    if len(est_xy) == 0 or len(ref_xy) == 0:
        return {
            "n_matches": 0,
            "rmse_2d_m": float("nan"),
            "mae_2d_m": float("nan"),
            "p50_m": float("nan"),
            "p95_m": float("nan"),
            "p99_m": float("nan"),
            "max_m": float("nan"),
        }
    err = np.linalg.norm(est_xy - ref_xy, axis=1)
    return {
        "n_matches": int(len(err)),
        "rmse_2d_m": float(np.sqrt(np.mean(err ** 2))),
        "mae_2d_m": float(np.mean(err)),
        "p50_m": float(np.percentile(err, 50)),
        "p95_m": float(np.percentile(err, 95)),
        "p99_m": float(np.percentile(err, 99)),
        "max_m": float(np.max(err)),
    }


def sample_at_times(src_t: np.ndarray, src_xy: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    x = np.interp(query_t, src_t, src_xy[:, 0])
    y = np.interp(query_t, src_t, src_xy[:, 1])
    return np.column_stack([x, y])


# =============================================================================
# GPS / projection utilities
# =============================================================================

def utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    zone = int((lon + 180) / 6) + 1
    return 32600 + zone if lat >= 0 else 32700 + zone


def transformer_from_epsg(epsg: int) -> Tuple[Transformer, Transformer]:
    tf_to = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    tf_from = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return tf_to, tf_from


def latlon_to_projected_xy(lat, lon, epsg: Optional[int] = None):
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if epsg is None:
        lat0 = float(np.nanmedian(lat))
        lon0 = float(np.nanmedian(lon))
        epsg = utm_epsg_from_lonlat(lon0, lat0)
    tf, _ = transformer_from_epsg(int(epsg))
    x, y = tf.transform(lon, lat)
    return np.asarray(x), np.asarray(y), int(epsg)


def projected_xy_to_latlon(x, y, epsg: int):
    _, tf = transformer_from_epsg(int(epsg))
    lon, lat = tf.transform(np.asarray(x), np.asarray(y))
    return np.asarray(lat), np.asarray(lon)


def load_gps(
    gps_csv: Path,
    gps_time_col: str,
    gps_max_speed_mps: float,
    epsg: Optional[int] = None,
) -> Tuple[pd.DataFrame, int]:
    gps = read_csv_auto(gps_csv)
    expected = {gps_time_col, "latitude", "longitude"}
    if not expected.issubset(gps.columns):
        raise ValueError(f"GPS CSV must contain at least {expected}, got {list(gps.columns)}")

    gps = gps[[gps_time_col, "latitude", "longitude"]].copy().rename(columns={gps_time_col: "t_s"})
    gps["t_s"] = normalize_time_to_seconds(gps["t_s"])
    gps = gps.dropna(subset=["t_s", "latitude", "longitude"]).copy()
    gps = gps[(gps["latitude"].between(-90, 90)) & (gps["longitude"].between(-180, 180))].copy()
    gps = gps.sort_values("t_s").drop_duplicates(subset="t_s", keep="first").reset_index(drop=True)

    gx_abs, gy_abs, epsg = latlon_to_projected_xy(gps["latitude"].values, gps["longitude"].values, epsg=epsg)
    gps["x_abs_m"] = gx_abs
    gps["y_abs_m"] = gy_abs

    gps = filter_gps_by_speed(gps, max_speed_mps=gps_max_speed_mps)
    gps["x_m"] = gps["x_abs_m"] - gps["x_abs_m"].iloc[0]
    gps["y_m"] = gps["y_abs_m"] - gps["y_abs_m"].iloc[0]
    return gps, int(epsg)


def filter_gps_by_speed(df: pd.DataFrame, max_speed_mps: float = 20.0, max_iter: int = 10) -> pd.DataFrame:
    if max_speed_mps <= 0 or len(df) < 3:
        return df.copy()

    pts = df[["x_abs_m", "y_abs_m"]].values
    t = df["t_s"].values
    keep = np.ones(len(df), dtype=bool)

    for _ in range(max_iter):
        idx = np.where(keep)[0]
        changed = False
        if len(idx) < 3:
            break
        for j in range(1, len(idx) - 1):
            i = idx[j]
            ip = idx[j - 1]
            inx = idx[j + 1]
            dt1 = t[i] - t[ip]
            dt2 = t[inx] - t[i]
            dt_skip = t[inx] - t[ip]
            if dt1 <= 0 or dt2 <= 0 or dt_skip <= 0:
                keep[i] = False
                changed = True
                continue
            v1 = np.linalg.norm(pts[i] - pts[ip]) / dt1
            v2 = np.linalg.norm(pts[inx] - pts[i]) / dt2
            vskip = np.linalg.norm(pts[inx] - pts[ip]) / dt_skip
            if (v1 > max_speed_mps or v2 > max_speed_mps) and vskip < max_speed_mps:
                keep[i] = False
                changed = True
        if not changed:
            break

    return df.loc[keep].copy().reset_index(drop=True)


# =============================================================================
# Odometry loading / transforms
# =============================================================================

def load_odom_csv(
    path: Path,
    time_col: str,
    x_col: str,
    y_col: str,
    yaw_col: Optional[str],
) -> pd.DataFrame:
    df = read_csv_auto(path)
    need = {time_col, x_col, y_col}
    if not need.issubset(df.columns):
        raise ValueError(f"{path} missing required columns {need - set(df.columns)}")
    cols = [time_col, x_col, y_col]
    if yaw_col and yaw_col in df.columns:
        cols.append(yaw_col)
    out = df[cols].copy().rename(columns={time_col: "t_s", x_col: "x_m", y_col: "y_m"})
    if yaw_col and yaw_col in df.columns:
        out = out.rename(columns={yaw_col: "yaw_deg"})
    else:
        out["yaw_deg"] = 0.0
    out["t_s"] = normalize_time_to_seconds(out["t_s"])
    out = out.dropna(subset=["t_s", "x_m", "y_m"]).sort_values("t_s").reset_index(drop=True)
    return out


def transform_odom_to_enu_abs(
    odom_df: pd.DataFrame,
    *,
    anchor_abs_xy: np.ndarray,
    heading_deg: float,
    sensor_rot_deg: float,
    swap_xy: bool,
    mirror_x: bool,
    mirror_y: bool,
) -> Dict[str, object]:
    """Convert local odometry to projected ENU-like absolute coordinates.

    Order:
      1. optional local convention fixes: swap/mirror
      2. sensor-specific rotation into common local body convention
      3. global initial heading into ENU
      4. anchor first pose to anchor_abs_xy

    The final plot frame is projected x=east, y=north.
    """
    base_xy = odom_df[["x_m", "y_m"]].values.astype(float)
    xy_common = apply_similarity_no_scale(
        base_xy,
        swap_xy=swap_xy,
        mirror_x=mirror_x,
        mirror_y=mirror_y,
        rot_deg=sensor_rot_deg,
    )
    xy_enu_local = apply_rotation(xy_common, heading_deg)
    xy_abs = anchor_to_abs(xy_enu_local, anchor_abs_xy)

    out = odom_df.copy()
    out["x_common_m"] = xy_common[:, 0]
    out["y_common_m"] = xy_common[:, 1]
    out["x_enu_local_m"] = xy_enu_local[:, 0]
    out["y_enu_local_m"] = xy_enu_local[:, 1]
    out["x_anchor_abs_m"] = xy_abs[:, 0]
    out["y_anchor_abs_m"] = xy_abs[:, 1]

    return {
        "df": out,
        "xy_common": xy_common,
        "xy_enu_local": xy_enu_local,
        "xy_abs": xy_abs,
        "path_length_common_m": path_length(xy_common),
        "path_length_enu_m": path_length(xy_enu_local),
    }


def choose_manual_anchor(anchor_lat: float, anchor_lon: float, epsg: Optional[int]) -> Tuple[np.ndarray, int, Dict[str, object]]:
    if epsg is None:
        epsg = utm_epsg_from_lonlat(anchor_lon, anchor_lat)
    tf, _ = transformer_from_epsg(int(epsg))
    x, y = tf.transform(float(anchor_lon), float(anchor_lat))
    info = {
        "anchor_mode": "manual",
        "anchor_lat": float(anchor_lat),
        "anchor_lon": float(anchor_lon),
        "epsg": int(epsg),
    }
    return np.array([x, y], dtype=float), int(epsg), info


def choose_anchor_from_gps(
    gps_df: pd.DataFrame,
    mode: str,
    manual_lat: Optional[float],
    manual_lon: Optional[float],
    epsg: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    if mode == "gps_first":
        anchor = np.array([gps_df["x_abs_m"].iloc[0], gps_df["y_abs_m"].iloc[0]], dtype=float)
        return anchor, {
            "anchor_mode": mode,
            "anchor_lat": float(gps_df["latitude"].iloc[0]),
            "anchor_lon": float(gps_df["longitude"].iloc[0]),
            "epsg": int(epsg),
        }
    if mode == "gps_manual":
        if manual_lat is None or manual_lon is None:
            raise ValueError("--anchor-mode gps_manual requires --anchor-lat and --anchor-lon")
        anchor, _, info = choose_manual_anchor(manual_lat, manual_lon, epsg)
        info["anchor_mode"] = "gps_manual"
        return anchor, info
    raise ValueError(f"Unsupported anchor-mode: {mode}")


# =============================================================================
# Evaluation utilities
# =============================================================================

def evaluate_vs_gps(odom_out: pd.DataFrame, gps_df: pd.DataFrame) -> Dict[str, float]:
    t_est = odom_out["t_s"].values
    t_ref = gps_df["t_s"].values
    mask = (t_est >= t_ref.min()) & (t_est <= t_ref.max())
    te = t_est[mask]
    est_eval = odom_out.loc[mask, ["x_anchor_abs_m", "y_anchor_abs_m"]].values
    gps_eval = sample_at_times(t_ref, gps_df[["x_abs_m", "y_abs_m"]].values, te)
    metrics = compute_error_metrics(est_eval, gps_eval)
    metrics["odom_path_length_m"] = path_length(odom_out[["x_common_m", "y_common_m"]].values)
    return metrics


def evaluate_radar_lidar_temporal(radar_out: pd.DataFrame, lidar_out: pd.DataFrame) -> Dict[str, float]:
    rt = radar_out["t_s"].values
    lt = lidar_out["t_s"].values
    tmin = max(float(np.min(rt)), float(np.min(lt)))
    tmax = min(float(np.max(rt)), float(np.max(lt)))
    mask = (rt >= tmin) & (rt <= tmax)
    if np.sum(mask) == 0:
        return {
            "n_matches": 0,
            "rmse_2d_m": float("nan"),
            "mae_2d_m": float("nan"),
            "p50_m": float("nan"),
            "p95_m": float("nan"),
            "p99_m": float("nan"),
            "max_m": float("nan"),
        }
    radar_xy = radar_out.loc[mask, ["x_anchor_abs_m", "y_anchor_abs_m"]].values
    lidar_xy = sample_at_times(
        lt,
        lidar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values,
        rt[mask],
    )
    return compute_error_metrics(radar_xy, lidar_xy)


def crop_to_common_time(
    gps: Optional[pd.DataFrame],
    radar_out: pd.DataFrame,
    lidar_out: pd.DataFrame,
    include_gps: bool,
    fastlio_out: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.DataFrame], pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame], Dict[str, float]]:
    """Crop trajectories to their shared time interval.

    If GPS is included, the interval is intersection(GPS, Radar, LiDAR, optional FAST-LIO).
    If GPS is not included, the interval is intersection(Radar, LiDAR, optional FAST-LIO).
    """
    starts = [float(radar_out["t_s"].min()), float(lidar_out["t_s"].min())]
    ends = [float(radar_out["t_s"].max()), float(lidar_out["t_s"].max())]

    if fastlio_out is not None:
        starts.append(float(fastlio_out["t_s"].min()))
        ends.append(float(fastlio_out["t_s"].max()))

    if include_gps and gps is not None:
        starts.append(float(gps["t_s"].min()))
        ends.append(float(gps["t_s"].max()))

    tmin = max(starts)
    tmax = min(ends)

    if tmax <= tmin:
        raise RuntimeError(
            f"No common time interval. tmin={tmin:.6f}, tmax={tmax:.6f}. "
            "Check timestamps and units. If FAST-LIO uses Ouster header time while GPS/Radar/LiDAR use Unix/publish time, "
            "run once without --plot-common-time or use --fastlio-time-offset-s."
        )

    radar_c = radar_out[(radar_out["t_s"] >= tmin) & (radar_out["t_s"] <= tmax)].copy().reset_index(drop=True)
    lidar_c = lidar_out[(lidar_out["t_s"] >= tmin) & (lidar_out["t_s"] <= tmax)].copy().reset_index(drop=True)

    fastlio_c = None
    if fastlio_out is not None:
        fastlio_c = fastlio_out[(fastlio_out["t_s"] >= tmin) & (fastlio_out["t_s"] <= tmax)].copy().reset_index(drop=True)

    gps_c = None
    if include_gps and gps is not None:
        gps_c = gps[(gps["t_s"] >= tmin) & (gps["t_s"] <= tmax)].copy().reset_index(drop=True)

    info = {
        "common_t_min_s": float(tmin),
        "common_t_max_s": float(tmax),
        "common_duration_s": float(tmax - tmin),
        "n_radar_common": int(len(radar_c)),
        "n_lidar_common": int(len(lidar_c)),
        "n_fastlio_common": int(len(fastlio_c)) if fastlio_c is not None else 0,
        "n_gps_common": int(len(gps_c)) if gps_c is not None else 0,
    }
    return gps_c, radar_c, lidar_c, fastlio_c, info


# =============================================================================
# Plotting
# =============================================================================

def add_equal_xy_plot(gps, radar_out, lidar_out, out_dir: Path, title: str, include_gps: bool, fastlio_out=None):
    plt.figure(figsize=(10, 10))
    if include_gps and gps is not None:
        gps_rel0 = np.array([gps["x_abs_m"].iloc[0], gps["y_abs_m"].iloc[0]])
        gps_rel = gps[["x_abs_m", "y_abs_m"]].values - gps_rel0
        anchor0 = gps_rel0
    else:
        anchor0 = radar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values[0]

    radar_rel = radar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values - anchor0
    lidar_rel = lidar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values - anchor0
    fastlio_rel = None
    if fastlio_out is not None:
        fastlio_rel = fastlio_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values - anchor0

    if include_gps and gps is not None:
        plt.plot(gps_rel[:, 0], gps_rel[:, 1], label="GPS reference", linewidth=2)
    plt.plot(radar_rel[:, 0], radar_rel[:, 1], label="Radar odometry", linewidth=2)
    plt.plot(lidar_rel[:, 0], lidar_rel[:, 1], label="LiDAR odometry", linewidth=2)
    if fastlio_rel is not None:
        plt.plot(fastlio_rel[:, 0], fastlio_rel[:, 1], label="FAST-LIO", linewidth=2)
    plt.scatter([0], [0], s=60, marker="o", label="Anchor/start")
    plt.title(title)
    plt.xlabel("x ENU-like [m] (east)")
    plt.ylabel("y ENU-like [m] (north)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "trajectory_xy_anchor_compare.png", dpi=200)
    plt.close()


def add_time_series_plot(gps, radar_out, lidar_out, out_dir: Path, include_gps: bool, fastlio_out=None):
    plt.figure(figsize=(12, 5))
    t0_candidates = [radar_out["t_s"].iloc[0], lidar_out["t_s"].iloc[0]]
    if fastlio_out is not None:
        t0_candidates.append(fastlio_out["t_s"].iloc[0])
    if include_gps and gps is not None:
        t0_candidates.append(gps["t_s"].iloc[0])
    t0 = float(min(t0_candidates))

    if include_gps and gps is not None:
        anchor0 = np.array([gps["x_abs_m"].iloc[0], gps["y_abs_m"].iloc[0]])
        gps_rel = gps[["x_abs_m", "y_abs_m"]].values - anchor0
        plt.plot(gps["t_s"] - t0, gps_rel[:, 0], label="GPS east")
        plt.plot(gps["t_s"] - t0, gps_rel[:, 1], label="GPS north")
    else:
        anchor0 = radar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values[0]

    radar_rel = radar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values - anchor0
    lidar_rel = lidar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values - anchor0
    fastlio_rel = None
    if fastlio_out is not None:
        fastlio_rel = fastlio_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values - anchor0

    plt.plot(radar_out["t_s"] - t0, radar_rel[:, 0], "--", label="Radar east")
    plt.plot(radar_out["t_s"] - t0, radar_rel[:, 1], "--", label="Radar north")
    plt.plot(lidar_out["t_s"] - t0, lidar_rel[:, 0], ":", label="LiDAR east")
    plt.plot(lidar_out["t_s"] - t0, lidar_rel[:, 1], ":", label="LiDAR north")
    if fastlio_rel is not None:
        plt.plot(fastlio_out["t_s"] - t0, fastlio_rel[:, 0], "-.", label="FAST-LIO east")
        plt.plot(fastlio_out["t_s"] - t0, fastlio_rel[:, 1], "-.", label="FAST-LIO north")
    plt.xlabel("time [s]")
    plt.ylabel("position relative to anchor [m]")
    plt.title("ENU position components vs time")
    plt.grid(True)
    plt.legend(ncol=3)
    plt.tight_layout()
    plt.savefig(out_dir / "trajectory_time_series_anchor_compare.png", dpi=200)
    plt.close()


def add_map_plot(gps, radar_out, lidar_out, epsg: int, out_dir: Path, pad_frac: float, include_gps: bool, fastlio_out=None):
    radar_abs = radar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values
    lidar_abs = lidar_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values
    fastlio_abs = None
    if fastlio_out is not None:
        fastlio_abs = fastlio_out[["x_anchor_abs_m", "y_anchor_abs_m"]].values

    radar_lat, radar_lon = projected_xy_to_latlon(radar_abs[:, 0], radar_abs[:, 1], epsg)
    lidar_lat, lidar_lon = projected_xy_to_latlon(lidar_abs[:, 0], lidar_abs[:, 1], epsg)
    if fastlio_abs is not None:
        fastlio_lat, fastlio_lon = projected_xy_to_latlon(fastlio_abs[:, 0], fastlio_abs[:, 1], epsg)
    else:
        fastlio_lat, fastlio_lon = None, None

    try:
        import contextily as ctx
        tf_merc = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:3857", always_xy=True)

        radar_mx, radar_my = tf_merc.transform(radar_abs[:, 0], radar_abs[:, 1])
        lidar_mx, lidar_my = tf_merc.transform(lidar_abs[:, 0], lidar_abs[:, 1])
        if fastlio_abs is not None:
            fastlio_mx, fastlio_my = tf_merc.transform(fastlio_abs[:, 0], fastlio_abs[:, 1])
        else:
            fastlio_mx, fastlio_my = None, None

        fig, ax = plt.subplots(figsize=(10, 10))
        xs_all = [radar_mx, lidar_mx]
        ys_all = [radar_my, lidar_my]
        if fastlio_mx is not None:
            xs_all.append(fastlio_mx)
            ys_all.append(fastlio_my)

        if include_gps and gps is not None:
            gps_mx, gps_my = tf_merc.transform(gps["x_abs_m"].values, gps["y_abs_m"].values)
            ax.plot(gps_mx, gps_my, label="GPS reference", linewidth=2)
            xs_all.append(gps_mx)
            ys_all.append(gps_my)

        ax.plot(radar_mx, radar_my, label="Radar odometry", linewidth=2)
        ax.plot(lidar_mx, lidar_my, label="LiDAR odometry", linewidth=2)
        if fastlio_mx is not None:
            ax.plot(fastlio_mx, fastlio_my, label="FAST-LIO", linewidth=2)
        ax.scatter([radar_mx[0]], [radar_my[0]], s=60, marker="o", label="Anchor/start")

        xmin = min(float(np.min(v)) for v in xs_all)
        xmax = max(float(np.max(v)) for v in xs_all)
        ymin = min(float(np.min(v)) for v in ys_all)
        ymax = max(float(np.max(v)) for v in ys_all)
        padx = max((xmax - xmin) * pad_frac, 50.0)
        pady = max((ymax - ymin) * pad_frac, 50.0)
        ax.set_xlim(xmin - padx, xmax + padx)
        ax.set_ylim(ymin - pady, ymax + pady)
        ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik)
        ax.set_axis_off()
        ax.set_title("Radar + LiDAR + FAST-LIO anchored ENU comparison" + (" + GPS" if include_gps else ""))
        ax.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "trajectory_map_anchor_compare.png", dpi=200)
        plt.close(fig)
    except Exception as e:
        print(f"[WARN] Could not create basemap overlay: {e}")
        plt.figure(figsize=(10, 10))
        if include_gps and gps is not None:
            plt.plot(gps["longitude"], gps["latitude"], label="GPS reference", linewidth=2)
        plt.plot(radar_lon, radar_lat, label="Radar odometry", linewidth=2)
        plt.plot(lidar_lon, lidar_lat, label="LiDAR odometry", linewidth=2)
        if fastlio_lat is not None:
            plt.plot(fastlio_lon, fastlio_lat, label="FAST-LIO", linewidth=2)
        plt.xlabel("longitude")
        plt.ylabel("latitude")
        plt.title("Radar + LiDAR + FAST-LIO anchored comparison (no basemap)")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "trajectory_map_anchor_compare.png", dpi=200)
        plt.close()


# =============================================================================
# CLI
# =============================================================================

def parse_float_list(text: str) -> List[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Compare Radar odometry, LiDAR odometry, optional FAST-LIO, and optionally GPS. "
            "The final plotting frame is projected ENU-like coordinates: x=east, y=north."
        )
    )

    p.add_argument("--radar-csv", required=True)
    p.add_argument("--lidar-csv", required=True)
    p.add_argument("--out-dir", required=True)

    p.add_argument("--gps-csv", default=None, help="Optional. If omitted, only Radar and LiDAR are compared.")
    p.add_argument("--gps-time-col", default="timestamp")
    p.add_argument("--gps-max-speed-mps", type=float, default=20.0, help="Set <=0 to disable GPS spike filter.")

    p.add_argument("--radar-time-col", default="t_s")
    p.add_argument("--radar-x-col", default="x_m")
    p.add_argument("--radar-y-col", default="y_m")
    p.add_argument("--radar-yaw-col", default="yaw_deg")

    p.add_argument("--lidar-time-col", default="t_s")
    p.add_argument("--lidar-x-col", default="x_m")
    p.add_argument("--lidar-y-col", default="y_m")
    p.add_argument("--lidar-yaw-col", default="yaw_deg")

    p.add_argument("--fastlio-csv", default=None, help="Optional FAST-LIO trajectory CSV exported from /path.")
    p.add_argument("--fastlio-time-col", default="t_s")
    p.add_argument("--fastlio-x-col", default="x_m")
    p.add_argument("--fastlio-y-col", default="y_m")
    p.add_argument("--fastlio-yaw-col", default="yaw_deg")
    p.add_argument("--fastlio-time-offset-s", type=float, default=0.0,
                   help="Optional offset added to FAST-LIO timestamps before common-time cropping/evaluation.")

    p.add_argument(
        "--anchor-mode",
        choices=["gps_first", "gps_manual", "manual"],
        default="gps_first",
        help=(
            "gps_first/gps_manual require --gps-csv. "
            "manual uses --anchor-lat/--anchor-lon without GPS and is intended for Radar+LiDAR-only comparison."
        ),
    )
    p.add_argument("--anchor-lat", type=float, default=None)
    p.add_argument("--anchor-lon", type=float, default=None)
    p.add_argument("--epsg", type=int, default=None, help="Optional projected CRS EPSG. If omitted, UTM is inferred.")
    p.add_argument("--initial-heading-deg", type=float, default=0.0,
                   help="Rotation from common odometry local frame to ENU plot frame. Positive is CCW.")

    p.add_argument("--map-zoom-pad-frac", type=float, default=0.10)

    # Radar convention options before ENU heading
    p.add_argument("--radar-swap-xy", action="store_true")
    p.add_argument("--radar-mirror-x", action="store_true")
    p.add_argument("--radar-mirror-y", action="store_true")
    p.add_argument("--radar-rot-deg", type=float, default=0.0,
                   help="Sensor-specific radar rotation before applying initial heading to ENU.")

    # LiDAR convention options before ENU heading
    p.add_argument("--lidar-swap-xy", action="store_true")
    p.add_argument("--lidar-mirror-x", action="store_true")
    p.add_argument("--lidar-mirror-y", action="store_true")
    p.add_argument("--lidar-rot-deg", type=float, default=0.0,
                   help="Sensor-specific LiDAR rotation before applying initial heading to ENU.")

    # FAST-LIO convention options before ENU heading
    p.add_argument("--fastlio-swap-xy", action="store_true")
    p.add_argument("--fastlio-mirror-x", action="store_true")
    p.add_argument("--fastlio-mirror-y", action="store_true")
    p.add_argument("--fastlio-rot-deg", type=float, default=0.0,
                   help="Sensor-specific FAST-LIO rotation before applying initial heading to ENU.")

    p.add_argument("--plot-common-time", action="store_true",
                   help="Crop GPS/Radar/LiDAR/FAST-LIO plots and summaries to the shared timestamp interval.")
    p.add_argument("--no-map", action="store_true", help="Disable map/basemap plot.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    include_gps = args.gps_csv is not None
    gps = None

    if args.anchor_mode in {"gps_first", "gps_manual"} and not include_gps:
        raise ValueError("--anchor-mode gps_first/gps_manual require --gps-csv. Use --anchor-mode manual for odometry-only comparison.")

    if args.anchor_mode == "manual":
        if args.anchor_lat is None or args.anchor_lon is None:
            raise ValueError("--anchor-mode manual requires --anchor-lat and --anchor-lon")
        anchor_abs_xy, epsg, anchor_info = choose_manual_anchor(args.anchor_lat, args.anchor_lon, args.epsg)
    else:
        gps, epsg = load_gps(
            Path(args.gps_csv),
            gps_time_col=args.gps_time_col,
            gps_max_speed_mps=args.gps_max_speed_mps,
            epsg=args.epsg,
        )
        anchor_abs_xy, anchor_info = choose_anchor_from_gps(
            gps,
            mode=args.anchor_mode,
            manual_lat=args.anchor_lat,
            manual_lon=args.anchor_lon,
            epsg=epsg,
        )

    radar = load_odom_csv(
        Path(args.radar_csv),
        args.radar_time_col,
        args.radar_x_col,
        args.radar_y_col,
        args.radar_yaw_col,
    )
    lidar = load_odom_csv(
        Path(args.lidar_csv),
        args.lidar_time_col,
        args.lidar_x_col,
        args.lidar_y_col,
        args.lidar_yaw_col,
    )
    fastlio = None
    if args.fastlio_csv is not None:
        fastlio = load_odom_csv(
            Path(args.fastlio_csv),
            args.fastlio_time_col,
            args.fastlio_x_col,
            args.fastlio_y_col,
            args.fastlio_yaw_col,
        )
        fastlio["t_s"] = fastlio["t_s"] + float(args.fastlio_time_offset_s)

    radar_res = transform_odom_to_enu_abs(
        radar,
        anchor_abs_xy=anchor_abs_xy,
        heading_deg=args.initial_heading_deg,
        sensor_rot_deg=args.radar_rot_deg,
        swap_xy=args.radar_swap_xy,
        mirror_x=args.radar_mirror_x,
        mirror_y=args.radar_mirror_y,
    )
    lidar_res = transform_odom_to_enu_abs(
        lidar,
        anchor_abs_xy=anchor_abs_xy,
        heading_deg=args.initial_heading_deg,
        sensor_rot_deg=args.lidar_rot_deg,
        swap_xy=args.lidar_swap_xy,
        mirror_x=args.lidar_mirror_x,
        mirror_y=args.lidar_mirror_y,
    )
    fastlio_res = None
    if fastlio is not None:
        fastlio_res = transform_odom_to_enu_abs(
            fastlio,
            anchor_abs_xy=anchor_abs_xy,
            heading_deg=args.initial_heading_deg,
            sensor_rot_deg=args.fastlio_rot_deg,
            swap_xy=args.fastlio_swap_xy,
            mirror_x=args.fastlio_mirror_x,
            mirror_y=args.fastlio_mirror_y,
        )

    radar_out = radar_res["df"]
    lidar_out = lidar_res["df"]
    fastlio_out = fastlio_res["df"] if fastlio_res is not None else None

    radar_lat, radar_lon = projected_xy_to_latlon(radar_out["x_anchor_abs_m"].values, radar_out["y_anchor_abs_m"].values, epsg)
    lidar_lat, lidar_lon = projected_xy_to_latlon(lidar_out["x_anchor_abs_m"].values, lidar_out["y_anchor_abs_m"].values, epsg)
    radar_out["lat_anchor"] = radar_lat
    radar_out["lon_anchor"] = radar_lon
    lidar_out["lat_anchor"] = lidar_lat
    lidar_out["lon_anchor"] = lidar_lon

    if fastlio_out is not None:
        fastlio_lat, fastlio_lon = projected_xy_to_latlon(
            fastlio_out["x_anchor_abs_m"].values,
            fastlio_out["y_anchor_abs_m"].values,
            epsg,
        )
        fastlio_out["lat_anchor"] = fastlio_lat
        fastlio_out["lon_anchor"] = fastlio_lon

    radar_out.to_csv(out_dir / "radar_trajectory_anchor_enu.csv", index=False)
    lidar_out.to_csv(out_dir / "lidar_trajectory_anchor_enu.csv", index=False)
    if fastlio_out is not None:
        fastlio_out.to_csv(out_dir / "fastlio_trajectory_anchor_enu.csv", index=False)

    if include_gps and gps is not None:
        gps.to_csv(out_dir / "gps_projected.csv", index=False)

    common_time_info = None
    if args.plot_common_time:
        gps_plot, radar_plot, lidar_plot, fastlio_plot, common_time_info = crop_to_common_time(
            gps=gps,
            radar_out=radar_out,
            lidar_out=lidar_out,
            include_gps=include_gps,
            fastlio_out=fastlio_out,
        )
        radar_plot.to_csv(out_dir / "radar_trajectory_anchor_enu_common_time.csv", index=False)
        lidar_plot.to_csv(out_dir / "lidar_trajectory_anchor_enu_common_time.csv", index=False)
        if fastlio_plot is not None:
            fastlio_plot.to_csv(out_dir / "fastlio_trajectory_anchor_enu_common_time.csv", index=False)
        if include_gps and gps_plot is not None:
            gps_plot.to_csv(out_dir / "gps_projected_common_time.csv", index=False)
    else:
        gps_plot = gps
        radar_plot = radar_out
        lidar_plot = lidar_out
        fastlio_plot = fastlio_out

    radar_vs_gps = evaluate_vs_gps(radar_plot, gps_plot) if include_gps and gps_plot is not None else None
    lidar_vs_gps = evaluate_vs_gps(lidar_plot, gps_plot) if include_gps and gps_plot is not None else None
    fastlio_vs_gps = evaluate_vs_gps(fastlio_plot, gps_plot) if (fastlio_plot is not None and include_gps and gps_plot is not None) else None
    radar_vs_lidar = evaluate_radar_lidar_temporal(radar_plot, lidar_plot)

    title = "Radar + LiDAR anchored ENU comparison"
    if fastlio_plot is not None:
        title = "Radar + LiDAR + FAST-LIO anchored ENU comparison"
    if args.plot_common_time:
        title += " | common time"
    if include_gps:
        title += " + GPS"

    add_equal_xy_plot(
        gps=gps_plot,
        radar_out=radar_plot,
        lidar_out=lidar_plot,
        out_dir=out_dir,
        title=title,
        include_gps=include_gps,
        fastlio_out=fastlio_plot,
    )
    add_time_series_plot(
        gps=gps_plot,
        radar_out=radar_plot,
        lidar_out=lidar_plot,
        out_dir=out_dir,
        include_gps=include_gps,
        fastlio_out=fastlio_plot,
    )
    if not args.no_map:
        add_map_plot(
            gps=gps_plot,
            radar_out=radar_plot,
            lidar_out=lidar_plot,
            epsg=epsg,
            out_dir=out_dir,
            pad_frac=args.map_zoom_pad_frac,
            include_gps=include_gps,
            fastlio_out=fastlio_plot,
        )

    summary = {
        "epsg": int(epsg),
        "plot_frame": {
            "convention": "projected ENU-like frame",
            "x": "east",
            "y": "north",
            "initial_heading_deg": float(args.initial_heading_deg),
            "heading_meaning": "rotation from common local odometry frame to ENU plot frame; positive CCW",
        },
        "anchor": anchor_info,
        "include_gps": bool(include_gps),
        "radar": {
            "csv": str(args.radar_csv),
            "swap_xy": bool(args.radar_swap_xy),
            "mirror_x": bool(args.radar_mirror_x),
            "mirror_y": bool(args.radar_mirror_y),
            "sensor_rot_deg": float(args.radar_rot_deg),
            "path_length_m_full": float(radar_res["path_length_common_m"]),
            "path_length_m_plotted": float(path_length(radar_plot[["x_common_m", "y_common_m"]].values)),
            "vs_gps": radar_vs_gps,
        },
        "lidar": {
            "csv": str(args.lidar_csv),
            "swap_xy": bool(args.lidar_swap_xy),
            "mirror_x": bool(args.lidar_mirror_x),
            "mirror_y": bool(args.lidar_mirror_y),
            "sensor_rot_deg": float(args.lidar_rot_deg),
            "path_length_m_full": float(lidar_res["path_length_common_m"]),
            "path_length_m_plotted": float(path_length(lidar_plot[["x_common_m", "y_common_m"]].values)),
            "vs_gps": lidar_vs_gps,
        },
        "fastlio": None if fastlio_out is None else {
            "csv": str(args.fastlio_csv),
            "time_offset_s": float(args.fastlio_time_offset_s),
            "swap_xy": bool(args.fastlio_swap_xy),
            "mirror_x": bool(args.fastlio_mirror_x),
            "mirror_y": bool(args.fastlio_mirror_y),
            "sensor_rot_deg": float(args.fastlio_rot_deg),
            "path_length_m_full": float(fastlio_res["path_length_common_m"]),
            "path_length_m_plotted": float(path_length(fastlio_plot[["x_common_m", "y_common_m"]].values)) if fastlio_plot is not None else None,
            "vs_gps": fastlio_vs_gps,
        },
        "radar_vs_lidar_temporal": radar_vs_lidar,
        "plot_common_time": bool(args.plot_common_time),
        "common_time": common_time_info,
    }

    if include_gps and gps is not None:
        summary["gps"] = {
            "csv": str(args.gps_csv),
            "path_length_m_full": path_length(gps[["x_abs_m", "y_abs_m"]].values),
            "path_length_m_plotted": path_length(gps_plot[["x_abs_m", "y_abs_m"]].values) if gps_plot is not None else None,
            "filter_max_speed_mps": float(args.gps_max_speed_mps),
            "n_points_after_filter": int(len(gps)),
        }

    (out_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[OK] Wrote:")
    names = [
        "radar_trajectory_anchor_enu.csv",
        "lidar_trajectory_anchor_enu.csv",
        "comparison_summary.json",
        "trajectory_xy_anchor_compare.png",
        "trajectory_time_series_anchor_compare.png",
    ]
    if fastlio_out is not None:
        names.insert(2, "fastlio_trajectory_anchor_enu.csv")
    for name in names:
        print("   ", out_dir / name)
    if include_gps:
        print("   ", out_dir / "gps_projected.csv")
    if args.plot_common_time:
        print("   ", out_dir / "radar_trajectory_anchor_enu_common_time.csv")
        print("   ", out_dir / "lidar_trajectory_anchor_enu_common_time.csv")
        if fastlio_plot is not None:
            print("   ", out_dir / "fastlio_trajectory_anchor_enu_common_time.csv")
        if include_gps:
            print("   ", out_dir / "gps_projected_common_time.csv")
    if not args.no_map:
        print("   ", out_dir / "trajectory_map_anchor_compare.png")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
