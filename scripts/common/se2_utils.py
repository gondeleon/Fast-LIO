#!/usr/bin/env python3
"""Small SE(2) helpers used by offline BEV/radar/LiDAR visualisation scripts."""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def wrap_angle_rad(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) to [-pi, pi)."""
    return (np.asarray(angle) + math.pi) % (2.0 * math.pi) - math.pi


def wrap_angle_deg(angle: np.ndarray | float) -> np.ndarray | float:
    """Wrap angle(s) to [-180, 180)."""
    return (np.asarray(angle) + 180.0) % 360.0 - 180.0


def rot2d(yaw_rad: float) -> np.ndarray:
    """Return a 2x2 active rotation matrix for standard ENU-style yaw, CCW positive."""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def pose2_to_T(x_m: float, y_m: float, yaw_rad: float) -> np.ndarray:
    """Build a homogeneous 4x4 transform from a planar pose.

    The returned transform maps points from the local/body/sensor frame into the
    parent/map frame when x_m, y_m, yaw_rad represent the pose of the local frame
    in that parent/map frame.
    """
    T = np.eye(4, dtype=np.float64)
    T[:2, :2] = rot2d(yaw_rad)
    T[0, 3] = float(x_m)
    T[1, 3] = float(y_m)
    return T


def transform_points(T: np.ndarray, points_xy_or_xyz: np.ndarray) -> np.ndarray:
    """Apply a 4x4 transform to Nx2 or Nx3 points; returns Nx3."""
    pts = np.asarray(points_xy_or_xyz, dtype=np.float64)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3):
        raise ValueError(f"Expected Nx2 or Nx3 points, got {pts.shape}")
    if pts.shape[1] == 2:
        pts = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts), dtype=np.float64)])
    P = np.ones((4, len(pts)), dtype=np.float64)
    P[:3, :] = pts[:, :3].T
    Q = np.asarray(T, dtype=np.float64) @ P
    return Q[:3, :].T


def compose_T(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Compose homogeneous transforms."""
    return np.asarray(A, dtype=np.float64) @ np.asarray(B, dtype=np.float64)


def invert_T(T: np.ndarray) -> np.ndarray:
    """Invert a rigid homogeneous transform."""
    T = np.asarray(T, dtype=np.float64)
    R = T[:3, :3]
    t = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out
