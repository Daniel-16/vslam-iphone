"""SE(3) helpers.

Convention used everywhere in this project:
    T_wc maps camera coordinates to world coordinates:
        X_w = R_wc @ X_c + t_wc
    Camera center in world = t_wc.
    World-to-camera transform = inverse(T_wc): X_c = R_wc.T @ (X_w - t_wc).
    Camera axes follow OpenCV: X right, Y down, Z forward.
"""

from __future__ import annotations

import cv2
import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def so3_exp(w: np.ndarray) -> np.ndarray:
    rvec = np.asarray(w, dtype=np.float64).reshape(3, 1)
    R, _ = cv2.Rodrigues(rvec)
    return np.asarray(R, dtype=float)


def so3_log(R: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(np.asarray(R, dtype=np.float64))
    return np.asarray(rvec, dtype=float).reshape(3)


def pose_from_rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def pose_inverse(T: np.ndarray) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    return pose_from_rt(R.T, -R.T @ t)


def camera_center(T_wc: np.ndarray) -> np.ndarray:
    return np.asarray(T_wc, dtype=float)[:3, 3].copy()


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    T = np.asarray(T, dtype=float)
    return pts @ T[:3, :3].T + T[:3, 3]


def world_to_camera(T_wc: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    T = np.asarray(T_wc, dtype=float)
    return (pts - T[:3, 3]) @ T[:3, :3]


def relative_pose(T_i: np.ndarray, T_j: np.ndarray) -> np.ndarray:
    """T_i^{-1} @ T_j (maps camera-j coords into camera-i coords)."""
    return pose_inverse(T_i) @ T_j


def rotation_angle_deg(R: np.ndarray) -> float:
    trace = float(np.clip((np.trace(np.asarray(R, dtype=float)) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(trace)))


def translation_norm(T_a: np.ndarray, T_b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(T_b)[:3, 3] - np.asarray(T_a)[:3, 3]))
