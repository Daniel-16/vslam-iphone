"""Triangulation, projection, and two-view initialization."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .se3 import pose_from_rt, pose_inverse, world_to_camera


def project_points(
    K: np.ndarray, T_wc: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points into camera. Returns (uv Nx2, depth N)."""
    K = np.asarray(K, dtype=float).reshape(3, 3)
    pts_c = world_to_camera(T_wc, points)
    depth = pts_c[:, 2]
    z = np.where(np.abs(depth) > 1e-12, depth, np.nan)
    uv = np.empty((pts_c.shape[0], 2), dtype=float)
    uv[:, 0] = K[0, 0] * pts_c[:, 0] / z + K[0, 2]
    uv[:, 1] = K[1, 1] * pts_c[:, 1] / z + K[1, 2]
    return uv, depth


def triangulate_points(
    T_wc1: np.ndarray,
    T_wc2: np.ndarray,
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triangulate pixel correspondences (rectified frames).

    Returns (points_world Nx3, valid mask, reprojection error px).
    """
    p1 = np.asarray(pts1, dtype=float).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=float).reshape(-1, 2)
    n = p1.shape[0]
    K = np.asarray(K, dtype=float).reshape(3, 3)
    if n == 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=bool), np.zeros(0)
    P1 = K @ pose_inverse(T_wc1)[:3, :]
    P2 = K @ pose_inverse(T_wc2)[:3, :]
    X_h = cv2.triangulatePoints(P1, P2, p1.T.astype(float), p2.T.astype(float))
    w = X_h[3, :]
    good_w = np.abs(w) > 1e-12
    pts = np.full((n, 3), np.nan, dtype=float)
    pts[good_w] = (X_h[:3, good_w] / w[good_w]).T
    valid = good_w & np.isfinite(pts).all(axis=1)
    z1 = np.full(n, np.nan)
    z2 = np.full(n, np.nan)
    c1 = world_to_camera(T_wc1, np.where(valid[:, None], pts, 0.0))
    c2 = world_to_camera(T_wc2, np.where(valid[:, None], pts, 0.0))
    z1[:] = c1[:, 2]
    z2[:] = c2[:, 2]
    valid &= (z1 > 1e-6) & (z2 > 1e-6)
    reproj = np.full(n, np.inf)
    if valid.any():
        u1, _ = project_points(K, T_wc1, pts[valid])
        u2, _ = project_points(K, T_wc2, pts[valid])
        e1 = np.linalg.norm(u1 - p1[valid], axis=1)
        e2 = np.linalg.norm(u2 - p2[valid], axis=1)
        reproj[valid] = np.maximum(e1, e2)
    valid &= np.isfinite(reproj)
    return pts, valid, reproj


def parallax_angles_deg(T_wc1: np.ndarray, T_wc2: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Angle in degrees between rays from the two camera centers to each point."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    c1 = np.asarray(T_wc1, dtype=float)[:3, 3]
    c2 = np.asarray(T_wc2, dtype=float)[:3, 3]
    v1 = pts - c1
    v2 = pts - c2
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    denom = np.where((n1 > 1e-12) & (n2 > 1e-12), n1 * n2, np.nan)
    cosang = np.sum(v1 * v2, axis=1) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))


def get_parallax_angle_deg(T_wc1: np.ndarray, T_wc2: np.ndarray, point: np.ndarray) -> float:
    return float(parallax_angles_deg(T_wc1, T_wc2, np.asarray(point).reshape(1, 3))[0])


@dataclass
class InitializationResult:
    T_wc1: np.ndarray
    T_wc2: np.ndarray
    points_world: np.ndarray
    pts1: np.ndarray
    pts2: np.ndarray
    index_pairs: np.ndarray  # indices into the input correspondence arrays
    parallax_deg: np.ndarray
    reproj_px: np.ndarray


def initialize_two_view(
    pts1: np.ndarray,
    pts2: np.ndarray,
    K: np.ndarray,
    min_points: int = 60,
    min_parallax_deg: float = 1.5,
    max_reproj_px: float = 3.0,
    essential_threshold_px: float = 1.5,
    max_homography_inlier_ratio: float = 0.88,
    seed: int = 0,
) -> InitializationResult | None:
    """Two-view monocular initialization from KLT correspondences.

    First camera pose is identity; second baseline length is normalized to 1.
    Returns None when geometry is degenerate (pure rotation, low parallax, ...).
    """
    p1 = np.asarray(pts1, dtype=np.float64).reshape(-1, 2)
    p2 = np.asarray(pts2, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if p1.shape[0] != p2.shape[0] or p1.shape[0] < 8:
        return None
    cv2.setRNGSeed(int(seed))
    # Pure rotation and planar scenes are explained by a single homography. If
    # almost all correspondences fit a homography, two-view parallax is
    # degenerate and a triangulated map would be fictitious.
    if 0.0 < max_homography_inlier_ratio <= 1.0 and p1.shape[0] >= 8:
        try:
            H, hmask = cv2.findHomography(
                p1,
                p2,
                cv2.RANSAC,
                ransacReprojThreshold=max(2.0, float(essential_threshold_px) * 1.5),
            )
        except cv2.error:
            H, hmask = None, None
        if H is not None and hmask is not None:
            hratio = float(hmask.ravel().astype(bool).mean())
            if hratio >= float(max_homography_inlier_ratio):
                return None
    E, inlier_mask = cv2.findEssentialMat(
        p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=essential_threshold_px
    )
    if E is None or E.shape != (3, 3):
        return None
    if inlier_mask is not None:
        mask = inlier_mask.ravel().astype(bool)
        if int(mask.sum()) < 5:
            return None
        p1e = p1[mask]
        p2e = p2[mask]
        orig_idx = np.flatnonzero(mask)
    else:
        p1e, p2e = p1, p2
        orig_idx = np.arange(p1.shape[0])
    try:
        n_in, R, t, pose_mask = cv2.recoverPose(E, p1e, p2e, K)
    except cv2.error:
        return None
    if n_in < 5 or not np.isfinite(R).all() or not np.isfinite(t).all():
        return None
    t = np.asarray(t, dtype=float).reshape(3)
    tn = float(np.linalg.norm(t))
    if tn < 1e-12:
        return None
    t = t / tn
    T_wc1 = np.eye(4, dtype=float)
    # recoverPose returns X_cam2 = R @ X_cam1 + t
    T_wc2 = pose_from_rt(R.T, -R.T @ t)
    points, valid, reproj = triangulate_points(T_wc1, T_wc2, p1e, p2e, K)
    if not valid.any():
        return None
    parallax = parallax_angles_deg(T_wc1, T_wc2, np.where(valid[:, None], points, 0.0))
    valid &= np.isfinite(parallax) & (parallax >= min_parallax_deg) & (reproj <= max_reproj_px)
    # Also keep points that recoverPose accepted
    if pose_mask is not None:
        valid &= pose_mask.ravel().astype(bool)
    count = int(valid.sum())
    if count < min_points:
        return None
    keep = np.flatnonzero(valid)
    return InitializationResult(
        T_wc1=T_wc1,
        T_wc2=T_wc2,
        points_world=points[keep],
        pts1=p1e[keep],
        pts2=p2e[keep],
        index_pairs=orig_idx[keep],
        parallax_deg=parallax[keep],
        reproj_px=reproj[keep],
    )
