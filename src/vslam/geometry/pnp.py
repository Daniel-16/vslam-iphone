"""PnP pose estimation (OpenCV RANSAC + LM refinement)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .se3 import pose_from_rt, pose_inverse
from .triangulation import project_points


@dataclass
class PnPResult:
    T_wc: np.ndarray
    inlier_mask: np.ndarray
    inlier_count: int
    rms_px: float


def solve_pnp(
    object_points: np.ndarray,
    image_points: np.ndarray,
    K: np.ndarray,
    reproj_threshold: float = 3.0,
    iterations: int = 200,
    confidence: float = 0.999,
    min_inliers: int = 8,
    seed: int = 0,
) -> PnPResult | None:
    """Estimate T_wc from 3D world points and 2D pixels (rectified frames)."""
    obj = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    n = obj.shape[0]
    if n != img.shape[0] or n < 4 or not np.isfinite(obj).all() or not np.isfinite(img).all():
        return None
    cv2.setRNGSeed(int(seed))
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            obj,
            img,
            K,
            None,
            iterationsCount=int(iterations),
            reprojectionError=float(reproj_threshold),
            confidence=float(confidence),
            flags=cv2.SOLVEPNP_EPNP,
        )
    except cv2.error:
        return None
    if not ok or inliers is None:
        return None
    idx = np.asarray(inliers, dtype=int).ravel()
    if idx.size < max(4, min_inliers) or idx.size > n:
        return None
    idx = idx[(idx >= 0) & (idx < n)]
    obj_in = obj[idx]
    img_in = img[idx]
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1).copy()
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1).copy()
    try:
        rvec, tvec = cv2.solvePnPRefineLM(
            obj_in,
            img_in,
            K,
            None,
            rvec,
            tvec,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 50, 1e-6),
        )
    except cv2.error:
        pass
    R_cw, _ = cv2.Rodrigues(rvec)
    if not np.isfinite(R_cw).all() or not np.isfinite(tvec).all():
        return None
    T_cw = pose_from_rt(R_cw, np.asarray(tvec).reshape(3))
    T_wc = pose_inverse(T_cw)
    if not np.isfinite(T_wc).all():
        return None
    # Recompute inliers and RMS from refined pose using threshold with small margin.
    uv, depth = project_points(K, T_wc, obj)
    err = np.linalg.norm(uv - img, axis=1)
    mask = np.isfinite(err) & (err <= reproj_threshold * 1.25) & (depth > 0)
    if int(mask.sum()) < max(4, min_inliers):
        return None
    rms = float(np.sqrt(np.mean(err[mask] ** 2)))
    return PnPResult(T_wc=T_wc, inlier_mask=mask, inlier_count=int(mask.sum()), rms_px=rms)
