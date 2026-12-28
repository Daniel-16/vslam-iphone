"""Closed-form Sim(3) alignment (Umeyama) and RANSAC wrapper."""

from __future__ import annotations

import numpy as np

from .sim3 import Sim3


def umeyama(src: np.ndarray, dst: np.ndarray) -> Sim3:
    """Find Sim3 mapping src -> dst least squares (allows scale)."""
    X = np.asarray(src, dtype=float).reshape(-1, 3)
    Y = np.asarray(dst, dtype=float).reshape(-1, 3)
    if X.shape[0] < 3 or X.shape != Y.shape:
        raise ValueError("umeyama requires >= 3 matched 3D points")
    n = X.shape[0]
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y
    # H = sum x_i y_i^T (3x3)
    H = Xc.T @ Yc / n
    U, D, Vt = np.linalg.svd(H)
    V = Vt.T
    S = np.eye(3)
    if np.linalg.det(V @ U.T) < 0:
        S[2, 2] = -1.0
    R = V @ S @ U.T
    var_x = float(np.sum(Xc * Xc) / n)
    if var_x < 1e-12:
        raise ValueError("degenerate source points for umeyama")
    scale = float(np.sum(D * np.diag(S)) / var_x)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("non-positive scale from umeyama")
    t = mu_y - scale * (R @ mu_x)
    return Sim3.from_rt(scale, R, t)


def umeyama_ransac(
    src: np.ndarray,
    dst: np.ndarray,
    threshold: float,
    max_iters: int = 300,
    min_inliers: int = 3,
    seed: int = 0,
) -> tuple[Sim3 | None, np.ndarray]:
    """RANSAC Umeyama. Returns (Sim3 mapping src->dst, inlier mask)."""
    X = np.asarray(src, dtype=float).reshape(-1, 3)
    Y = np.asarray(dst, dtype=float).reshape(-1, 3)
    n = X.shape[0]
    mask = np.zeros(n, dtype=bool)
    if n < 3 or X.shape != Y.shape:
        return None, mask
    rng = np.random.default_rng(seed)
    best_count = 0
    best_err = float("inf")
    best_inliers = mask
    if threshold <= 0 or not np.isfinite(threshold):
        threshold = 1e-6
    for _ in range(max_iters):
        idx = rng.choice(n, size=3, replace=False)
        a, b, c = X[idx]
        area = np.linalg.norm(np.cross(b - a, c - a))
        if area < 1e-9:
            continue
        try:
            S = umeyama(X[idx], Y[idx])
        except ValueError:
            continue
        if not (0.05 < S.s < 50.0) or not np.isfinite(S.t).all():
            continue
        err = np.linalg.norm(S.apply(X) - Y, axis=1)
        inl = err <= threshold
        count = int(inl.sum())
        mean_err = float(err[inl].mean()) if count else float("inf")
        if count > best_count or (count == best_count and mean_err < best_err):
            best_count = count
            best_err = mean_err
            best_inliers = inl
        if best_count >= max(min_inliers, int(0.8 * n)):
            break
    if best_count < min_inliers:
        return None, mask
    try:
        S_refit = umeyama(X[best_inliers], Y[best_inliers])
    except ValueError:
        return None, mask
    # Recompute inliers with refit for consistency
    err = np.linalg.norm(S_refit.apply(X) - Y, axis=1)
    mask = err <= threshold
    if int(mask.sum()) < min_inliers:
        return None, mask
    return S_refit, mask
