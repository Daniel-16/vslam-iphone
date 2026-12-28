"""Feature detection, KLT tracking, ORB descriptors, and hashed BoW words."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FeatureTrack:
    pt: np.ndarray
    point_id: int | None = None
    anchor_kf: int | None = None
    anchor_pt: np.ndarray | None = None

    def copy(self) -> FeatureTrack:
        return FeatureTrack(
            pt=np.asarray(self.pt, dtype=float).reshape(2).copy(),
            point_id=self.point_id,
            anchor_kf=self.anchor_kf,
            anchor_pt=None
            if self.anchor_pt is None
            else np.asarray(self.anchor_pt, dtype=float).reshape(2).copy(),
        )


def detect_corners(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    max_features: int,
    quality: float = 0.01,
    min_distance: float = 8.0,
    existing_pts: np.ndarray | None = None,
    existing_min_dist: float | None = None,
) -> np.ndarray:
    """Detect Shi-Tomasi corners with optional mask, returning Nx2 float64."""
    if max_features <= 0:
        return np.zeros((0, 2), dtype=float)
    mask = np.asarray(valid_mask, dtype=np.uint8).copy()
    if mask.ndim == 2 and mask.max() > 1:
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
    elif mask.ndim == 2:
        mask = (mask * 255).astype(np.uint8)
    if existing_pts is not None and len(existing_pts) > 0:
        r = max(1, int(round(existing_min_dist or min_distance)))
        for x, y in np.asarray(existing_pts, dtype=float).reshape(-1, 2):
            cv2.circle(mask, (int(round(x)), int(round(y))), r, 0, thickness=-1)
    if int(np.count_nonzero(mask)) == 0:
        return np.zeros((0, 2), dtype=float)
    try:
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=int(max_features),
            qualityLevel=float(quality),
            minDistance=float(min_distance),
            mask=mask,
            blockSize=7,
            useHarrisDetector=False,
        )
    except cv2.error:
        return np.zeros((0, 2), dtype=float)
    if corners is None:
        return np.zeros((0, 2), dtype=float)
    return np.asarray(corners, dtype=float).reshape(-1, 2)


def track_klt(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_pts: np.ndarray,
    window: int = 21,
    max_level: int = 3,
    fb_threshold: float = 1.0,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Track points with pyramidal Lucas-Kanade + forward-backward check.

    Returns (curr_pts Nx2 float64, good_mask bool N).
    """
    pts0 = np.asarray(prev_pts, dtype=np.float32).reshape(-1, 2)
    n = pts0.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=float), np.zeros(0, dtype=bool)
    h, w = curr_gray.shape[:2]
    good = np.zeros(n, dtype=bool)
    out = np.full((n, 2), np.nan, dtype=float)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    try:
        p1, st1, _err1 = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts0,
            None,
            winSize=(int(window), int(window)),
            maxLevel=int(max_level),
            criteria=criteria,
        )
        if p1 is None or st1 is None:
            return out, good
        p1 = np.asarray(p1, dtype=np.float32).reshape(-1, 2)
        st1 = np.asarray(st1, dtype=np.uint8).reshape(-1).astype(bool)
        p0r, st2, _err2 = cv2.calcOpticalFlowPyrLK(
            curr_gray,
            prev_gray,
            p1,
            None,
            winSize=(int(window), int(window)),
            maxLevel=int(max_level),
            criteria=criteria,
        )
        if p0r is None or st2 is None:
            return out, good
        p0r = np.asarray(p0r, dtype=np.float32).reshape(-1, 2)
        st2 = np.asarray(st2, dtype=np.uint8).reshape(-1).astype(bool)
    except cv2.error:
        return out, good
    fb = np.linalg.norm(p0r - pts0, axis=1)
    finite = np.isfinite(p1).all(axis=1)
    inside = (p1[:, 0] >= 0) & (p1[:, 0] <= w - 1) & (p1[:, 1] >= 0) & (p1[:, 1] <= h - 1)
    good = st1 & st2 & finite & inside & (fb <= float(fb_threshold))
    if valid_mask is not None:
        xi = np.clip(np.rint(np.where(np.isfinite(p1[:, 0]), p1[:, 0], 0)).astype(int), 0, w - 1)
        yi = np.clip(np.rint(np.where(np.isfinite(p1[:, 1]), p1[:, 1], 0)).astype(int), 0, h - 1)
        good &= valid_mask[yi, xi] > 0
    out[good] = p1[good].astype(float)
    return out, good


def detect_and_compute_orb(
    gray: np.ndarray,
    valid_mask: np.ndarray,
    nfeatures: int = 600,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ORB keypoint coords Nx2 and descriptors Nx32 uint8."""
    mask = np.asarray(valid_mask, dtype=np.uint8)
    mask = np.where(mask > 1, mask, mask * 255).astype(np.uint8)
    orb = cv2.ORB_create(
        nfeatures=int(nfeatures),
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=19,
        fastThreshold=20,
    )
    try:
        kps, desc = orb.detectAndCompute(gray, mask if mask.any() else None)
    except cv2.error:
        return np.zeros((0, 2), dtype=float), np.zeros((0, 32), dtype=np.uint8)
    if not kps or desc is None or len(kps) == 0:
        return np.zeros((0, 2), dtype=float), np.zeros((0, 32), dtype=np.uint8)
    pts = np.asarray([kp.pt for kp in kps], dtype=float).reshape(-1, 2)
    desc = np.asarray(desc, dtype=np.uint8)
    if desc.ndim != 2 or desc.shape[1] != 32:
        desc = desc.reshape(-1, 32)
    return pts, desc


def associate_keypoints_to_points(
    kp_pts: np.ndarray, observations: dict[int, np.ndarray], max_dist: float = 4.0
) -> np.ndarray:
    """Assign each ORB keypoint the nearest observed map point id (or -1)."""
    kp = np.asarray(kp_pts, dtype=float).reshape(-1, 2)
    ids = np.full(kp.shape[0], -1, dtype=int)
    if kp.shape[0] == 0 or not observations:
        return ids
    obs_ids = list(observations.keys())
    obs_pts = np.stack([observations[pid] for pid in obs_ids], axis=0)
    # Nk x No distances
    diff = kp[:, None, :] - obs_pts[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    nearest_obs = np.argmin(dist, axis=1)
    nearest_dist = dist[np.arange(kp.shape[0]), nearest_obs]
    cand = nearest_dist <= max_dist
    # Resolve collisions: keep closest kp per observation
    by_obs: dict[int, list[tuple[float, int]]] = {}
    for ki in np.flatnonzero(cand):
        oi = int(nearest_obs[ki])
        by_obs.setdefault(oi, []).append((float(nearest_dist[ki]), int(ki)))
    for oi, items in by_obs.items():
        items.sort(key=lambda t: t[0])
        ids[items[0][1]] = obs_ids[oi]
    return ids


def match_orb(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio: float = 0.75,
    max_distance: float = 64.0,
) -> np.ndarray:
    """Ratio-test ORB matching. Returns Mx2 int array of (idx1, idx2)."""
    d1 = np.asarray(desc1, dtype=np.uint8)
    d2 = np.asarray(desc2, dtype=np.uint8)
    if d1.size == 0 or d2.size == 0:
        return np.zeros((0, 2), dtype=int)
    d1 = d1.reshape(-1, 32)
    d2 = d2.reshape(-1, 32)
    if d1.shape[0] < 1 or d2.shape[0] < 2:
        return np.zeros((0, 2), dtype=int)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    try:
        knn = matcher.knnMatch(d1, d2, k=2)
    except cv2.error:
        return np.zeros((0, 2), dtype=int)
    pairs: list[tuple[int, int]] = []
    for m in knn:
        if len(m) < 2:
            continue
        best, second = m[0], m[1]
        if best.distance <= max_distance and best.distance <= ratio * second.distance:
            pairs.append((int(best.queryIdx), int(best.trainIdx)))
    if not pairs:
        return np.zeros((0, 2), dtype=int)
    return np.unique(np.asarray(pairs, dtype=int), axis=0)


# --- Hashed bag-of-words for place recognition ---
_NUM_BANDS = 8
_BITS_PER_BAND = 16
_BIT_POS = (
    np.linspace(0, 255, _NUM_BANDS * _BITS_PER_BAND)
    .astype(np.int64)
    .reshape(_NUM_BANDS, _BITS_PER_BAND)
)
_WEIGHTS = (1 << np.arange(_BITS_PER_BAND, dtype=np.int64)).reshape(1, _BITS_PER_BAND)


def hash_bow_words(descriptors: np.ndarray) -> np.ndarray:
    """Convert ORB descriptors (Nx32 uint8) to sorted unique integer word IDs."""
    desc = np.asarray(descriptors, dtype=np.uint8)
    if desc.size == 0:
        return np.zeros((0,), dtype=np.int64)
    desc = desc.reshape(-1, 32)
    bits = np.unpackbits(desc, axis=1)  # N x 256
    band_bits = bits[:, _BIT_POS]  # N x bands x bits
    words = np.sum(band_bits.astype(np.int64) * _WEIGHTS[None, :, :], axis=2)  # N x bands
    offsets = (np.arange(_NUM_BANDS, dtype=np.int64) << _BITS_PER_BAND)[None, :]
    ids = (words + offsets).reshape(-1)
    return np.unique(ids)
