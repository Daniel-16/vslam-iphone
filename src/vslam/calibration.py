"""Checkerboard camera calibration and profile generation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraModel
from .io.video import VideoSource


@dataclass
class CalibrationResult:
    camera: CameraModel
    rms_px: float
    num_views: int
    per_view_rms: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    rejected_views: int = 0


def parse_pattern(pattern: str) -> tuple[int, int]:
    text = str(pattern).lower().replace(" ", "")
    for sep in ("x", ","):
        if sep in text:
            parts = text.split(sep)
            if len(parts) == 2:
                cols, rows = int(parts[0]), int(parts[1])
                if cols < 3 or rows < 3:
                    raise ValueError("checkerboard pattern must have at least 3x3 inner corners")
                return cols, rows
    raise ValueError("pattern must look like '9x6' (inner corners columns x rows)")


def build_object_grid(cols: int, rows: int, square_size: float) -> np.ndarray:
    objp = np.zeros((cols * rows, 3), dtype=np.float64)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp[:, :2] = grid.astype(np.float64) * float(square_size)
    return objp


def detect_checkerboard(gray: np.ndarray, cols: int, rows: int) -> np.ndarray | None:
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    pattern = (cols, rows)
    corners = None
    try:
        flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags=flags)
    except cv2.error:
        found = False
    if not found or corners is None:
        try:
            found, corners = cv2.findChessboardCorners(
                gray,
                pattern,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH
                | cv2.CALIB_CB_NORMALIZE_IMAGE
                | cv2.CALIB_CB_FAST_CHECK,
            )
        except cv2.error:
            found = False
    if not found or corners is None:
        return None
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    # Sub-pixel refinement for the classic detector (SB is already sub-pixel)
    if len(corners) == cols * rows:
        try:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3)
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)
        except cv2.error:
            pass
    return corners.reshape(-1, 2).astype(np.float64)


def _view_errors(
    objpoints: list[np.ndarray],
    imgpoints: list[np.ndarray],
    K: np.ndarray,
    dist: np.ndarray,
    rvecs: list[np.ndarray],
    tvecs: list[np.ndarray],
) -> list[float]:
    errs: list[float] = []
    for obj, img, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs, strict=False):
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        diff = proj.reshape(-1, 2) - img.reshape(-1, 2)
        errs.append(float(np.sqrt(np.mean(np.sum(diff * diff, axis=1)))))
    return errs


def solve_calibration(
    objpoints: list[np.ndarray],
    imgpoints: list[np.ndarray],
    image_size: tuple[int, int],
    name: str = "camera",
    min_views: int = 12,
    max_rms_warn_px: float = 1.5,
) -> CalibrationResult:
    if len(objpoints) != len(imgpoints):
        raise ValueError("objpoints/imgpoints count mismatch")
    if len(objpoints) < 3:
        raise ValueError(f"need at least 3 calibration views, got {len(objpoints)}")
    width, height = int(image_size[0]), int(image_size[1])
    active_obj = [np.asarray(o, dtype=np.float64).reshape(-1, 3) for o in objpoints]
    active_img = [np.asarray(i, dtype=np.float64).reshape(-1, 1, 2) for i in imgpoints]
    rejected = 0
    rms = float("inf")
    K = np.eye(3)
    dist = np.zeros(5)
    per_view: list[float] = []
    while True:
        try:
            rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
                active_obj, active_img, (width, height), None, None
            )
        except cv2.error as exc:
            raise ValueError(f"OpenCV calibration failed: {exc}") from exc
        rms = float(rms)
        K = np.asarray(K, dtype=np.float64)
        dist = np.asarray(dist, dtype=np.float64).reshape(-1)
        if not (np.isfinite(rms) and np.isfinite(K).all() and np.isfinite(dist).all()):
            raise ValueError("calibration produced non-finite values")
        per_view = _view_errors(active_obj, active_img, K, dist, rvecs, tvecs)
        # Reject clearly bad views once or twice if we still have enough.
        if len(active_obj) > max(min_views, 8) and len(active_obj) > 3:
            med = float(np.median(per_view))
            threshold = max(1.5, 3.0 * med)
            worst = int(np.argmax(per_view))
            if per_view[worst] > threshold and len(active_obj) - 1 >= min_views:
                active_obj.pop(worst)
                active_img.pop(worst)
                rejected += 1
                continue
        break
    if len(active_obj) < min_views:
        raise ValueError(
            f"only {len(active_obj)} usable checkerboard views found; need at least {min_views}. "
            "Record a slower, sharper calibration clip covering more angles/distances."
        )
    warnings: list[str] = []
    if rms > max_rms_warn_px:
        warnings.append(
            f"high calibration RMS error ({rms:.2f} px); results may be inaccurate. "
            "Use sharper frames with less motion blur and a flat checkerboard."
        )
    if not (K[0, 0] > 0.2 * width and K[1, 1] > 0.2 * height):
        warnings.append("estimated focal length looks implausibly small")
    if abs(K[0, 0] - K[1, 1]) / max(K[0, 0], K[1, 1]) > 0.25:
        warnings.append("fx and fy differ substantially; check board flatness and views")
    if dist.size:
        if np.max(np.abs(dist[: min(5, dist.size)])) > 2.0:
            warnings.append("large distortion coefficients estimated; verify footage/calibration")
    camera = CameraModel(
        width=width,
        height=height,
        K=K,
        dist=dist,
        name=name,
        rms_px=rms,
        metadata={
            "num_views": len(active_obj),
            "rejected_views": rejected,
            "mode": "video",
        },
    )
    return CalibrationResult(
        camera=camera,
        rms_px=rms,
        num_views=len(active_obj),
        per_view_rms=per_view,
        warnings=warnings,
        rejected_views=rejected,
    )


def calibrate_from_video(
    path: str | Path,
    pattern: str,
    square_mm: float,
    name: str,
    sample_fps: float = 3.0,
    max_views: int = 60,
    min_views: int = 12,
    min_view_rms_px: float = 0.0,
    max_frames: int | None = None,
) -> CalibrationResult:
    cols, rows = parse_pattern(pattern)
    if square_mm <= 0:
        raise ValueError("square size must be positive")
    obj_template = build_object_grid(cols, rows, square_mm / 1000.0)
    src = VideoSource(path, max_frames=max_frames)
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    try:
        info = src.info
        fps = float(info.avg_fps or 30.0)
        step = max(1, int(round(fps / max(sample_fps, 0.1))))
        for frame_idx, _ts, bgr in src:
            if size is None:
                # VideoSource already applied rotation metadata; use display dims.
                size = (bgr.shape[1], bgr.shape[0])
            if frame_idx % step != 0:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            corners = detect_checkerboard(gray, cols, rows)
            if corners is None:
                continue
            # Reject very blurry detections cheaply via Laplacian variance later.
            objpoints.append(obj_template.copy())
            imgpoints.append(corners.astype(np.float64))
            if len(objpoints) >= max_views:
                break
    finally:
        src.close()
    if size is None:
        raise ValueError("no frames decoded from calibration video")
    if not objpoints:
        raise ValueError(
            f"no {cols}x{rows} checkerboard found. Check --pattern (inner corners), "
            "board visibility, focus, and contrast."
        )
    result = solve_calibration(objpoints, imgpoints, size, name=name, min_views=min_views)
    result.camera.metadata.update(
        {
            "pattern_cols": cols,
            "pattern_rows": rows,
            "square_mm": float(square_mm),
            "source_video": str(path),
            "sample_fps": float(sample_fps),
        }
    )
    return result


def calibrate_from_images(
    images: Iterable[np.ndarray],
    pattern: str,
    square_mm: float,
    name: str = "camera",
    min_views: int = 3,
) -> CalibrationResult:
    """Helper for tests: calibrate from an iterable of BGR/gray images."""
    cols, rows = parse_pattern(pattern)
    obj_template = build_object_grid(cols, rows, square_mm / 1000.0)
    objpoints: list[np.ndarray] = []
    imgpoints: list[np.ndarray] = []
    size: tuple[int, int] | None = None
    for img in images:
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        if size is None:
            size = (gray.shape[1], gray.shape[0])
        corners = detect_checkerboard(gray, cols, rows)
        if corners is None:
            continue
        objpoints.append(obj_template.copy())
        imgpoints.append(corners)
    if size is None or not objpoints:
        raise ValueError("no checkerboard detections from images")
    return solve_calibration(objpoints, imgpoints, size, name=name, min_views=min_views)
