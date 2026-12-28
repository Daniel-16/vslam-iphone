"""Pinhole camera model, profile loading/saving, scaling, and undistortion."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class Rectifier:
    camera: CameraModel
    map1: np.ndarray
    map2: np.ndarray
    valid_mask: np.ndarray

    def rectify(self, frame: np.ndarray) -> np.ndarray:
        return cv2.remap(
            frame,
            self.map1,
            self.map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )


@dataclass
class CameraModel:
    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray
    name: str = "camera"
    rms_px: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.width = int(self.width)
        self.height = int(self.height)
        self.K = np.asarray(self.K, dtype=float).reshape(3, 3).copy()
        self.dist = np.asarray(self.dist, dtype=float).reshape(-1).copy()
        if self.width <= 0 or self.height <= 0:
            raise ValueError("camera width/height must be positive")
        if self.K.shape != (3, 3) or not np.isfinite(self.K).all():
            raise ValueError("camera matrix must be finite 3x3")
        if self.K[0, 0] <= 0 or self.K[1, 1] <= 0:
            raise ValueError("camera focal lengths must be positive")
        if not np.isfinite(self.dist).all() or self.dist.size not in (0, 4, 5, 8, 12, 14):
            raise ValueError("distortion coefficients must be 0/4/5/8/... finite values")
        if self.dist.size == 0:
            self.dist = np.zeros(5, dtype=float)

    @classmethod
    def from_fov(
        cls, width: int, height: int, hfov_deg: float, name: str = "approx-fov"
    ) -> CameraModel:
        if hfov_deg <= 1.0 or hfov_deg >= 179.0:
            raise ValueError("horizontal FOV must be between 1 and 179 degrees")
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        K = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])
        return cls(
            width=width,
            height=height,
            K=K,
            dist=np.zeros(5),
            name=name,
            rms_px=None,
            metadata={"approximate": True, "hfov_deg": float(hfov_deg)},
        )

    def scale_to(self, out_width: int, out_height: int) -> CameraModel:
        """Scale intrinsics to another resolution with the same aspect ratio."""
        out_width = int(out_width)
        out_height = int(out_height)
        if out_width <= 0 or out_height <= 0:
            raise ValueError("output resolution must be positive")
        sx = out_width / self.width
        sy = out_height / self.height
        if abs(sx - sy) / max(sx, sy) > 0.02:
            raise ValueError(
                f"aspect ratio mismatch: camera profile {self.width}x{self.height} "
                f"vs requested {out_width}x{out_height}"
            )
        K = self.K.copy()
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return CameraModel(
            width=out_width,
            height=out_height,
            K=K,
            dist=self.dist.copy(),
            name=self.name,
            rms_px=self.rms_px,
            metadata=dict(self.metadata),
        )

    def check_video_resolution(self, video_width: int, video_height: int) -> None:
        aspect_cam = self.width / self.height
        aspect_vid = video_width / video_height
        if abs(aspect_cam - aspect_vid) / aspect_cam > 0.02:
            raise ValueError(
                f"calibration profile '{self.name}' is {self.width}x{self.height} "
                f"but video is {video_width}x{video_height}; aspect ratios differ. "
                "Re-run calibrate with the same recording mode/resolution."
            )

    def create_rectifier(self, width: int | None = None, height: int | None = None) -> Rectifier:
        if width is None or height is None:
            cam = self
        else:
            cam = self.scale_to(width, height)
        map1, map2 = cv2.initUndistortRectifyMap(
            cam.K, cam.dist, None, cam.K, (cam.width, cam.height), cv2.CV_32FC1
        )
        xs = map1
        ys = map2
        valid = (xs >= 0) & (xs <= cam.width - 1) & (ys >= 0) & (ys <= cam.height - 1)
        return Rectifier(camera=cam, map1=map1, map2=map2, valid_mask=valid)

    def to_profile_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "camera_matrix": self.K.tolist(),
            "distortion_coefficients": self.dist.tolist(),
            "rms_reprojection_error_px": self.rms_px,
            "metadata": self.metadata,
        }

    @classmethod
    def from_profile_dict(cls, data: dict[str, Any]) -> CameraModel:
        required = ("width", "height", "camera_matrix", "distortion_coefficients")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"calibration profile missing fields: {missing}")
        K = np.asarray(data["camera_matrix"], dtype=float)
        dist = np.asarray(data["distortion_coefficients"], dtype=float)
        if K.shape != (3, 3):
            raise ValueError("camera_matrix must be 3x3")
        if not np.isfinite(K).all() or not np.isfinite(dist).all():
            raise ValueError("calibration contains non-finite values")
        if K[2, 2] != 0 and abs(K[2, 2] - 1.0) > 1e-6:
            raise ValueError("camera_matrix bottom-right must be 1")
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            K=K,
            dist=dist,
            name=str(data.get("name", "camera")),
            rms_px=data.get("rms_reprojection_error_px"),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> CameraModel:
        p = Path(path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"calibration profile not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid calibration JSON in {p}: {exc}") from exc
        return cls.from_profile_dict(data)

    def save(self, path: str | Path) -> None:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_profile_dict(), indent=2), encoding="utf-8")
