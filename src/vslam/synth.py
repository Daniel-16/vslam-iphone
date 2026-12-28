"""Synthetic textured-landmark scene, loop trajectory, and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraModel
from .geometry.se3 import pose_from_rt, world_to_camera
from .geometry.umeyama import umeyama


def look_at_pose(camera_center: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Create T_wc (OpenCV axes: X right, Y down, Z forward) looking at target."""
    c = np.asarray(camera_center, dtype=float).reshape(3)
    f = np.asarray(target, dtype=float).reshape(3) - c
    n = float(np.linalg.norm(f))
    if n < 1e-9:
        f = np.array([0.0, 0.0, 1.0])
    else:
        f = f / n
    world_down = np.array([0.0, 1.0, 0.0])
    x = np.cross(world_down, f)
    nx = float(np.linalg.norm(x))
    if nx < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    else:
        x = x / nx
    y = np.cross(f, x)
    y = y / max(1e-9, float(np.linalg.norm(y)))
    R = np.column_stack([x, y, f])
    return pose_from_rt(R, c)


@dataclass
class SyntheticScene:
    points: np.ndarray
    patches: list[np.ndarray]
    patch_world_size: float
    K: np.ndarray
    width: int
    height: int

    def render(self, T_wc: np.ndarray) -> np.ndarray:
        w, h = self.width, self.height
        img = np.full((h, w, 3), 118, dtype=np.uint8)
        K = self.K
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        pc = world_to_camera(T_wc, self.points)
        z = pc[:, 2]
        order = np.argsort(-z)  # far first, near last
        for idx in order:
            depth = float(z[idx])
            if depth <= 0.2:
                continue
            u = fx * pc[idx, 0] / depth + cx
            v = fy * pc[idx, 1] / depth + cy
            px_size = int(round(self.patch_world_size * fx / depth))
            if px_size < 5:
                px_size = 5
            if px_size > 46:
                px_size = 46
            if u < -px_size or u > w + px_size or v < -px_size or v > h + px_size:
                continue
            interp = cv2.INTER_AREA if px_size < self.patches[idx].shape[0] else cv2.INTER_LINEAR
            patch = cv2.resize(self.patches[idx], (px_size, px_size), interpolation=interp)
            x0 = int(round(u - px_size / 2.0))
            y0 = int(round(v - px_size / 2.0))
            x1 = x0 + px_size
            y1 = y0 + px_size
            sx0 = max(0, -x0)
            sy0 = max(0, -y0)
            sx1 = px_size - max(0, x1 - w)
            sy1 = px_size - max(0, y1 - h)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            dx0 = max(0, x0)
            dy0 = max(0, y0)
            dx1 = min(w, x1)
            dy1 = min(h, y1)
            img[dy0:dy1, dx0:dx1] = patch[sy0:sy1, sx0:sx1]
        # Slight blur to reduce aliasing while keeping features trackable
        return cv2.GaussianBlur(img, (3, 3), 0.6)


def generate_scene(
    seed: int = 0,
    width: int = 640,
    height: int = 480,
    num_points: int = 190,
) -> SyntheticScene:
    rng = np.random.default_rng(seed)
    K = np.array(
        [[0.86 * width, 0.0, width / 2.0], [0.0, 0.86 * width, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )
    pts = []
    # Rejection-sample points that project inside the initial view and have varied depth
    T0 = look_at_pose(np.zeros(3), np.array([0.0, 0.0, 5.5]))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    attempts = 0
    while len(pts) < num_points and attempts < num_points * 30:
        attempts += 1
        x = rng.uniform(-3.6, 3.6)
        y = rng.uniform(-2.8, 2.8)
        z = rng.uniform(4.2, 9.8)
        p = np.array([x, y, z])
        pc = world_to_camera(T0, p.reshape(1, 3))[0]
        if pc[2] <= 1.0:
            continue
        u = fx * pc[0] / pc[2] + cx
        v = fy * pc[1] / pc[2] + cy
        if 12 < u < width - 12 and 12 < v < height - 12:
            pts.append(p)
    points = np.stack(pts, axis=0) if pts else np.zeros((0, 3))
    patches: list[np.ndarray] = []
    palette = np.array([18, 62, 108, 158, 208, 244], dtype=np.uint8)
    for _ in range(points.shape[0]):
        blocks = rng.integers(0, len(palette), size=(8, 8))
        pattern = palette[blocks]
        patch = np.repeat(np.repeat(pattern, 5, axis=0), 5, axis=1)  # 40x40 grayscale
        patch = cv2.GaussianBlur(patch, (3, 3), 0.4)
        patches.append(cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR))
    return SyntheticScene(
        points=points,
        patches=patches,
        patch_world_size=0.26,
        K=K,
        width=int(width),
        height=int(height),
    )


def loop_trajectory(
    num_frames: int = 80, amplitude_x: float = 1.15, amplitude_z: float = 1.5, target_z: float = 5.5
) -> tuple[np.ndarray, np.ndarray]:
    """Closed loop camera trajectory. Returns (T_wc_gt Nx4x4, timestamps N)."""
    poses = np.zeros((num_frames, 4, 4), dtype=float)
    times = np.zeros(num_frames, dtype=float)
    target = np.array([0.0, 0.0, target_z])
    for i in range(num_frames):
        if num_frames <= 1:
            theta = 0.0
        else:
            theta = 2.0 * np.pi * i / (num_frames - 1)
        # Closed loop; starts and ends at the origin.
        c = np.array(
            [
                amplitude_x * np.sin(theta),
                0.15 * np.sin(2.0 * theta),
                amplitude_z * (1.0 - np.cos(theta)),
            ]
        )
        poses[i] = look_at_pose(c, target)
        times[i] = i / 30.0
    return poses, times


def synthetic_loop_sequence(
    num_frames: int = 80,
    width: int = 640,
    height: int = 480,
    seed: int = 0,
) -> tuple[SyntheticScene, np.ndarray, np.ndarray]:
    scene = generate_scene(seed=seed, width=width, height=height)
    poses, times = loop_trajectory(num_frames=num_frames)
    return scene, poses, times


def align_trajectory_sim3(estimated_centers: np.ndarray, gt_centers: np.ndarray) -> dict:
    est = np.asarray(estimated_centers, dtype=float).reshape(-1, 3)
    gt = np.asarray(gt_centers, dtype=float).reshape(-1, 3)
    if est.shape != gt.shape or est.shape[0] == 0:
        raise ValueError("estimated and ground-truth centers must have matching non-empty shapes")
    S = umeyama(est, gt)
    aligned = S.apply(est)
    err = np.linalg.norm(aligned - gt, axis=1)
    path_len = (
        float(np.sum(np.linalg.norm(np.diff(gt, axis=0), axis=1))) if gt.shape[0] > 1 else 0.0
    )
    return {
        "ate_rmse": float(np.sqrt(np.mean(err * err))),
        "ate_mean": float(np.mean(err)),
        "ate_max": float(np.max(err)),
        "scale": float(S.s),
        "path_length": path_len,
        "relative_ate": float(np.sqrt(np.mean(err * err)) / max(path_len, 1e-9)),
        "aligned": aligned,
    }


def write_synthetic_video(
    path: str | Path,
    *,
    num_frames: int = 60,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
    seed: int = 0,
) -> dict:
    scene, poses, times = synthetic_loop_sequence(
        num_frames=num_frames, width=width, height=height, seed=seed
    )
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"could not open synthetic video writer for {p}")
    for i in range(num_frames):
        frame = scene.render(poses[i])
        writer.write(frame)
    writer.release()
    profile = CameraModel(
        width=width,
        height=height,
        K=scene.K,
        dist=np.zeros(5),
        name="synthetic",
        rms_px=0.0,
        metadata={"synthetic": True, "seed": seed},
    )
    return {
        "video": str(p),
        "poses": poses,
        "times": times,
        "camera": profile,
        "fps": fps,
    }
