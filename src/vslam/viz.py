"""Headless visualization: annotated frames and map PNG."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .io.export import TrajectoryRow  # noqa: E402
from .slam.engine import FrameResult  # noqa: E402


def draw_overlay(image: np.ndarray, result: FrameResult, extra_line: str = "") -> np.ndarray:
    out = np.asarray(image, dtype=np.uint8).copy()
    colors = {
        "initializing": (0, 165, 255),
        "initialized": (255, 255, 0),
        "tracked": (0, 255, 0),
        "relocalized": (0, 255, 255),
        "lost": (0, 0, 255),
    }
    color = colors.get(result.status, (200, 200, 200))
    pts = np.asarray(result.inlier_points, dtype=float).reshape(-1, 2)
    for x, y in pts:
        if np.isfinite(x) and np.isfinite(y):
            cv2.circle(out, (int(round(x)), int(round(y))), 2, color, thickness=-1)
    h, w = out.shape[:2]
    lines = [
        f"frame {result.frame_index}  t={result.timestamp:.2f}s  status={result.status}",
        f"inliers={result.inlier_count}  map_points={result.num_map_points}  kf={result.keyframe_id}",
    ]
    if result.loop_closed:
        lines.append("LOOP CLOSED")
    if extra_line:
        lines.append(extra_line)
    y = 18
    for line in lines:
        cv2.putText(
            out,
            line,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            line,
            (8, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        y += 18
    return out


def render_map_png(
    path: str | Path,
    points: np.ndarray,
    trajectory: list[TrajectoryRow] | list[np.ndarray],
    title: str = "Sparse map (relative; arbitrary scale)",
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    centers: list[np.ndarray] = []
    for tr in trajectory:
        if isinstance(tr, TrajectoryRow):
            centers.append(np.asarray(tr.T_wc, dtype=float)[:3, 3])
        else:
            arr = np.asarray(tr, dtype=float)
            if arr.shape == (4, 4):
                centers.append(arr[:3, 3])
            elif arr.shape == (3,):
                centers.append(arr)
    centers_arr = np.stack(centers, axis=0) if centers else np.zeros((0, 3), dtype=float)
    fig = plt.figure(figsize=(10, 8))
    try:
        ax = fig.add_subplot(111, projection="3d")
        if pts.shape[0] > 0:
            ax.scatter(
                pts[:, 0], pts[:, 1], pts[:, 2], s=4, c="#3b82f6", alpha=0.6, label="map points"
            )
        if centers_arr.shape[0] > 0:
            ax.plot(
                centers_arr[:, 0],
                centers_arr[:, 1],
                centers_arr[:, 2],
                color="#ef4444",
                linewidth=1.5,
                label="trajectory",
            )
            ax.scatter(
                [centers_arr[0, 0]],
                [centers_arr[0, 1]],
                [centers_arr[0, 2]],
                c="#22c55e",
                s=40,
                label="start",
            )
            ax.scatter(
                [centers_arr[-1, 0]],
                [centers_arr[-1, 1]],
                [centers_arr[-1, 2]],
                c="#f59e0b",
                s=40,
                label="end",
            )
        all_pts = (
            np.vstack([pts, centers_arr])
            if pts.size and centers_arr.size
            else (pts if pts.size else centers_arr)
        )
        if all_pts.shape[0] > 0:
            mins = all_pts.min(axis=0)
            maxs = all_pts.max(axis=0)
            center = (mins + maxs) / 2.0
            span = float(np.max(maxs - mins))
            if not np.isfinite(span) or span <= 0:
                span = 1.0
            half = span * 0.55
            ax.set_xlim(center[0] - half, center[0] + half)
            ax.set_ylim(center[1] - half, center[1] + half)
            ax.set_zlim(center[2] - half, center[2] + half)
        ax.set_xlabel("X (relative)")
        ax.set_ylabel("Y (down)")
        ax.set_zlabel("Z (forward)")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(p, dpi=120)
    finally:
        plt.close(fig)
