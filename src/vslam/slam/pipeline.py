"""Offline video pipeline orchestration and output writing."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .. import __version__
from ..camera import CameraModel
from ..config import SlamConfig
from ..io.export import (
    AnnotatedVideoWriter,
    write_json,
    write_map_npz,
    write_ply,
    write_trajectory_csv,
)
from ..io.video import VideoSource, probe_video
from ..viz import draw_overlay, render_map_png
from .engine import FrameResult, SlamEngine


def display_size(info_rotation_deg: int, width: int, height: int) -> tuple[int, int]:
    if abs(int(info_rotation_deg)) % 180 == 90:
        return int(height), int(width)
    return int(width), int(height)


def run_video(
    video_path: str | Path,
    out_dir: str | Path,
    *,
    calibration: CameraModel | None = None,
    approx_fov_deg: float | None = None,
    config: SlamConfig | None = None,
    calibration_source: str | None = None,
    verbose: bool = False,
) -> dict:
    cfg = config or SlamConfig()
    src_path = Path(video_path).expanduser()
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    info = probe_video(src_path)
    display_w, display_h = display_size(info.rotation_deg, info.width, info.height)
    if calibration is not None:
        profile = calibration
        calibration_desc = {
            "type": "profile",
            "source": calibration_source,
            "name": profile.name,
            "width": profile.width,
            "height": profile.height,
            "rms_px": profile.rms_px,
        }
    elif approx_fov_deg is not None:
        profile = CameraModel.from_fov(
            display_w, display_h, float(approx_fov_deg), name="approx-fov"
        )
        calibration_desc = {
            "type": "approx_fov",
            "hfov_deg": float(approx_fov_deg),
            "width": display_w,
            "height": display_h,
        }
    else:
        raise ValueError("either calibration profile or approx_fov_deg must be provided")

    engine = SlamEngine(profile, cfg)
    writer: AnnotatedVideoWriter | None = None
    fps = float(cfg.annotated_fps or info.avg_fps or 30.0)
    if fps <= 0 or not np.isfinite(fps):
        fps = 30.0
    t0 = time.perf_counter()
    last_result: FrameResult | None = None
    source_warnings: list[str] = []
    try:
        with VideoSource(src_path, max_frames=cfg.max_frames) as src:
            for idx, ts, bgr in src:
                result = engine.process_frame(idx, ts, bgr)
                last_result = result
                if cfg.write_annotated_video and result.image is not None:
                    if writer is None:
                        h, w = result.image.shape[:2]
                        writer = AnnotatedVideoWriter(out / "tracking.mp4", fps=fps, size=(w, h))
                    overlay = draw_overlay(result.image, result)
                    writer.write(overlay)
            source_warnings = list(src.warnings)
    finally:
        if writer is not None:
            writer.close()
    elapsed = time.perf_counter() - t0
    extra_warnings: list[str] = [*source_warnings, *engine.warnings]
    if approx_fov_deg is not None:
        extra_warnings.append(
            f"using approximate horizontal FOV ({float(approx_fov_deg):.1f} deg) instead of a "
            "calibration profile; intrinsics may be inaccurate"
        )
    info.warnings = list(dict.fromkeys([*info.warnings, *extra_warnings]))

    rows = engine.trajectory_rows()
    points = engine.map.points_array()
    write_trajectory_csv(out / "trajectory.csv", rows)
    write_ply(out / "map.ply", points)
    write_map_npz(
        out / "map.npz",
        points=points,
        keyframe_poses=engine.map.keyframe_poses_array(),
        keyframe_frame_indices=np.asarray(
            [kf.frame_index for kf in engine.map.keyframes], dtype=int
        ),
    )
    render_map_png(out / "map.png", points, rows)
    summary = {
        "version": __version__,
        "success": bool(engine.init_successes > 0 and len(rows) > 0),
        "video": str(src_path),
        "video_info": info.to_dict(),
        "calibration": calibration_desc,
        "config": cfg.to_dict(),
        "engine": engine.summary(),
        "trajectory_rows": len(rows),
        "processing_seconds": float(elapsed),
        "frames_per_second_processed": float(engine.frames_processed / elapsed)
        if elapsed > 0
        else 0.0,
        "outputs": {
            "trajectory": "trajectory.csv",
            "map": "map.ply",
            "map_npz": "map.npz",
            "map_png": "map.png",
            "summary": "summary.json",
            "config": "run_config.json",
            "tracking_video": "tracking.mp4" if writer is not None else None,
        },
        "warnings": info.warnings,
        "last_status": last_result.status if last_result is not None else None,
    }
    write_json(out / "summary.json", summary)
    write_json(
        out / "run_config.json",
        {
            "version": __version__,
            "video": str(src_path),
            "calibration": calibration_desc,
            "config": cfg.to_dict(),
            "processing_size": engine.summary()["processing_size"],
        },
    )
    if verbose:
        print(f"processed {engine.frames_processed} frames in {elapsed:.2f}s; wrote {out}")
    return summary
