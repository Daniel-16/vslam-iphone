from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import pytest

from vslam.io.video import (
    VideoError,
    VideoSource,
    prepare_video,
    probe_video,
    rotate_bgr,
)


def _write_clip(
    path: Path, num_frames: int = 8, width: int = 160, height: int = 120, fps: float = 10.0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height)
    )
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((height, width, 3), 30 + 5 * i, dtype=np.uint8)
        frame[: height // 3, : width // 4] = (0, 0, 230)  # red marker, top-left
        frame[-20:, -20:] = (0, 220, 0)
        cv2.circle(frame, (width // 2, height // 2), 8 + i, (220, 120, 0), -1)
        writer.write(frame)
    writer.release()


def test_probe_and_video_source_timestamps_and_max_frames(tmp_path: Path) -> None:
    path = tmp_path / "clip with space.mp4"
    _write_clip(path, num_frames=8, fps=10.0)
    info = probe_video(path)
    assert info.width == 160 and info.height == 120
    assert info.rotation_deg == 0
    assert info.avg_fps == pytest.approx(10.0, abs=0.1)
    assert info.frame_count == 8
    assert info.bit_depth == 8
    assert isinstance(info.codec, str) and info.codec
    assert isinstance(info.to_dict(), dict)

    with VideoSource(path) as src:
        frames = list(src)
    assert len(frames) == 8
    indices = [f[0] for f in frames]
    times = [f[1] for f in frames]
    assert indices == list(range(8))
    assert all(times[i + 1] > times[i] for i in range(len(times) - 1))
    assert frames[0][2].shape == (120, 160, 3)

    limited = list(VideoSource(path, max_frames=3))
    assert len(limited) == 3
    assert [f[0] for f in limited] == [0, 1, 2]

    with pytest.raises(FileNotFoundError):
        probe_video(tmp_path / "missing.mp4")
    bad = tmp_path / "not_video.mp4"
    bad.write_bytes(b"not a real video file")
    with pytest.raises(VideoError):
        probe_video(bad)


def test_rotation_metadata_is_applied_and_warned(tmp_path: Path) -> None:
    src = tmp_path / "世界 clip.mp4"
    _write_clip(src, num_frames=6, fps=10.0)
    dst = tmp_path / "rotated 90.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-display_rotation",
            "90",
            "-i",
            str(src),
            "-c",
            "copy",
            str(dst),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    info = probe_video(dst)
    assert info.rotation_deg == 90
    assert any("rotation metadata" in w for w in info.warnings)
    with VideoSource(dst) as source:
        frame_index, _timestamp, bgr = next(iter(source))
    assert frame_index == 0
    # 90 degrees counterclockwise turns 160x120 into (height=160, width=120).
    assert bgr.shape == (160, 120, 3)
    # Red top-left marker rotates to the bottom-left corner.
    red = (bgr[:, :, 2] > 180) & (bgr[:, :, 1] < 80) & (bgr[:, :, 0] < 80)
    ys, xs = np.where(red)
    assert ys.size > 0
    assert xs.max() < 40 and ys.min() > 100

    for deg in (0, 90, -90, 180):
        arr = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        out = rotate_bgr(arr, deg)
        if deg == 0:
            assert np.array_equal(out, arr)
        elif deg == 180:
            assert np.array_equal(out, arr[::-1, ::-1])
            assert out.shape == arr.shape
        else:
            assert out.shape == (16, 12, 3)


def test_prepare_video_normalizes_and_preserves_content(tmp_path: Path) -> None:
    src = tmp_path / "input.mp4"
    _write_clip(src, num_frames=7, width=161, height=121, fps=12.0)
    dst = tmp_path / "prepared output.mp4"
    result = prepare_video(src, dst, fps=15.0)
    assert result == dst
    assert dst.exists() and dst.stat().st_size > 0
    info = probe_video(dst)
    assert info.width % 2 == 0 and info.height % 2 == 0
    assert info.rotation_deg == 0
    frames = list(VideoSource(dst))
    assert len(frames) >= 1
    assert frames[0][2].shape[1] == info.width and frames[0][2].shape[0] == info.height

    with pytest.raises(FileNotFoundError):
        prepare_video(tmp_path / "missing.mp4", tmp_path / "out.mp4")
