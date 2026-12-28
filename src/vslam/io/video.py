"""Video probing, PyAV decoding, rotation handling, and optional normalization."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import av
import cv2
import imageio_ffmpeg
import numpy as np


class VideoError(RuntimeError):
    pass


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    codec: str
    pix_fmt: str
    avg_fps: float | None
    guessed_fps: float | None
    duration_s: float | None
    rotation_deg: int
    bit_depth: int | None
    color_transfer: str | None
    frame_count: int | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _normalize_rotation(value: float | None) -> int:
    if value is None:
        return 0
    v = int(round(float(value))) % 360
    if v > 180:
        v -= 360
    return v


def _rotation_from_frame(frame: av.VideoFrame) -> int:
    try:
        rot = getattr(frame, "rotation", None)
        if rot is not None:
            return _normalize_rotation(rot)
    except Exception:
        pass
    try:
        for sd in frame.side_data:
            if str(sd.type).endswith("DISPLAYMATRIX"):
                # Access side-data fields if available
                rot = getattr(sd, "rotation", None)
                if rot is not None:
                    return _normalize_rotation(rot)
    except Exception:
        pass
    return 0


def _rotation_from_stream(stream: av.video.stream.VideoStream) -> int:
    meta_rot = stream.metadata.get("rotate")
    if meta_rot is not None:
        try:
            return _normalize_rotation(float(meta_rot))
        except ValueError:
            pass
    return 0


def open_video(
    path: str | Path,
) -> tuple[av.container.InputContainer, av.video.stream.VideoStream, VideoInfo]:
    p = Path(path).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"video not found: {p}")
    try:
        container = av.open(str(p))
    except Exception as exc:
        raise VideoError(f"cannot open video {p}: {exc}") from exc
    if not container.streams.video:
        container.close()
        raise VideoError(f"no video stream in {p}")
    stream = container.streams.video[0]
    cc = stream.codec_context
    width = int(cc.width or 0)
    height = int(cc.height or 0)
    if width <= 0 or height <= 0:
        container.close()
        raise VideoError(f"invalid video dimensions in {p}")
    pix_fmt = str(cc.pix_fmt)
    bit_depth = int(cc.bits_per_raw_sample) if cc.bits_per_raw_sample else None
    if bit_depth is None:
        for token in ("10le", "10be", "12le", "12be", "16le", "16be"):
            if token in pix_fmt:
                bit_depth = int(token[:2])
                break
        if bit_depth is None:
            bit_depth = 8
    trc = cc.color_trc
    color_transfer: str | None = None
    try:
        if trc is not None:
            color_transfer = trc.name if hasattr(trc, "name") else str(trc)
    except Exception:
        color_transfer = str(trc) if trc is not None else None
    avg_rate = stream.average_rate
    guessed_rate = stream.guessed_rate
    avg_fps = float(avg_rate) if avg_rate is not None else None
    guessed_fps = float(guessed_rate) if guessed_rate is not None else None
    duration_s = None
    if stream.duration is not None and stream.time_base is not None:
        duration_s = float(stream.duration * stream.time_base)
    elif container.duration is not None:
        duration_s = float(container.duration / av.time_base)
    frame_count = int(stream.frames) if stream.frames else None
    rotation = _rotation_from_stream(stream)
    info = VideoInfo(
        path=str(p),
        width=width,
        height=height,
        codec=str(cc.name),
        pix_fmt=pix_fmt,
        avg_fps=avg_fps,
        guessed_fps=guessed_fps,
        duration_s=duration_s,
        rotation_deg=rotation,
        bit_depth=bit_depth,
        color_transfer=color_transfer,
        frame_count=frame_count,
        warnings=[],
    )
    return container, stream, info


def probe_video(path: str | Path, sample_frames: int = 90) -> VideoInfo:
    container, stream, info = open_video(path)
    warnings: list[str] = []
    local_rot = info.rotation_deg
    timestamps: list[float] = []
    try:
        for _idx, frame in enumerate(container.decode(stream)):
            if local_rot == 0:
                r = _rotation_from_frame(frame)
                if r != 0:
                    local_rot = r
            if len(timestamps) < sample_frames and frame.time is not None:
                timestamps.append(float(frame.time))
            if len(timestamps) >= sample_frames:
                break
    except Exception:
        # Metadata probe should still work for partially readable files.
        warnings.append("decode error while sampling timestamps")
    finally:
        container.close()
    info.rotation_deg = local_rot
    if info.rotation_deg != 0:
        warnings.append(
            f"video has rotation metadata ({info.rotation_deg} deg); frames will be rotated"
        )
    if info.codec.lower() in {"hevc", "h265"}:
        warnings.append(
            "HEVC/H.265 input; `vslam prepare` can normalize to H.264 if decoding issues occur"
        )
    if info.bit_depth and info.bit_depth > 8:
        warnings.append(
            f"{info.bit_depth}-bit video detected; HDR/10-bit may affect feature contrast"
        )
    if info.color_transfer and info.color_transfer.lower() not in {"unknown", "bt709", "2"}:
        try:
            if int(info.color_transfer) not in (1, 2):
                warnings.append(
                    f"non-SDR color transfer detected ({info.color_transfer}); consider prepare"
                )
        except ValueError:
            if "hlg" in info.color_transfer.lower() or "2084" in info.color_transfer.lower():
                warnings.append(
                    f"HDR color transfer detected ({info.color_transfer}); consider prepare"
                )
    if timestamps:
        diffs = np.diff(np.asarray(timestamps, dtype=float))
        if diffs.size >= 3:
            med = float(np.median(diffs))
            if med > 1e-6:
                rel_std = float(np.std(diffs) / med)
                if rel_std > 0.05:
                    warnings.append("variable frame rate detected; geometry does not assume CFR")
                info.avg_fps = 1.0 / med if info.avg_fps is None else info.avg_fps
    if info.avg_fps is None:
        if info.guessed_fps:
            info.avg_fps = info.guessed_fps
        elif len(timestamps) >= 2:
            info.avg_fps = 1.0 / max(1e-6, float(np.median(np.diff(timestamps))))
        else:
            info.avg_fps = 30.0
            warnings.append("frame rate unknown; assuming 30 fps for reporting")
    info.warnings = warnings
    return info


def rotate_bgr(frame: np.ndarray, rotation_deg: int) -> np.ndarray:
    rot = _normalize_rotation(rotation_deg)
    if rot == 0:
        return frame
    if rot == 90:  # rotation metadata is counterclockwise per PyAV docs
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if rot == -90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if abs(rot) == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    # Arbitrary rotation
    h, w = frame.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -float(rot), 1.0)
    return cv2.warpAffine(frame, M, (w, h))


class VideoSource:
    """Sequential PyAV frame source yielding (index, timestamp, bgr frame)."""

    def __init__(self, path: str | Path, max_frames: int | None = None) -> None:
        self.path = Path(path).expanduser()
        self.max_frames = max_frames
        self.container, self.stream, self.info = open_video(self.path)
        self._closed = False
        self._first_frame_rotation: int | None = None
        self.warnings: list[str] = []
        self.decode_errors = 0

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.container.close()
            except Exception:
                pass

    def __iter__(self) -> Iterator[tuple[int, float, np.ndarray]]:
        fps = float(self.info.avg_fps or 30.0)
        rotation = self.info.rotation_deg
        index = 0
        try:
            for frame in self.container.decode(self.stream):
                if self.max_frames is not None and index >= self.max_frames:
                    break
                if frame.width <= 0 or frame.height <= 0:
                    continue
                try:
                    bgr = frame.to_ndarray(format="bgr24")
                except Exception as exc:
                    self.decode_errors += 1
                    if len(self.warnings) < 5:
                        self.warnings.append(f"skipped corrupt frame near index {index}: {exc}")
                    continue
                if rotation == 0 and self._first_frame_rotation is None:
                    self._first_frame_rotation = _rotation_from_frame(frame)
                    rotation = self._first_frame_rotation
                if rotation:
                    bgr = rotate_bgr(bgr, rotation)
                ts = frame.time
                if ts is None:
                    if frame.pts is not None and frame.time_base is not None:
                        ts = float(frame.pts * frame.time_base)
                    else:
                        ts = index / fps
                yield index, float(ts), np.ascontiguousarray(bgr)
                index += 1
        except VideoError:
            raise
        except Exception as exc:
            if index == 0:
                raise VideoError(f"failed to decode video {self.path}: {exc}") from exc
            # Reached EOF or truncated tail: return what was decoded.
            self.warnings.append(f"decode stopped after {index} frames: {exc}")
        finally:
            self.close()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def prepare_video(input_path: str | Path, output_path: str | Path, fps: float = 30.0) -> Path:
    """Normalize any input to 8-bit H.264 yuv420p CFR using bundled ffmpeg."""
    src = Path(input_path).expanduser()
    dst = Path(output_path).expanduser()
    if not src.exists():
        raise FileNotFoundError(f"video not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-r",
        f"{fps:g}",
        "-movflags",
        "+faststart",
        "-an",
        str(dst),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Retry without libx264 if unavailable
        cmd2 = [c if c != "libx264" else "mpeg4" for c in cmd]
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.returncode != 0:
            raise VideoError(f"ffmpeg normalization failed: {result.stderr.strip()}") from None
    if not dst.exists() or dst.stat().st_size == 0:
        raise VideoError("ffmpeg produced an empty output")
    return dst


def video_to_json(info: VideoInfo) -> str:
    return json.dumps(info.to_dict(), indent=2)


# Keep shutil/tempfile imports used by tests or future helpers
__all__ = [
    "VideoError",
    "VideoInfo",
    "VideoSource",
    "open_video",
    "prepare_video",
    "probe_video",
    "rotate_bgr",
]
