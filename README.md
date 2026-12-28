# vslam

Simple-but-not-trivial sparse monocular visual SLAM for recorded video. The primary workflow is: record on an iPhone, transfer the clip with LocalSend, and run offline replay on the Linux laptop to build a sparse 3D map relative to the starting camera pose. The frame-source/engine boundary is kept reusable for a future live webcam mode.

**Monocular limitations:** scale is arbitrary (the first tracked baseline is normalized to 1), the world origin is the first tracked frame, there is no gravity/up-axis alignment, and the map is sparse. Loop closure reduces drift but does not provide metric accuracy.

Author and maintainer: **Daniel Toba**. Released under the [MIT License](LICENSE).

## Requirements

- Linux (headless-friendly; no GUI required)
- [`uv`](https://docs.astral.sh/uv/) with Python 3.12 available through `uv`
- No system `ffmpeg` needed; video decoding uses PyAV and normalization uses bundled `imageio-ffmpeg`

## Install

```bash
cd ~/Documents/simple-visual-SLAM
uv sync
uv run vslam --version
```

`uv sync` installs the runtime and development dependencies into `.venv`.

## Quick start

### 1. Record and transfer

Record with the iPhone Camera app using:

- 1080p, 30 fps (60 fps also works; `prepare --fps 30` can halve it)
- main 1x lens, landscape or portrait consistently
- Most Compatible / H.264, HDR Video off
- no zoom; avoid Cinematic/Action mode
- locked AE/AF, good lighting, textured scene
- slow, smooth motion with translation and rotation; revisit the starting area within 30-90 s for loop closure

Transfer the video to the Linux laptop with LocalSend. Use the resulting path, for example `~/Downloads/IMG_1234.MOV`.

### 2. Probe the video

```bash
uv run vslam probe ~/Downloads/IMG_1234.MOV
```

The probe reports codec, bit depth, frame rate, resolution, rotation metadata, duration, and warnings.

### 3. Prepare if needed

`prepare` is optional. It is recommended when `probe` warns about HEVC/HDR/VFR/rotation or decoding issues. It applies rotation metadata, converts to 8-bit H.264/yuv420p, and writes CFR output using bundled `ffmpeg`:

```bash
uv run vslam prepare ~/Downloads/IMG_1234.MOV -o data/room1.mp4 --fps 30
uv run vslam probe data/room1.mp4
```

Use `--fps 60` to keep 60 fps. If the source is rotated, the prepared file is already in display orientation and has no rotation warning.

### 4. Run SLAM

The simplest path when you do **not** have a checkerboard/calibration profile is the explicit, warned approximate-FOV fallback:

```bash
# Portrait iPhone video: start around 40-46 degrees horizontal FOV.
uv run vslam run \
  --video data/room1.mp4 \
  --approx-fov-deg 43 \
  --out runs/room1

# Landscape iPhone main-camera video (horizontal display FOV is wider): ~65-70 degrees.
# uv run vslam run --video data/room1.mp4 --approx-fov-deg 65 --out runs/room1
```

`--approx-fov-deg` is the **horizontal field of view of the displayed frame**, not the sensor's diagonal FOV. For portrait video, the displayed horizontal FOV corresponds to the phone sensor's short side; for landscape video it corresponds to the long side. Approximate intrinsics always produce a warning and will be less accurate than a calibration profile.

If you want a fast smoke test first:

```bash
uv run vslam run \
  --video data/room1.mp4 \
  --approx-fov-deg 43 \
  --out runs/room1_smoke \
  --max-frames 150 \
  --no-video \
  --verbose
```

Then run the full clip without `--max-frames`/`--no-video`. You can also run directly on the original file; rotation metadata is applied automatically:

```bash
uv run vslam run \
  --video ~/Downloads/IMG_1234.MOV \
  --approx-fov-deg 43 \
  --out runs/room1
```

### 5. Optional: calibrate with a checkerboard

Calibration gives more accurate intrinsics. Use a flat printed checkerboard with 9x6 inner corners (25 mm squares here), recorded in the same lens/mode/resolution as the test clips:

```bash
uv run vslam calibrate \
  --video ~/Downloads/checkerboard.MOV \
  --pattern 9x6 \
  --square-mm 25 \
  --output profiles/iphone16pro-1080p30.json

uv run vslam run \
  --video ~/Downloads/IMG_1234.MOV \
  --calibration profiles/iphone16pro-1080p30.json \
  --out runs/room1
```

`--pattern` is the number of **inner corners**, not squares. Default calibration requires at least 12 good views. Recalibrate if you change lens, resolution, frame rate mode, or other recording settings.

## Command reference

| Command | Purpose |
|---|---|
| `vslam probe VIDEO` | Inspect video metadata and warnings |
| `vslam prepare VIDEO -o OUT [--fps 30]` | Normalize to 8-bit H.264 CFR with rotation baked in |
| `vslam calibrate --video FILE --pattern 9x6 --square-mm 25 --output PROFILE` | Build a checkerboard calibration profile |
| `vslam run --video FILE (--calibration PROFILE \| --approx-fov-deg N) --out DIR` | Run offline SLAM and write all outputs |

Useful `run` options:

- `--width 640` processing width in pixels (default 640; try `480` for faster runs)
- `--max-frames N` process only the first N decoded frames
- `--seed 0` deterministic seed
- `--no-video` skip `tracking.mp4`
- `--config FILE` JSON overrides for `SlamConfig` fields
- `--verbose` print progress summary to stdout

Exit codes for `run`: `0` success, `2` input/configuration error, `3` no initialization or tracked frames. Warnings are printed to stderr.

## Outputs

Outputs are written to `--out` (for example `runs/room1/`):

| File | Contents |
|---|---|
| `trajectory.csv` | Per-frame pose: `frame_index`, `timestamp`, `tx ty tz`, `qx qy qz qw`, `status`, `is_keyframe` |
| `map.ply` | Sparse 3D point cloud in world coordinates (arbitrary scale) |
| `map.npz` | NumPy arrays: `points`, `keyframe_poses`, `keyframe_frame_indices` |
| `map.png` | Headless rendered map and trajectory plot |
| `tracking.mp4` | Annotated tracking overlay (omitted with `--no-video`) |
| `summary.json` | Success flag, warnings, engine stats, loop events, video info, calibration info |
| `run_config.json` | Exact configuration used for the run |

Useful checks after a run:

```bash
uv run python -m json.tool runs/room1/summary.json | less
xdg-open runs/room1/tracking.mp4
xdg-open runs/room1/map.png
```

Important `summary.json` fields: `success`, `engine.frames_processed`, `engine.frames_tracked`, `engine.frames_relocalized`, `engine.frames_lost`, `engine.keyframes`, `engine.map_points`, `engine.loop_closures`, and `warnings`.

## Troubleshooting

- **No initialization / exit code 3:** try nearby FOV values (portrait `40-46`), record slower motion with real translation and parallax, avoid motion blur, and add scene texture. Pure rotation or a planar-only view is intentionally rejected.
- **Frames lost / tracking stops:** use `tracking.mp4` to see where it fails; slow down motion, avoid occlusion/blur, or try keeping 60 fps with `prepare --fps 60`.
- **Aspect-ratio error:** the calibration profile and video resolution/aspect do not match. Use the same recording mode or fall back to `--approx-fov-deg`.
- **Calibration RMS warning:** re-record sharper checkerboard views covering more angles and frame area.
- **Scale/drift:** monocular SLAM has arbitrary scale and residual drift; loop closure can reduce drift when the clip revisits earlier scene regions.

## Development

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Contributions are welcome; please include tests for engine/geometry changes and keep the headless workflow working.

## License

MIT License. Copyright (c) 2026 Daniel Toba. See [LICENSE](LICENSE).
