# Contributing to vslam

Thanks for your interest in improving `vslam`! This project is maintained by **Daniel Toba**.

## Development setup

Requirements: Python 3.12 through [`uv`](https://docs.astral.sh/uv/) and Linux. System `ffmpeg` is not required; the project uses PyAV for decoding and bundled `imageio-ffmpeg` for normalization.

```bash
git clone <repo-url> simple-visual-SLAM
cd simple-visual-SLAM
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Architecture and conventions

- Entry points live in `src/vslam/cli.py`; offline orchestration is in `src/vslam/slam/pipeline.py`; the sequential engine is in `src/vslam/slam/engine.py`.
- Keep all SE(3), Sim(3), Umeyama, PnP, and triangulation math in `src/vslam/geometry/`; do not inline transforms in the pipeline.
- Coordinate convention: `T_wc` maps camera coordinates to world, OpenCV axes (X right, Y down, Z forward), world origin at the first tracked frame. Initial baseline scale is 1.
- The offline core must remain single-threaded and deterministic for a fixed seed (`--seed`). Avoid adding nondeterministic thread scheduling or unseeded randomness.
- Processing flow: decode full resolution -> resize to processing width (default 640) -> scale intrinsics consistently -> undistort once with precomputed remap maps. Aspect-ratio mismatches are errors, not silent fixes.
- Keep the pipeline headless-first: write files and images, do not require GUI windows.
- Be honest about monocular limits: arbitrary scale, no gravity/up axis, sparse map, residual drift until loop closure. Do not claim metric accuracy.
- Keep frame sources yielding `(frame_index, timestamp, bgr)` so a future live webcam mode can reuse the same engine.

## Making changes

1. Open an issue or start a focused branch for non-trivial changes.
2. Keep changes consistent with existing structure, naming, and style.
3. Add or update tests under `tests/` for behavior changes, especially geometry/engine/loop-closure changes.
4. Run the full checks before submitting:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

5. Keep generated media and run outputs untracked. `runs/`, `results/`, `outputs/`, `data/`, and `profiles/` are ignored by Git; do not commit videos, point clouds, or run artifacts.
6. Describe the motivation, behavior change, and tests run in your pull request/commit message.

## Testing expectations

- Geometry and math changes need unit tests in `tests/test_geometry.py` or `tests/test_loop_posegraph.py`.
- Camera/serialization/video changes need tests in `tests/test_camera_calibration.py` or `tests/test_video.py`.
- End-to-end changes should keep the synthetic loop test, pure-rotation rejection test, determinism test, relocalization test, and CLI/export test passing.
- Keep the test suite fast where possible; avoid committing large binary fixtures.

## Reporting bugs

Please include:

- Command run and full error/warning output
- `summary.json` and `run_config.json` when reporting a SLAM failure
- Video properties from `vslam probe` (resolution, fps, codec, rotation)
- Whether you used `--calibration` or `--approx-fov-deg`
- Steps to reproduce, if applicable

## Code of conduct

Be respectful and constructive. Focus reviews on correctness, clarity, and maintainability.

## License

By contributing, you agree that your contributions are licensed under the MIT License. See [LICENSE](LICENSE). Copyright (c) 2026 Daniel Toba.
