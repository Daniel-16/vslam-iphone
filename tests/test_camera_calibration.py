from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vslam.calibration import (
    build_object_grid,
    calibrate_from_images,
    calibrate_from_video,
    detect_checkerboard,
    parse_pattern,
    solve_calibration,
)
from vslam.camera import CameraModel


def test_camera_model_scaling_fov_and_profile_roundtrip(tmp_path: Path) -> None:
    cam = CameraModel.from_fov(1280, 720, 60.0, name="test-cam")
    assert cam.K[0, 0] == pytest.approx((1280 / 2.0) / np.tan(np.radians(30.0)))
    assert cam.K[0, 2] == pytest.approx(640.0)
    assert cam.K[1, 2] == pytest.approx(360.0)
    assert cam.metadata["approximate"] is True

    scaled = cam.scale_to(640, 360)
    assert scaled.K[0, 0] == pytest.approx(cam.K[0, 0] / 2.0)
    assert scaled.K[0, 2] == pytest.approx(cam.K[0, 2] / 2.0)
    assert scaled.K[1, 1] == pytest.approx(cam.K[1, 1] / 2.0)
    assert scaled.width == 640 and scaled.height == 360
    assert cam.K[0, 0] != pytest.approx(scaled.K[0, 0])

    with pytest.raises(ValueError):
        cam.scale_to(640, 480)
    cam.check_video_resolution(1920, 1080)
    with pytest.raises(ValueError):
        cam.check_video_resolution(1080, 1920)
    with pytest.raises(ValueError):
        CameraModel.from_fov(640, 480, 0.0)
    with pytest.raises(ValueError):
        CameraModel(
            width=640,
            height=480,
            K=np.array([[500.0, 0, 320], [0, -500.0, 240], [0, 0, 1]]),
            dist=np.zeros(5),
        )
    with pytest.raises(ValueError):
        CameraModel(
            width=640,
            height=480,
            K=np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]]),
            dist=np.zeros(3),
        )

    path = tmp_path / "profiles" / "обычный профиль.json"
    cam.save(path)
    loaded = CameraModel.load(path)
    assert loaded.width == cam.width and loaded.height == cam.height
    assert loaded.name == cam.name
    assert np.allclose(loaded.K, cam.K)
    assert np.allclose(loaded.dist, cam.dist)
    assert loaded.metadata == cam.metadata

    data = json.loads(path.read_text(encoding="utf-8"))
    del data["camera_matrix"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        CameraModel.load(bad)
    with pytest.raises(FileNotFoundError):
        CameraModel.load(tmp_path / "missing.json")
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid calibration JSON"):
        CameraModel.load(bad)


def test_rectifier_identity_and_distortion_valid_mask() -> None:
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    cam = CameraModel(width=640, height=480, K=K, dist=np.zeros(5), name="pinhole")
    rect = cam.create_rectifier(320, 240)
    assert rect.camera.width == 320 and rect.camera.height == 240
    assert rect.camera.K[0, 0] == pytest.approx(250.0)
    assert rect.valid_mask.shape == (240, 320)
    assert rect.valid_mask[120, 160]

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    rectified = rect.rectify(frame)
    assert rectified.shape == frame.shape
    assert np.mean(np.abs(rectified.astype(float) - frame.astype(float))) < 1.0

    # Strong pincushion/barrel distortion should leave invalid border pixels.
    dist_cam = CameraModel(
        width=640, height=480, K=K, dist=np.array([0.4, 0.2, 0.0, 0.0, 0.0]), name="dist"
    )
    dist_rect = dist_cam.create_rectifier(640, 480)
    assert not dist_rect.valid_mask.all()
    assert dist_rect.valid_mask[240, 320]
    out = dist_rect.rectify(rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8))
    assert out.shape == (480, 640, 3)


def _checkerboard_texture(cols: int, rows: int, cell_px: int = 50) -> np.ndarray:
    board = np.zeros(((rows + 1) * cell_px, (cols + 1) * cell_px), dtype=np.uint8)
    for y in range(rows + 1):
        for x in range(cols + 1):
            board[y * cell_px : (y + 1) * cell_px, x * cell_px : (x + 1) * cell_px] = (
                240 if (x + y) % 2 == 0 else 15
            )
    return board


def _render_checkerboard_views(
    cols: int, rows: int, square_mm: float, K: np.ndarray, seed: int = 0
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    width = int(round(2 * K[0, 2]))
    height = int(round(2 * K[1, 2]))
    obj = build_object_grid(cols, rows, square_mm / 1000.0)
    cell_px = 50
    board = _checkerboard_texture(cols, rows, cell_px)
    tex = np.stack(
        [
            (obj[:, 0] / (square_mm / 1000.0) + 1.0) * cell_px,
            (obj[:, 1] / (square_mm / 1000.0) + 1.0) * cell_px,
        ],
        axis=1,
    ).astype(np.float32)
    rng = np.random.default_rng(seed)
    images: list[np.ndarray] = []
    objs: list[np.ndarray] = []
    img_pts: list[np.ndarray] = []
    # Generate random gently tilted board poses that keep all corners visible.
    for _ in range(200):
        rvec = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-0.4, 0.4)])
        tvec = np.array(
            [
                rng.uniform(-0.18, 0.18),
                rng.uniform(-0.14, 0.14),
                rng.uniform(0.55, 0.9),
            ]
        )
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, np.zeros(5))
        proj = proj.reshape(-1, 2)
        if (
            proj[:, 0].min() < 25
            or proj[:, 0].max() > width - 25
            or proj[:, 1].min() < 25
            or proj[:, 1].max() > height - 25
        ):
            continue
        H, _ = cv2.findHomography(tex, proj)
        if H is None:
            continue
        img = cv2.warpPerspective(board, H, (width, height), borderValue=128)
        img = cv2.GaussianBlur(img, (3, 3), 0.5)
        corners = detect_checkerboard(img, cols, rows)
        if corners is None:
            continue
        images.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        objs.append(obj.copy())
        img_pts.append(corners)
        if len(images) >= 6:
            break
    return images, objs, img_pts


def test_parse_pattern_and_object_grid() -> None:
    assert parse_pattern("9x6") == (9, 6)
    assert parse_pattern("7X5") == (7, 5)
    assert parse_pattern("7,5") == (7, 5)
    with pytest.raises(ValueError):
        parse_pattern("2x2")
    with pytest.raises(ValueError):
        parse_pattern("bad")
    grid = build_object_grid(9, 6, 0.025)
    assert grid.shape == (54, 3)
    assert grid[:, 2].max() == 0.0
    assert grid[:, 0].max() == pytest.approx(8 * 0.025)
    assert grid[:, 1].max() == pytest.approx(5 * 0.025)


def test_checkerboard_detection_and_calibration_solver() -> None:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    images, objpoints, imgpoints = _render_checkerboard_views(9, 6, 25.0, K, seed=5)
    assert len(images) >= 4
    assert detect_checkerboard(images[0], 9, 6) is not None
    assert detect_checkerboard(np.full((240, 320), 128, dtype=np.uint8), 9, 6) is None

    result = solve_calibration(objpoints, imgpoints, (640, 480), name="synthetic", min_views=3)
    assert result.num_views == len(objpoints)
    assert result.rms_px < 1.0
    assert result.camera.width == 640 and result.camera.height == 480
    assert result.camera.name == "synthetic"
    assert 0.7 * K[0, 0] < result.camera.K[0, 0] < 1.3 * K[0, 0]
    assert abs(result.camera.K[0, 2] - K[0, 2]) < 60.0

    from_images = calibrate_from_images(images, "9x6", 25.0, name="from-images", min_views=3)
    assert from_images.rms_px < 1.0
    assert from_images.camera.name == "from-images"

    with pytest.raises(ValueError):
        calibrate_from_images([np.zeros((240, 320, 3), dtype=np.uint8)], "9x6", 25.0)
    with pytest.raises(ValueError):
        solve_calibration(objpoints[:2], imgpoints[:2], (640, 480))
    with pytest.raises(ValueError):
        solve_calibration(objpoints, imgpoints, (640, 480), min_views=20)


def test_calibrate_from_video_samples_frames(tmp_path: Path) -> None:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    images, _objpoints, _imgpoints = _render_checkerboard_views(9, 6, 25.0, K, seed=5)
    video_path = tmp_path / "checkerboard clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (640, 480))
    assert writer.isOpened()
    for image in images:
        writer.write(image)
    writer.release()

    result = calibrate_from_video(video_path, "9x6", 25.0, "video-cam", sample_fps=5.0, min_views=3)
    assert result.num_views >= 4
    assert result.rms_px < 1.0
    assert result.camera.width == 640 and result.camera.height == 480
    assert result.camera.name == "video-cam"
    assert result.camera.metadata["pattern_cols"] == 9
    assert result.camera.metadata["pattern_rows"] == 6
    assert result.camera.metadata["square_mm"] == 25.0

    blank_video = tmp_path / "blank.mp4"
    writer = cv2.VideoWriter(str(blank_video), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (640, 480))
    for _ in range(3):
        writer.write(np.full((480, 640, 3), 128, dtype=np.uint8))
    writer.release()
    with pytest.raises(ValueError, match="no 9x6 checkerboard"):
        calibrate_from_video(blank_video, "9x6", 25.0, "blank", min_views=3)
