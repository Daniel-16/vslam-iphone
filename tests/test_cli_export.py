from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from vslam.cli import main
from vslam.synth import write_synthetic_video


def _make_clip(tmp_path: Path, num_frames: int = 40, width: int = 320, height: int = 240):
    clip_dir = tmp_path / "世界 clip"
    clip_dir.mkdir(parents=True, exist_ok=True)
    info = write_synthetic_video(
        clip_dir / "input clip.mp4",
        num_frames=num_frames,
        width=width,
        height=height,
        fps=30.0,
        seed=0,
    )
    profile_path = clip_dir / "profile.json"
    info["camera"].save(profile_path)
    config_path = clip_dir / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "local_ba_enabled": False,
                "loop_enabled": False,
                "max_features": 200,
                "annotated_fps": 30.0,
            }
        ),
        encoding="utf-8",
    )
    return info, profile_path, config_path


def test_cli_run_writes_all_documented_outputs(tmp_path: Path, capsys) -> None:
    info, profile_path, config_path = _make_clip(tmp_path)
    out_dir = tmp_path / "runs" / "room 1"
    rc = main(
        [
            "run",
            "--video",
            info["video"],
            "--calibration",
            str(profile_path),
            "--out",
            str(out_dir),
            "--width",
            "320",
            "--config",
            str(config_path),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    payload = json.loads(captured.out)
    assert payload["success"] is True
    assert payload["trajectory_rows"] > 0

    expected = [
        "trajectory.csv",
        "map.ply",
        "summary.json",
        "run_config.json",
        "tracking.mp4",
        "map.png",
        "map.npz",
    ]
    for name in expected:
        path = out_dir / name
        assert path.exists() and path.stat().st_size > 0, name

    with (out_dir / "trajectory.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == payload["trajectory_rows"]
    assert {"frame_index", "timestamp", "tx", "ty", "tz", "qx", "qy", "qz", "qw"} <= set(rows[0])

    ply_text = (out_dir / "map.ply").read_text(encoding="ascii")
    assert ply_text.startswith("ply\n")
    assert "element vertex" in ply_text
    npz = np.load(out_dir / "map.npz")
    assert set(npz.files) == {"points", "keyframe_poses", "keyframe_frame_indices"}
    assert npz["points"].ndim == 2 and npz["points"].shape[1] == 3

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["success"] is True
    assert summary["calibration"]["type"] == "profile"
    assert summary["engine"]["keyframes"] >= 2
    assert summary["engine"]["map_points"] > 0
    run_config = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    assert run_config["video"] == str(Path(info["video"]))
    assert run_config["processing_size"] == [320, 240]

    video = cv2.VideoCapture(str(out_dir / "tracking.mp4"))
    assert video.isOpened()
    assert video.get(cv2.CAP_PROP_FRAME_COUNT) > 0
    ok, frame = video.read()
    video.release()
    assert ok and frame is not None and frame.shape[0] > 0

    # map.png is a real PNG file.
    png = cv2.imread(str(out_dir / "map.png"))
    assert png is not None and png.size > 0


def test_cli_probe_and_approx_fov_warning(tmp_path: Path, capsys) -> None:
    info, _profile_path, config_path = _make_clip(tmp_path, num_frames=20)
    rc = main(["probe", info["video"]])
    captured = capsys.readouterr()
    assert rc == 0
    probed = json.loads(captured.out)
    assert probed["width"] == 320 and probed["height"] == 240
    assert probed["rotation_deg"] == 0

    out_dir = tmp_path / "approx run"
    rc = main(
        [
            "run",
            "--video",
            info["video"],
            "--approx-fov-deg",
            "60",
            "--out",
            str(out_dir),
            "--width",
            "320",
            "--no-video",
            "--config",
            str(config_path),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "approximate horizontal FOV" in captured.err
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["calibration"]["type"] == "approx_fov"
    assert any("approximate horizontal FOV" in w for w in summary["warnings"])
    assert not (out_dir / "tracking.mp4").exists()

    rc = main(
        [
            "run",
            "--video",
            str(tmp_path / "missing.mp4"),
            "--approx-fov-deg",
            "60",
            "--out",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert "ERROR:" in captured.err


def test_cli_version_and_bad_arguments(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    output = capsys.readouterr()
    assert "vslam" in (output.out + output.err)

    with pytest.raises(SystemExit) as excinfo:
        main(["run", "--video", "x.mp4", "--out", "out"])
    assert excinfo.value.code == 2
