from __future__ import annotations

import numpy as np
import pytest

from vslam.camera import CameraModel
from vslam.config import SlamConfig
from vslam.slam.engine import SlamEngine
from vslam.synth import (
    align_trajectory_sim3,
    generate_scene,
    look_at_pose,
    synthetic_loop_sequence,
)


def _camera_for_scene(scene) -> CameraModel:
    return CameraModel(
        width=scene.width,
        height=scene.height,
        K=scene.K,
        dist=np.zeros(5),
        name="synthetic",
        rms_px=0.0,
    )


def _run_frames(
    engine: SlamEngine,
    frames: list[np.ndarray],
    times: np.ndarray,
    blank_indices: set[int] | None = None,
) -> list:
    blank_indices = blank_indices or set()
    results = []
    for i, frame in enumerate(frames):
        if i in blank_indices:
            image = np.full_like(frame, 127)
            results.append(engine.process_frame(i, float(times[i]), image))
        else:
            results.append(engine.process_frame(i, float(times[i]), frame))
    return results


def _trajectory_error(engine: SlamEngine, poses: np.ndarray) -> dict:
    rows = engine.trajectory_rows()
    assert rows, "expected at least one trajectory row"
    est = np.stack([row.T_wc[:3, 3] for row in rows], axis=0)
    gt = np.stack([poses[row.frame_index, :3, 3] for row in rows], axis=0)
    return align_trajectory_sim3(est, gt)


@pytest.fixture(scope="module")
def loop_fixture():
    scene, poses, times = synthetic_loop_sequence(num_frames=80, width=640, height=480, seed=0)
    frames = [scene.render(poses[i]) for i in range(len(poses))]
    camera = _camera_for_scene(scene)
    configs = {}
    results = {}
    for loop_enabled in (True, False):
        cfg = SlamConfig(
            process_width=640,
            max_features=220,
            local_ba_enabled=True,
            local_ba_interval=3,
            local_ba_max_iters=15,
            loop_enabled=loop_enabled,
        )
        engine = SlamEngine(camera, cfg)
        results[loop_enabled] = _run_frames(engine, frames, times)
        configs[loop_enabled] = engine
    return {
        "scene": scene,
        "poses": poses,
        "times": times,
        "frames": frames,
        "camera": camera,
        "on": configs[True],
        "off": configs[False],
        "on_results": results[True],
        "off_results": results[False],
    }


def test_synthetic_end_to_end_tracks_loops_closes_and_bounds_drift(loop_fixture) -> None:
    engine = loop_fixture["on"]
    poses = loop_fixture["poses"]
    results = loop_fixture["on_results"]
    summary = engine.summary()

    assert summary["init_successes"] == 1
    assert summary["init_success_frame"] is not None and summary["init_success_frame"] <= 8
    assert summary["frames_lost"] == 0
    assert summary["keyframes"] >= 10
    assert summary["map_points"] >= 300
    assert summary["loop_closures"] >= 1
    assert summary["local_ba_runs"] >= 1
    assert summary["local_ba_successes"] >= 1

    loop_events = summary["loop_events"]
    assert loop_events
    assert all(ev["graph_cost_after"] <= ev["graph_cost_before"] + 1e-12 for ev in loop_events)
    assert any(res.loop_closed for res in results)
    assert any(res.status == "initialized" for res in results[:8])
    assert sum(1 for res in results if res.status == "tracked") >= 70

    metrics = _trajectory_error(engine, poses)
    assert metrics["ate_rmse"] < 0.15
    assert metrics["relative_ate"] < 0.03
    assert metrics["ate_max"] < 0.4
    assert 0.05 < metrics["scale"] < 10.0

    # First emitted pose is the world origin and scale is arbitrary but consistent.
    rows = engine.trajectory_rows()
    assert rows[0].frame_index == 0
    assert np.linalg.norm(rows[0].T_wc[:3, 3]) < 1e-9
    assert np.allclose(rows[0].T_wc[3], [0.0, 0.0, 0.0, 1.0])

    # Loop closure measurably reduces trajectory drift compared with the same run
    # with loop detection disabled.
    off_metrics = _trajectory_error(loop_fixture["off"], poses)
    assert metrics["ate_rmse"] < off_metrics["ate_rmse"] * 0.9
    assert engine.summary()["loop_closures"] > loop_fixture["off"].summary()["loop_closures"]


def test_pure_rotation_sequence_never_falsely_initializes() -> None:
    scene = generate_scene(seed=1, width=640, height=480, num_points=180)
    camera = _camera_for_scene(scene)
    cfg = SlamConfig(
        process_width=480,
        max_features=200,
        local_ba_enabled=False,
        loop_enabled=False,
    )
    engine = SlamEngine(camera, cfg)
    results = []
    for i in range(30):
        theta = np.radians(-25.0 + 50.0 * i / 29.0)
        target = np.array([5.5 * np.tan(theta), 0.0, 5.5])
        T_wc = look_at_pose(np.zeros(3), target)
        results.append(engine.process_frame(i, i / 30.0, scene.render(T_wc)))
    summary = engine.summary()
    assert summary["init_successes"] == 0
    assert summary["frames_initializing"] == 30
    assert summary["keyframes"] == 0
    assert summary["map_points"] == 0
    assert all(res.status == "initializing" for res in results)
    assert engine.trajectory_rows() == []


def test_fixed_seed_is_deterministic_across_runs() -> None:
    scene, poses, times = synthetic_loop_sequence(num_frames=34, width=320, height=240, seed=0)
    camera = _camera_for_scene(scene)
    frames = [scene.render(poses[i]) for i in range(len(poses))]

    def run_once() -> SlamEngine:
        cfg = SlamConfig(
            process_width=320,
            max_features=160,
            local_ba_enabled=True,
            local_ba_interval=2,
            local_ba_max_iters=10,
            loop_enabled=False,
        )
        engine = SlamEngine(camera, cfg)
        _run_frames(engine, frames, times)
        return engine

    first = run_once()
    second = run_once()
    rows_a = first.trajectory_rows()
    rows_b = second.trajectory_rows()
    assert len(rows_a) == len(rows_b) and len(rows_a) > 0
    assert [row.frame_index for row in rows_a] == [row.frame_index for row in rows_b]
    for a, b in zip(rows_a, rows_b, strict=True):
        assert a.status == b.status and a.is_keyframe == b.is_keyframe
        np.testing.assert_allclose(a.T_wc, b.T_wc, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(
        first.map.points_array(), second.map.points_array(), atol=1e-9, rtol=1e-9
    )
    assert first.summary()["keyframes"] == second.summary()["keyframes"]
    assert first.summary()["loop_events"] == second.summary()["loop_events"]


def test_lost_state_relocalizes_with_orb_pnp() -> None:
    scene, poses, times = synthetic_loop_sequence(num_frames=36, width=320, height=240, seed=0)
    camera = _camera_for_scene(scene)
    frames = [scene.render(poses[i]) for i in range(len(poses))]
    cfg = SlamConfig(
        process_width=320,
        max_features=180,
        local_ba_enabled=False,
        loop_enabled=False,
        reloc_min_matches=10,
        reloc_min_inliers=8,
    )
    engine = SlamEngine(camera, cfg)
    # Blank frames force tracking failure and a lost state; the next real frame
    # must relocalize against existing keyframes rather than restart.
    results = _run_frames(engine, frames, times, blank_indices={7, 8})
    summary = engine.summary()
    assert summary["init_successes"] == 1
    assert summary["frames_lost"] >= 1
    assert summary["frames_relocalized"] >= 1
    assert any(res.status == "lost" for res in results)
    assert any(res.status == "relocalized" for res in results)
    reloc_results = [res for res in results if res.status == "relocalized"]
    assert reloc_results[0].keyframe_inserted
    assert reloc_results[0].T_wc is not None
    assert np.isfinite(reloc_results[0].T_wc).all()
    assert engine.state == "tracking"
    # After relocalization, tracking continues on later frames.
    later = [res.status for res in results[8:]]
    assert "tracked" in later
