from __future__ import annotations

import numpy as np
import pytest

from vslam.geometry import Sim3, pose_from_rt, project_points, so3_exp
from vslam.slam.features import hash_bow_words, match_orb
from vslam.slam.local_ba import run_local_ba
from vslam.slam.loop import (
    PlaceRecognitionDB,
    PoseGraphEdge,
    apply_loop_correction,
    estimate_loop_sim3,
    optimize_pose_graph,
)
from vslam.slam.map import Map
from vslam.synth import look_at_pose


def test_hashed_bow_words_and_place_recognition_db() -> None:
    assert hash_bow_words(np.zeros((0, 32), dtype=np.uint8)).shape == (0,)
    rng = np.random.default_rng(0)
    desc = rng.integers(0, 256, size=(20, 32), dtype=np.uint8)
    words = hash_bow_words(desc)
    assert words.ndim == 1 and words.size > 0
    assert np.all(np.diff(words) > 0)
    assert np.array_equal(words, hash_bow_words(desc))
    subset_words = hash_bow_words(desc[:5])
    assert subset_words.size > 0
    assert np.isin(subset_words, words).all()

    db = PlaceRecognitionDB()
    assert db.num_keyframes == 0
    assert db.query(words) == []
    db.add(0, np.array([1, 2, 3, 4]))
    db.add(1, np.array([2, 3, 4, 5]))
    db.add(2, np.array([10, 11, 12]))
    assert db.num_keyframes == 3
    ranked = db.query(np.array([2, 3, 4]), top_k=2)
    assert len(ranked) == 2
    assert {kid for _, kid in ranked} == {0, 1}
    assert ranked[0][0] == pytest.approx(ranked[1][0])
    assert [kid for _, kid in db.query(np.array([2, 3]), exclude={0})] == [1]
    assert db.query(np.array([99])) == []
    assert db.query(np.zeros((0,), dtype=np.int64)) == []


def test_match_orb_ratio_test() -> None:
    rng = np.random.default_rng(42)
    d1 = rng.integers(0, 256, size=(30, 32), dtype=np.uint8)
    d2 = rng.integers(0, 256, size=(50, 32), dtype=np.uint8)
    for i in range(8):
        d2[i + 5] = d1[i]
    pairs = match_orb(d1, d2, ratio=0.75, max_distance=64.0)
    assert pairs.ndim == 2 and pairs.shape[1] == 2
    assert len(pairs) >= 6
    found = {(int(a), int(b)) for a, b in pairs}
    for i in range(8):
        assert (i, i + 5) in found
    assert match_orb(d1, d2[:1]).shape == (0, 2)
    assert match_orb(np.zeros((0, 32), dtype=np.uint8), d2).shape == (0, 2)


def test_estimate_loop_sim3_recovers_aligning_similarity_with_outliers() -> None:
    rng = np.random.default_rng(42)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    T_old = np.eye(4)
    T_phys = look_at_pose(np.array([0.6, 0.05, 0.0]), np.array([0.0, 0.0, 5.0]))
    R_s = so3_exp(np.array([0.05, -0.12, 0.03]))
    t_s = np.array([0.15, -0.08, 0.04])
    s_true = 1.08
    S_gt = Sim3.from_rt(s_true, R_s, t_s)
    # Camera pose in the drifted current frame whose projection matches T_phys
    # after the world is mapped through S_gt.
    R_c = R_s.T @ T_phys[:3, :3]
    t_c = (1.0 / s_true) * (R_s.T @ (T_phys[:3, 3] - t_s))
    T_c = pose_from_rt(R_c, t_c)

    selected: list[np.ndarray] = []
    for _ in range(3000):
        p = np.array([rng.uniform(-2, 2), rng.uniform(-1.5, 1.5), rng.uniform(4, 8)])
        uv1, z1 = project_points(K, T_old, p.reshape(1, 3))
        uv2, z2 = project_points(K, T_phys, p.reshape(1, 3))
        if z1[0] <= 0 or z2[0] <= 0:
            continue
        if not (20 < uv1[0, 0] < 620 and 20 < uv1[0, 1] < 460):
            continue
        if not (20 < uv2[0, 0] < 620 and 20 < uv2[0, 1] < 460):
            continue
        selected.append(p)
        if len(selected) >= 80:
            break
    p_old = np.stack(selected)
    p_cur = S_gt.inverse().apply(p_old)
    p2_old, _ = project_points(K, T_old, p_old)
    p2_cur, _ = project_points(K, T_c, p_cur)
    p2_cur = p2_cur + rng.normal(0.0, 0.5, size=p2_cur.shape)
    # Corrupt 10 matches with random wrong correspondences.
    p_cur_bad = p_cur.copy()
    p2_cur_bad = p2_cur.copy()
    perm = rng.permutation(len(p_cur))
    p_cur_bad[:10] = p_cur[perm[:10]]
    p2_cur_bad[:10] = p2_cur[perm[:10]]

    ver = estimate_loop_sim3(
        p2_cur_bad,
        p2_old,
        p_cur_bad,
        p_old,
        K,
        min_matches=12,
        min_pairs=10,
        min_inliers=10,
        threshold_scale=0.08,
        ransac_iters=400,
        seed=1,
    )
    assert ver is not None
    assert ver.num_inliers >= 55
    assert ver.median_residual < 0.05
    S_est = ver.sim3_current_to_old
    assert S_est.s == pytest.approx(s_true, rel=1e-4)
    rot_err = np.degrees(np.arccos(np.clip((np.trace(S_est.R.T @ S_gt.R) - 1) / 2, -1, 1)))
    assert rot_err < 0.05
    assert np.linalg.norm(S_est.t - S_gt.t) < 1e-3

    too_few = estimate_loop_sim3(
        p2_cur_bad[:5], p2_old[:5], p_cur_bad[:5], p_old[:5], K, min_matches=12, min_pairs=10
    )
    assert too_few is None


def test_pose_graph_optimization_removes_drift_and_closes_loop() -> None:
    n = 8
    gt: list[Sim3] = []
    for i in range(n):
        theta = 2.0 * np.pi * 0.85 * i / (n - 1)
        center = np.array([2.0 * np.sin(theta), 0.1 * np.sin(2 * theta), 1.0 - np.cos(theta)])
        gt.append(Sim3.from_pose(look_at_pose(center, np.array([0.0, 0.0, 5.0]))))
    edges = []
    for i in range(n - 1):
        edges.append(PoseGraphEdge(i, i + 1, gt[i].inverse().compose(gt[i + 1])))
    edges.append(PoseGraphEdge(0, n - 1, gt[0].inverse().compose(gt[n - 1]), is_loop=True))

    initial = [gt[0]]
    drift = Sim3.from_rt(1.0, so3_exp(np.array([0.0, 0.015, 0.0])), np.array([0.04, 0.0, 0.0]))
    for i in range(1, n):
        initial.append(initial[-1].compose(edges[i - 1].measurement).compose(drift))
    initial_err = float(np.linalg.norm(initial[-1].t - gt[-1].t))
    assert initial_err > 0.1
    result = optimize_pose_graph(initial, edges, max_iters=40)
    assert result.success
    assert result.final_cost < result.initial_cost * 1e-3
    assert np.allclose(result.poses[0].t, gt[0].t)
    final_err = float(np.linalg.norm(result.poses[-1].t - gt[-1].t))
    assert final_err < 1e-3
    assert all(np.isfinite(p.s) and p.s > 0 for p in result.poses)
    # Loop edge measurement is now satisfied.
    rel = result.poses[0].inverse().compose(result.poses[-1])
    assert np.linalg.norm(rel.t - edges[-1].measurement.t) < 1e-2

    empty = optimize_pose_graph([Sim3.identity()], [])
    assert empty.success and len(empty.poses) == 1
    assert not optimize_pose_graph([], []).success


def test_apply_loop_correction_updates_poses_and_map_points() -> None:
    map_ = Map()
    map_.create_keyframe(0, 0.0, np.eye(4))
    map_.create_keyframe(5, 0.5, pose_from_rt(np.eye(3), np.array([1.0, 0.0, 0.0])))
    map_.create_keyframe(10, 1.0, pose_from_rt(np.eye(3), np.array([2.2, 0.0, 0.0])))
    for kid, xyz in [(0, (0.2, 0.0, 5.0)), (1, (1.2, 0.0, 5.0)), (2, (2.2, 0.0, 5.0))]:
        point = map_.create_point(np.array(xyz), ref_kf_id=kid)
        map_.add_observation(map_.keyframes[kid], point.id, np.array([320.0, 240.0]))

    S = Sim3.from_rt(1.0, np.eye(3), np.array([-2.0, 0.0, 0.0]))
    res = apply_loop_correction(map_, candidate_kf_id=0, current_kf_id=2, sim3_current_to_old=S)
    assert res.success
    assert res.num_keyframes == 3 and res.num_edges == 3
    assert res.final_cost < res.initial_cost
    # Candidate keyframe 0 is anchored.
    assert np.allclose(map_.keyframes[0].T_wc, np.eye(4))
    # Points referenced by the drifted current keyframe were corrected toward old region.
    point2 = map_.points[2].xyz
    assert point2[0] < 2.2
    assert np.isfinite(point2).all()
    # All stored poses are finite SE3 matrices.
    for kf in map_.keyframes:
        assert kf.T_wc.shape == (4, 4)
        assert np.allclose(kf.T_wc[3], [0, 0, 0, 1])
        assert np.isfinite(kf.T_wc).all()

    # A correction that would fail the cost guard or invalid ids is rejected.
    bad = apply_loop_correction(map_, candidate_kf_id=0, current_kf_id=99, sim3_current_to_old=S)
    assert not bad.success


def test_local_ba_reduces_reprojection_and_is_anchored() -> None:
    rng = np.random.default_rng(0)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    map_ = Map()
    true_poses = [
        np.eye(4),
        look_at_pose(np.array([0.4, 0.0, 0.0]), np.array([0.0, 0.0, 5.0])),
        look_at_pose(np.array([0.8, 0.1, 0.0]), np.array([0.0, 0.0, 5.0])),
        look_at_pose(np.array([1.2, 0.0, 0.0]), np.array([0.0, 0.0, 5.0])),
    ]
    for i, T in enumerate(true_poses):
        map_.create_keyframe(i * 5, i * 0.2, T.copy())
    pts = rng.uniform([-1.5, -1.0, 4.0], [1.5, 1.0, 7.0], size=(30, 3))
    for p in pts:
        point = map_.create_point(p, ref_kf_id=0)
        for i, T in enumerate(true_poses):
            uv, _ = project_points(K, T, p.reshape(1, 3))
            map_.add_observation(map_.keyframes[i], point.id, uv[0])
    for i in range(1, 4):
        T = map_.keyframes[i].T_wc.copy()
        T[:3, :3] = so3_exp(rng.normal(0.0, 0.02, 3)) @ T[:3, :3]
        T[:3, 3] += rng.normal(0.0, 0.05, 3)
        map_.keyframes[i].T_wc = T
    for point in map_.points.values():
        point.xyz += rng.normal(0.0, 0.08, 3)
    anchor_before = map_.keyframes[0].T_wc.copy()

    result = run_local_ba(map_, K, [0, 1, 2, 3], max_iters=20, min_observations=12)
    assert result is not None and result.success
    assert result.initial_cost > 1.0
    assert result.final_cost < result.initial_cost * 0.01
    assert np.allclose(map_.keyframes[0].T_wc, anchor_before)
    assert np.all(np.isfinite(p.xyz) for p in map_.points.values())

    assert run_local_ba(map_, K, [0]) is None
    assert run_local_ba(Map(), K, [0, 1]) is None
