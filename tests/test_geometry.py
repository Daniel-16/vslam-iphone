from __future__ import annotations

import numpy as np
import pytest

from vslam.geometry import (
    Sim3,
    camera_center,
    get_parallax_angle_deg,
    initialize_two_view,
    parallax_angles_deg,
    pose_from_rt,
    pose_inverse,
    project_points,
    relative_pose,
    rotation_angle_deg,
    sim3_between,
    so3_exp,
    so3_log,
    solve_pnp,
    transform_points,
    translation_norm,
    triangulate_points,
    umeyama,
    umeyama_ransac,
    world_to_camera,
)
from vslam.synth import look_at_pose


def test_se3_helpers_roundtrip_and_conventions() -> None:
    R = so3_exp(np.array([0.2, -0.3, 0.1]))
    t = np.array([1.5, -0.2, 3.0])
    T = pose_from_rt(R, t)
    assert np.allclose(T[:3, :3], R)
    assert np.allclose(T[:3, 3], t)
    assert np.allclose(so3_exp(so3_log(R)), R)
    assert translation_norm(T, T) == 0.0
    assert rotation_angle_deg(np.eye(3)) == pytest.approx(0.0, abs=1e-7)
    assert np.allclose(pose_inverse(T) @ T, np.eye(4))
    assert np.allclose(camera_center(T), t)

    pts = np.array([[0.0, 0.0, 2.0], [0.4, -0.3, 4.0]])
    world = transform_points(T, pts)
    assert np.allclose(world, pts @ R.T + t)
    assert np.allclose(world_to_camera(T, world), pts)

    T2 = pose_from_rt(so3_exp(np.array([0.0, 0.1, 0.0])), np.array([0.2, 0.0, 0.1]))
    rel = relative_pose(T, T2)
    assert np.allclose(rel, pose_inverse(T) @ T2)


def test_sim3_compose_inverse_params_and_between() -> None:
    S = Sim3.from_rt(1.7, so3_exp(np.array([0.1, 0.2, -0.15])), np.array([0.5, -0.3, 1.1]))
    pts = np.array([[1.0, 2.0, 3.0], [-0.5, 0.2, 1.0]])
    back = S.inverse().apply(S.apply(pts))
    assert np.allclose(back, pts, atol=1e-9)
    ident = S.compose(S.inverse())
    assert ident.s == pytest.approx(1.0)
    assert np.allclose(ident.R, np.eye(3), atol=1e-9)
    assert np.allclose(ident.t, np.zeros(3), atol=1e-9)
    assert Sim3.from_params(S.to_params()).s == pytest.approx(S.s)
    assert np.allclose(Sim3.from_params(S.to_params()).t, S.t)
    assert np.allclose(Sim3.identity().apply(pts), pts)

    S2 = Sim3.from_rt(0.8, so3_exp(np.array([-0.05, 0.03, 0.1])), np.array([-0.2, 0.4, 0.0]))
    rel = sim3_between(S, S2)
    assert np.allclose(rel.apply(pts), S.inverse().compose(S2).apply(pts))
    assert np.allclose(S.compose(rel).apply(pts), S2.apply(pts))
    with pytest.raises(ValueError):
        Sim3.from_rt(0.0, np.eye(3), np.zeros(3))
    with pytest.raises(ValueError):
        Sim3.from_rt(float("nan"), np.eye(3), np.zeros(3))


def test_umeyama_recovers_similarity_and_ransac_handles_outliers() -> None:
    rng = np.random.default_rng(1)
    src = rng.normal(size=(40, 3)) * np.array([1.0, 0.7, 1.5])
    S_true = Sim3.from_rt(1.35, so3_exp(np.array([0.2, -0.1, 0.3])), np.array([0.4, -0.5, 0.2]))
    dst = S_true.apply(src)
    S_est = umeyama(src, dst)
    assert S_est.s == pytest.approx(S_true.s, rel=1e-8)
    assert np.allclose(S_est.R, S_true.R, atol=1e-8)
    assert np.allclose(S_est.t, S_true.t, atol=1e-8)

    dst_out = dst.copy()
    dst_out[:8] += rng.normal(0.0, 3.0, size=(8, 3))
    S_r, mask = umeyama_ransac(src, dst_out, threshold=0.05, max_iters=400, min_inliers=10, seed=3)
    assert S_r is not None
    assert int(mask.sum()) >= 30
    assert S_r.s == pytest.approx(1.35, rel=0.01)
    with pytest.raises(ValueError):
        umeyama(src[:2], dst[:2])
    with pytest.raises(ValueError):
        umeyama(np.zeros((5, 3)), np.ones((5, 3)))
    S_none, empty = umeyama_ransac(src[:2], dst[:2], threshold=0.1)
    assert S_none is None and not empty.any()


def test_triangulation_projection_and_parallax() -> None:
    K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    T1 = np.eye(4)
    T2 = look_at_pose(np.array([0.6, 0.05, 0.0]), np.array([0.0, 0.0, 5.0]))
    pts = np.array([[0.0, 0.0, 5.0], [0.8, -0.4, 4.0], [-0.7, 0.5, 6.0]])
    p1, z1 = project_points(K, T1, pts)
    p2, z2 = project_points(K, T2, pts)
    assert np.all(z1 > 0) and np.all(z2 > 0)

    tri, valid, reproj = triangulate_points(T1, T2, p1, p2, K)
    assert valid.all()
    assert np.allclose(tri, pts, atol=1e-6)
    assert np.all(reproj < 1e-6)

    par = parallax_angles_deg(T1, T2, pts)
    assert np.all(par > 3.0)
    assert get_parallax_angle_deg(T1, T2, pts[0]) == pytest.approx(float(par[0]))
    assert parallax_angles_deg(T1, T1, pts)[0] < 1e-6

    # Points behind the cameras must be rejected.
    pts_bad = np.array([[-0.2, 0.0, -1.0]])
    pb1, _ = project_points(K, T1, pts_bad)
    pb2, _ = project_points(K, T2, pts_bad)
    _, valid_bad, _ = triangulate_points(T1, T2, pb1, pb2, K)
    assert not valid_bad.any()
    empty_pts, empty_valid, empty_err = triangulate_points(
        T1, T2, np.zeros((0, 2)), np.zeros((0, 2)), K
    )
    assert empty_pts.shape == (0, 3) and empty_valid.shape == (0,) and empty_err.shape == (0,)


def _visible_correspondences(
    K: np.ndarray, T1: np.ndarray, T2: np.ndarray, n: int = 140, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    width = int(round(2 * K[0, 2]))
    height = int(round(2 * K[1, 2]))
    pts1: list[np.ndarray] = []
    pts2: list[np.ndarray] = []
    world: list[np.ndarray] = []
    for _ in range(n * 200):
        P = np.array([rng.uniform(-2.5, 2.5), rng.uniform(-1.8, 1.8), rng.uniform(3.5, 9.0)])
        uv1, z1 = project_points(K, T1, P.reshape(1, 3))
        uv2, z2 = project_points(K, T2, P.reshape(1, 3))
        if z1[0] <= 0.2 or z2[0] <= 0.2:
            continue
        x1, y1 = uv1[0]
        x2, y2 = uv2[0]
        if not (10 < x1 < width - 10 and 10 < y1 < height - 10):
            continue
        if not (10 < x2 < width - 10 and 10 < y2 < height - 10):
            continue
        pts1.append(uv1[0])
        pts2.append(uv2[0])
        world.append(P)
        if len(pts1) >= n:
            break
    return np.stack(pts1), np.stack(pts2), np.stack(world)


def test_initialize_two_view_recovers_pnp_pose_and_points() -> None:
    K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    T1 = np.eye(4)
    T2 = look_at_pose(np.array([0.8, 0.1, 0.0]), np.array([0.0, 0.0, 5.0]))
    p1, p2, _ = _visible_correspondences(K, T1, T2)
    res = initialize_two_view(p1, p2, K, min_points=50, min_parallax_deg=1.0, max_reproj_px=2.0)
    assert res is not None
    assert res.points_world.shape[0] >= 50
    assert np.allclose(res.T_wc1, np.eye(4))
    assert np.linalg.norm(res.T_wc2[:3, 3]) == pytest.approx(1.0, abs=1e-6)
    # Rotation should match the true relative camera rotation (translation is normalized).
    assert rotation_angle_deg(res.T_wc2[:3, :3].T @ T2[:3, :3]) < 2.0
    assert np.all(res.reproj_px <= 2.0)
    assert np.all(res.parallax_deg >= 1.0)
    assert np.all(res.points_world[:, 2] > 0)


def test_initialize_two_view_rejects_pure_rotation_and_planar_scene() -> None:
    K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
    T_rot = pose_from_rt(so3_exp(np.array([0.0, 0.18, 0.0])), np.zeros(3))
    p1, p2, _ = _visible_correspondences(K, np.eye(4), T_rot, seed=2)
    assert initialize_two_view(p1, p2, K, min_points=30) is None

    # A planar scene admits a homography even with camera translation.
    plane_pts = np.stack(
        [
            np.random.default_rng(3).uniform(-1.5, 1.5, 80),
            np.random.default_rng(4).uniform(-1.0, 1.0, 80),
            np.full(80, 5.0),
        ],
        axis=1,
    )
    T_move = look_at_pose(np.array([0.4, 0.0, 0.0]), np.array([0.0, 0.0, 5.0]))
    pl1, _ = project_points(K, np.eye(4), plane_pts)
    pl2, _ = project_points(K, T_move, plane_pts)
    assert initialize_two_view(pl1, pl2, K, min_points=20) is None


def test_solve_pnp_with_noise_and_outliers() -> None:
    rng = np.random.default_rng(7)
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    T_true = look_at_pose(np.array([0.5, -0.3, 0.2]), np.array([0.0, 0.0, 5.0]))
    obj = np.column_stack(
        [rng.uniform(-1.6, 1.6, 70), rng.uniform(-1.1, 1.1, 70), rng.uniform(4.0, 7.5, 70)]
    )
    img, depth = project_points(K, T_true, obj)
    assert np.all(depth > 0)
    img = img + rng.normal(0.0, 0.25, size=img.shape)
    img[:4] += np.array([80.0, -50.0])
    res = solve_pnp(obj, img, K, reproj_threshold=3.0, iterations=300, min_inliers=20, seed=1)
    assert res is not None
    assert res.inlier_count >= 60
    assert rotation_angle_deg(res.T_wc[:3, :3].T @ T_true[:3, :3]) < 2.0
    assert np.linalg.norm(res.T_wc[:3, 3] - T_true[:3, 3]) < 0.08

    assert solve_pnp(obj[:3], img[:3], K) is None
    assert solve_pnp(obj, np.full_like(img, np.nan), K) is None
