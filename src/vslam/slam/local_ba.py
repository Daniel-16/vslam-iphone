"""Small-window local bundle adjustment using SciPy sparse least squares."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares

from ..geometry.se3 import pose_from_rt, so3_exp, so3_log
from ..slam.map import Map


@dataclass
class LocalBAResult:
    success: bool
    initial_cost: float
    final_cost: float
    num_points: int
    num_keyframes: int
    message: str = ""


def _soft_l1_cost(residual: np.ndarray, f_scale: float) -> float:
    if f_scale <= 0:
        return 0.5 * float(np.sum(residual * residual))
    z = (residual / f_scale) ** 2
    return 0.5 * float(f_scale * f_scale * np.sum(2.0 * (np.sqrt(1.0 + z) - 1.0)))


def run_local_ba(
    map_: Map,
    K: np.ndarray,
    optimized_kf_ids: list[int],
    max_iters: int = 30,
    f_scale: float = 2.0,
    min_observations: int = 12,
    verbose: bool = False,
) -> LocalBAResult | None:
    opt_ids = [int(k) for k in optimized_kf_ids if 0 <= int(k) < len(map_.keyframes)]
    if len(opt_ids) < 2:
        return None
    opt_set = set(opt_ids)
    anchor_id = opt_ids[0]
    anchor_kf = map_.keyframes[anchor_id]
    moving_ids = opt_ids[1:]
    K = np.asarray(K, dtype=float).reshape(3, 3)

    # Points observed by at least one optimized keyframe.
    candidate_pids: set[int] = set()
    for kf_id in opt_ids:
        candidate_pids.update(map_.keyframes[kf_id].points2d.keys())

    fixed_kf_ids = {kf.id for kf in map_.keyframes if kf.id not in opt_set}
    point_ids: list[int] = []
    observations: list[tuple[int, int, np.ndarray]] = []
    point_has_fixed = False
    for pid in sorted(candidate_pids):
        if pid not in map_.points:
            continue
        mp = map_.points[pid]
        obs_items = [(kid, pt) for kid, pt in mp.observations.items() if kid < len(map_.keyframes)]
        if len(obs_items) < 2:
            continue
        in_opt = [kid for kid, _ in obs_items if kid in opt_set]
        in_fixed = [kid for kid, _ in obs_items if kid in fixed_kf_ids]
        if not in_opt:
            continue
        if len(in_opt) < 2 and not in_fixed:
            continue
        point_ids.append(pid)
        if in_fixed:
            point_has_fixed = True
        for kid, pt in obs_items:
            observations.append((kid, pid, np.asarray(pt, dtype=float).reshape(2)))
    if not point_ids:
        return None
    if len(observations) < min_observations:
        return None

    n_moving = len(moving_ids)
    n_points = len(point_ids)
    n_params = n_moving * 6 + n_points * 3
    point_index = {pid: i for i, pid in enumerate(point_ids)}

    # Initial parameter vector
    x0 = np.zeros(n_params, dtype=float)
    init_moving_poses: list[np.ndarray] = []
    for i, kid in enumerate(moving_ids):
        T = map_.keyframes[kid].T_wc
        init_moving_poses.append(T.copy())
        x0[i * 6 : i * 6 + 3] = so3_log(T[:3, :3])
        x0[i * 6 + 3 : i * 6 + 6] = T[:3, 3]
    p_off = n_moving * 6
    for i, pid in enumerate(point_ids):
        x0[p_off + i * 3 : p_off + (i + 1) * 3] = map_.points[pid].xyz

    # Fixed poses (anchor + all fixed keyframes)
    fixed_poses: dict[int, np.ndarray] = {anchor_id: anchor_kf.T_wc.copy()}
    for kid in fixed_kf_ids:
        fixed_poses[kid] = map_.keyframes[kid].T_wc.copy()

    # Precompute observation arrays
    obs_kf = np.array([o[0] for o in observations], dtype=int)
    obs_pid_idx = np.array([point_index[o[1]] for o in observations], dtype=int)
    obs_pt = np.stack([o[2] for o in observations], axis=0)
    obs_moving_slot = np.full(len(observations), -1, dtype=int)
    for si, kid in enumerate(moving_ids):
        obs_moving_slot[obs_kf == kid] = si

    # Gauge residual if no fixed keyframe observes any variable point.
    gauge_pid_idx: int | None = None
    gauge_dist: float | None = None
    if not point_has_fixed:
        # Choose a point with most observations (prefer one observed by anchor)
        counts = [(len(map_.points[pid].observations), pid) for pid in point_ids]
        counts.sort(reverse=True)
        gauge_pid_idx = point_index[counts[0][1]]
        gauge_dist = float(np.linalg.norm(map_.points[counts[0][1]].xyz - anchor_kf.T_wc[:3, 3]))

    n_obs = len(observations)
    n_res = 2 * n_obs + (1 if gauge_pid_idx is not None else 0)

    def decode_poses(x: np.ndarray) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
        poses = {}
        for i, kid in enumerate(moving_ids):
            rvec = x[i * 6 : i * 6 + 3]
            tvec = x[i * 6 + 3 : i * 6 + 6]
            poses[kid] = (so3_exp(rvec), tvec)
        pts = x[p_off:].reshape(n_points, 3)
        return poses, pts

    def residual(x: np.ndarray) -> np.ndarray:
        poses, pts = decode_poses(x)
        res = np.empty(n_res, dtype=float)
        # For each observation project
        for oi in range(n_obs):
            kid = int(obs_kf[oi])
            slot = int(obs_moving_slot[oi])
            if slot >= 0:
                R, t = poses[kid]
            else:
                T = fixed_poses.get(kid)
                if T is None:
                    # Should not happen; fall back to current
                    T = map_.keyframes[kid].T_wc
                R, t = T[:3, :3], T[:3, 3]
            p = pts[obs_pid_idx[oi]]
            pc = R.T @ (p - t)
            z = pc[2]
            if abs(z) < 1e-9:
                z = 1e-9 if z >= 0 else -1e-9
            u = K[0, 0] * pc[0] / z + K[0, 2]
            v = K[1, 1] * pc[1] / z + K[1, 2]
            res[2 * oi] = u - obs_pt[oi, 0]
            res[2 * oi + 1] = v - obs_pt[oi, 1]
        if gauge_pid_idx is not None and gauge_dist is not None:
            p = pts[gauge_pid_idx]
            d = float(np.linalg.norm(p - anchor_kf.T_wc[:3, 3]))
            res[-1] = (d - gauge_dist) * 10.0
        return res

    r0 = residual(x0)
    init_cost = _soft_l1_cost(r0, f_scale)

    # Sparsity pattern
    rows: list[int] = []
    cols: list[int] = []
    for oi in range(n_obs):
        slot = int(obs_moving_slot[oi])
        pid_i = int(obs_pid_idx[oi])
        if slot >= 0:
            base = slot * 6
            pbase = p_off + pid_i * 3
            for rr in (2 * oi, 2 * oi + 1):
                for c in range(base, base + 6):
                    rows.append(rr)
                    cols.append(c)
                for c in range(pbase, pbase + 3):
                    rows.append(rr)
                    cols.append(c)
        else:
            pbase = p_off + pid_i * 3
            for rr in (2 * oi, 2 * oi + 1):
                for c in range(pbase, pbase + 3):
                    rows.append(rr)
                    cols.append(c)
    if gauge_pid_idx is not None:
        rr = n_res - 1
        pbase = p_off + gauge_pid_idx * 3
        for c in range(pbase, pbase + 3):
            rows.append(rr)
            cols.append(c)
    sparsity = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_res, n_params)
    )

    try:
        result = least_squares(
            residual,
            x0,
            jac_sparsity=sparsity,
            method="trf",
            loss="soft_l1" if f_scale > 0 else "linear",
            f_scale=float(f_scale) if f_scale > 0 else 1.0,
            x_scale="jac",
            max_nfev=max(10, int(max_iters) * 2),
            ftol=1e-4,
            xtol=1e-5,
            gtol=1e-4,
        )
    except Exception as exc:
        if verbose:
            print(f"[local_ba] failed: {exc}")
        return None

    if not np.isfinite(result.x).all():
        return None
    r1 = residual(result.x)
    final_cost = _soft_l1_cost(r1, f_scale)
    if not np.isfinite(final_cost) or final_cost > init_cost * 1.001 + 1e-9:
        if verbose:
            print(f"[local_ba] rejected (cost {init_cost:.3f} -> {final_cost:.3f})")
        return LocalBAResult(
            success=False,
            initial_cost=init_cost,
            final_cost=final_cost,
            num_points=n_points,
            num_keyframes=len(opt_ids),
            message=str(result.message),
        )

    poses_opt, pts_opt = decode_poses(result.x)
    # Sanity: reject huge jumps
    max_translation_jump = 0.0
    for kid, (R, t) in poses_opt.items():
        old_T = map_.keyframes[kid].T_wc
        max_translation_jump = max(max_translation_jump, float(np.linalg.norm(t - old_T[:3, 3])))
        if not np.isfinite(t).all() or not np.isfinite(R).all():
            return LocalBAResult(False, init_cost, final_cost, n_points, len(opt_ids), "non-finite")
    # Guard against catastrophic changes (relative to initial window scale)
    if max_translation_jump > 100.0:
        return LocalBAResult(
            success=False,
            initial_cost=init_cost,
            final_cost=final_cost,
            num_points=n_points,
            num_keyframes=len(opt_ids),
            message="jump too large",
        )

    for kid, (R, t) in poses_opt.items():
        map_.keyframes[kid].T_wc = pose_from_rt(R, t)
    for i, pid in enumerate(point_ids):
        xyz = pts_opt[i]
        if np.isfinite(xyz).all() and xyz[2] == xyz[2]:
            map_.points[pid].xyz = xyz.astype(float).copy()

    return LocalBAResult(
        success=True,
        initial_cost=init_cost,
        final_cost=final_cost,
        num_points=n_points,
        num_keyframes=len(opt_ids),
        message=str(result.message),
    )
