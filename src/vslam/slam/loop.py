"""Loop closure: place recognition, Sim3 verification, and pose-graph optimization."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse
from scipy.optimize import least_squares

from ..geometry.se3 import pose_from_rt
from ..geometry.sim3 import Sim3
from ..geometry.umeyama import umeyama_ransac
from .map import Map


class PlaceRecognitionDB:
    """Simple hashed-BoW inverted index for loop candidate retrieval."""

    def __init__(self) -> None:
        self.postings: dict[int, list[int]] = defaultdict(list)
        self.kf_words: dict[int, np.ndarray] = {}

    @property
    def num_keyframes(self) -> int:
        return len(self.kf_words)

    def add(self, kf_id: int, words: np.ndarray) -> None:
        w = np.asarray(words, dtype=np.int64).reshape(-1)
        self.kf_words[int(kf_id)] = w
        for word in np.unique(w):
            self.postings[int(word)].append(int(kf_id))

    def query(
        self, words: np.ndarray, top_k: int = 5, exclude: set[int] | None = None
    ) -> list[tuple[float, int]]:
        w = np.asarray(words, dtype=np.int64).reshape(-1)
        if w.size == 0 or not self.kf_words:
            return []
        exclude = exclude or set()
        n_docs = max(1, len(self.kf_words))
        scores: dict[int, float] = defaultdict(float)
        for word in np.unique(w):
            plist = self.postings.get(int(word))
            if not plist:
                continue
            idf = float(np.log((n_docs + 1.0) / (len(plist) + 0.5)) + 1.0)
            idf = max(0.1, idf)
            for kid in plist:
                if kid in exclude:
                    continue
                scores[kid] += idf
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(float(score), int(kid)) for kid, score in ranked[: max(1, int(top_k))]]


@dataclass
class LoopVerification:
    sim3_current_to_old: Sim3
    inlier_mask: np.ndarray
    num_inliers: int
    num_matches: int
    num_pairs: int
    median_residual: float


def estimate_loop_sim3(
    cur_pts_2d: np.ndarray,
    old_pts_2d: np.ndarray,
    cur_pts_3d: np.ndarray,
    old_pts_3d: np.ndarray,
    K: np.ndarray,
    min_matches: int = 12,
    min_pairs: int = 10,
    min_inliers: int = 10,
    threshold_scale: float = 0.08,
    ransac_iters: int = 300,
    seed: int = 0,
) -> LoopVerification | None:
    """Verify 2D-2D ORB matches geometrically and estimate Sim3 cur->old from 3D pairs."""
    p2_cur = np.asarray(cur_pts_2d, dtype=float).reshape(-1, 2)
    p2_old = np.asarray(old_pts_2d, dtype=float).reshape(-1, 2)
    p3_cur = np.asarray(cur_pts_3d, dtype=float).reshape(-1, 3)
    p3_old = np.asarray(old_pts_3d, dtype=float).reshape(-1, 3)
    n = p2_cur.shape[0]
    if n != p2_old.shape[0] or n != p3_cur.shape[0] or n != p3_old.shape[0]:
        return None
    if n < max(min_matches, 8):
        return None
    finite = (
        np.isfinite(p2_cur).all(axis=1)
        & np.isfinite(p2_old).all(axis=1)
        & np.isfinite(p3_cur).all(axis=1)
        & np.isfinite(p3_old).all(axis=1)
    )
    if int(finite.sum()) < max(min_matches, 8):
        return None
    keep = np.flatnonzero(finite)
    p2_cur = p2_cur[keep]
    p2_old = p2_old[keep]
    p3_cur = p3_cur[keep]
    p3_old = p3_old[keep]
    # Optional essential-matrix geometric filter on 2D matches
    if p2_cur.shape[0] >= 8:
        cv2.setRNGSeed(int(seed))
        try:
            E, mask = cv2.findEssentialMat(
                p2_cur,
                p2_old,
                np.asarray(K, dtype=float).reshape(3, 3),
                method=cv2.RANSAC,
                prob=0.999,
                threshold=2.0,
            )
        except cv2.error:
            E, mask = None, None
        if E is not None and E.shape == (3, 3) and mask is not None:
            m = mask.ravel().astype(bool)
            if int(m.sum()) >= max(min_pairs, 8):
                p2_cur = p2_cur[m]
                p2_old = p2_old[m]
                p3_cur = p3_cur[m]
                p3_old = p3_old[m]
    if p3_cur.shape[0] < max(min_pairs, 3):
        return None
    spread = float(np.median(np.linalg.norm(p3_old - np.median(p3_old, axis=0), axis=1)))
    if not np.isfinite(spread) or spread < 1e-9:
        spread = 1.0
    threshold = max(1e-5, float(threshold_scale) * spread)
    S, inl = umeyama_ransac(
        p3_cur,
        p3_old,
        threshold=threshold,
        max_iters=ransac_iters,
        min_inliers=max(3, min_inliers),
        seed=seed,
    )
    if S is None:
        return None
    inliers = int(inl.sum())
    if inliers < max(3, min_inliers):
        return None
    err = np.linalg.norm(S.apply(p3_cur[inl]) - p3_old[inl], axis=1)
    return LoopVerification(
        sim3_current_to_old=S,
        inlier_mask=inl,
        num_inliers=inliers,
        num_matches=int(n),
        num_pairs=int(p3_cur.shape[0]),
        median_residual=float(np.median(err)) if err.size else 0.0,
    )


@dataclass
class PoseGraphEdge:
    i: int
    j: int
    measurement: Sim3
    is_loop: bool = False


@dataclass
class PoseGraphResult:
    success: bool
    poses: list[Sim3]
    initial_cost: float
    final_cost: float
    message: str = ""


def _normalize_scale_bounds(poses: list[Sim3], lo: float = 1e-3, hi: float = 1e3) -> bool:
    for p in poses:
        if not np.isfinite(p.s) or not (lo <= p.s <= hi):
            return False
        if not np.isfinite(p.t).all() or not np.isfinite(p.R).all():
            return False
    return True


def optimize_pose_graph(
    initial_poses: list[Sim3],
    edges: list[PoseGraphEdge],
    max_iters: int = 50,
    f_scale: float = 0.1,
    fix_index: int = 0,
) -> PoseGraphResult:
    """Sim3 pose graph optimization using SciPy robust least squares."""
    n_vertices = len(initial_poses)
    if n_vertices == 0:
        return PoseGraphResult(False, [], 0.0, 0.0, "no vertices")
    if not edges:
        return PoseGraphResult(True, list(initial_poses), 0.0, 0.0, "no edges")
    free_indices = [i for i in range(n_vertices) if i != fix_index]
    slot_of = {vid: slot for slot, vid in enumerate(free_indices)}
    n_params = 7 * len(free_indices)
    x0 = (
        np.concatenate([initial_poses[i].to_params() for i in free_indices])
        if free_indices
        else np.zeros(0)
    )

    def poses_from_x(x: np.ndarray) -> list[Sim3]:
        out = list(initial_poses)
        for vid, slot in slot_of.items():
            out[vid] = Sim3.from_params(x[slot * 7 : slot * 7 + 7])
        return out

    def residual(x: np.ndarray) -> np.ndarray:
        poses = poses_from_x(x)
        res = np.empty(7 * len(edges), dtype=float)
        for ei, edge in enumerate(edges):
            pi = poses[edge.i]
            pj = poses[edge.j]
            predicted = pi.inverse().compose(pj)
            error = edge.measurement.inverse().compose(predicted)
            res[ei * 7 : (ei + 1) * 7] = error.residual_vector()
        return res

    r0 = residual(x0)
    init_cost = float(0.5 * np.sum(r0 * r0))

    # Sparsity pattern: each edge's 7 residuals depend on its two vertices.
    rows: list[int] = []
    cols: list[int] = []
    for ei, edge in enumerate(edges):
        for vid in (edge.i, edge.j):
            slot = slot_of.get(vid)
            if slot is None:
                continue
            for rr in range(ei * 7, (ei + 1) * 7):
                for cc in range(slot * 7, slot * 7 + 7):
                    rows.append(rr)
                    cols.append(cc)
    sparsity = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(7 * len(edges), max(1, n_params)),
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
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
    except Exception as exc:
        return PoseGraphResult(False, list(initial_poses), init_cost, init_cost, str(exc))
    if not np.isfinite(result.x).all():
        return PoseGraphResult(
            False, list(initial_poses), init_cost, init_cost, "non-finite result"
        )
    poses = poses_from_x(result.x)
    if not _normalize_scale_bounds(poses):
        return PoseGraphResult(False, list(initial_poses), init_cost, init_cost, "invalid scales")
    r1 = residual(result.x)
    final_cost = float(0.5 * np.sum(r1 * r1))
    if not np.isfinite(final_cost) or final_cost > init_cost * 1.001 + 1e-9:
        return PoseGraphResult(
            False, list(initial_poses), init_cost, final_cost, "cost did not decrease"
        )
    return PoseGraphResult(True, poses, init_cost, final_cost, str(result.message))


@dataclass
class LoopCorrectionResult:
    success: bool
    num_keyframes: int
    num_edges: int
    initial_cost: float
    final_cost: float
    num_points: int
    message: str = ""


def apply_loop_correction(
    map_: Map,
    candidate_kf_id: int,
    current_kf_id: int,
    sim3_current_to_old: Sim3,
    previous_loop_pairs: list[tuple[int, int]] | None = None,
    max_iters: int = 50,
    f_scale: float = 0.1,
) -> LoopCorrectionResult:
    """Build Sim3 pose graph with a new loop constraint, optimize, and update map."""
    n = len(map_.keyframes)
    if n < 2 or not (0 <= candidate_kf_id < n) or not (0 <= current_kf_id < n):
        return LoopCorrectionResult(False, n, 0, 0.0, 0.0, 0, "invalid keyframe ids")
    init_sim3 = [Sim3.from_pose(kf.T_wc, s=1.0) for kf in map_.keyframes]
    edges: list[PoseGraphEdge] = []
    # Fresh sequential constraints from current poses
    for i in range(n - 1):
        rel = init_sim3[i].inverse().compose(init_sim3[i + 1])
        edges.append(PoseGraphEdge(i, i + 1, rel, is_loop=False))
    # Historical loop pairs (keep them satisfied relative to current corrected state)
    seen_pairs: set[tuple[int, int]] = set()
    for a, b in previous_loop_pairs or []:
        if 0 <= a < n and 0 <= b < n and a != b:
            pair = (min(a, b), max(a, b))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            rel = init_sim3[a].inverse().compose(init_sim3[b])
            edges.append(PoseGraphEdge(a, b, rel, is_loop=False))
    # New loop constraint: T_c should be corrected by sim3_current_to_old.
    old_id = int(candidate_kf_id)
    cur_id = int(current_kf_id)
    loop_meas = init_sim3[old_id].inverse().compose(sim3_current_to_old).compose(init_sim3[cur_id])
    edges.append(PoseGraphEdge(old_id, cur_id, loop_meas, is_loop=True))

    pg = optimize_pose_graph(init_sim3, edges, max_iters=max_iters, f_scale=f_scale, fix_index=0)
    if not pg.success:
        return LoopCorrectionResult(
            False, n, len(edges), pg.initial_cost, pg.final_cost, len(map_.points), pg.message
        )
    # Update map points using their reference keyframe correction.
    old_poses = init_sim3
    new_poses = pg.poses
    deltas: dict[int, Sim3] = {}
    for kid in range(n):
        deltas[kid] = new_poses[kid].compose(old_poses[kid].inverse())
    for mp in map_.points.values():
        ref = int(mp.ref_kf_id)
        if 0 <= ref < n:
            delta = deltas[ref]
            mp.xyz = np.asarray(delta.apply(mp.xyz.reshape(1, 3))).reshape(3)
    # Store SE3 camera poses (extract R, t from Sim3)
    for kid, kf in enumerate(map_.keyframes):
        p = new_poses[kid]
        kf.T_wc = pose_from_rt(p.R, p.t)
    return LoopCorrectionResult(
        success=True,
        num_keyframes=n,
        num_edges=len(edges),
        initial_cost=pg.initial_cost,
        final_cost=pg.final_cost,
        num_points=len(map_.points),
        message=pg.message,
    )
