"""Deterministic sequential monocular SLAM engine."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..camera import CameraModel
from ..config import SlamConfig
from ..geometry.pnp import solve_pnp
from ..geometry.se3 import (
    pose_inverse,
    rotation_angle_deg,
    world_to_camera,
)
from ..geometry.triangulation import (
    get_parallax_angle_deg,
    initialize_two_view,
    triangulate_points,
)
from ..io.export import TrajectoryRow
from .features import (
    FeatureTrack,
    associate_keypoints_to_points,
    detect_and_compute_orb,
    detect_corners,
    hash_bow_words,
    match_orb,
    track_klt,
)
from .local_ba import run_local_ba
from .loop import (
    PlaceRecognitionDB,
    apply_loop_correction,
    estimate_loop_sim3,
)
from .map import Keyframe, Map


@dataclass
class FrameResult:
    frame_index: int
    timestamp: float
    status: str  # initializing | initialized | tracked | relocalized | lost
    T_wc: np.ndarray | None
    keyframe_id: int | None
    loop_closed: bool
    inlier_count: int
    inlier_points: np.ndarray
    num_map_points: int
    keyframe_inserted: bool = False
    image: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class _InitState:
    start_frame_index: int
    start_timestamp: float
    init_gray: np.ndarray
    pts0: np.ndarray
    prev_pts: np.ndarray
    alive: np.ndarray


@dataclass
class _TrajectoryRecord:
    frame_index: int
    timestamp: float
    status: str
    is_keyframe: bool
    kf_ref_id: int
    rel_T: np.ndarray
    fallback_T: np.ndarray


class SlamEngine:
    def __init__(self, profile: CameraModel, config: SlamConfig | None = None) -> None:
        self.profile = profile
        self.config = config or SlamConfig()
        self.map = Map()
        self.place_db = PlaceRecognitionDB()
        self.state = "uninitialized"
        self._ready = False
        self.rectifier = None
        self.K: np.ndarray | None = None
        self.proc_size: tuple[int, int] | None = None
        self.px_scale = 1.0
        self.detect_mask: np.ndarray | None = None
        self.valid_mask_bool: np.ndarray | None = None
        self.warnings: list[str] = []

        self.tracks: list[FeatureTrack] = []
        self.prev_gray: np.ndarray | None = None
        self.init_state: _InitState | None = None
        self.last_keyframe_id: int | None = None
        self.last_pose: np.ndarray | None = None

        self.loop_pairs: list[tuple[int, int]] = []
        self.loop_events: list[dict] = []
        self.last_loop_kf_id = -(10**9)
        self.keyframes_since_ba = 0
        self._traj: list[_TrajectoryRecord] = []

        # Stats
        self.frames_processed = 0
        self.frames_initializing = 0
        self.frames_tracked = 0
        self.frames_relocalized = 0
        self.frames_lost = 0
        self.init_successes = 0
        self.init_start_frame: int | None = None
        self.init_success_frame: int | None = None
        self.local_ba_runs = 0
        self.local_ba_successes = 0

    # ------------------------------------------------------------------ setup
    def _setup(self, bgr: np.ndarray) -> None:
        h, w = bgr.shape[:2]
        prof = self.profile
        if (prof.width, prof.height) != (w, h):
            self.warnings.append(
                f"calibration profile {prof.width}x{prof.height} differs from video display size "
                f"{w}x{h}; scaling intrinsics (same aspect required)"
            )
            video_cam = prof.scale_to(w, h)
        else:
            video_cam = prof
        proc_w = max(16, min(int(self.config.process_width), w))
        proc_w -= proc_w % 2
        proc_h = max(2, int(round(h * proc_w / w)))
        proc_h -= proc_h % 2
        rect = video_cam.create_rectifier(proc_w, proc_h)
        self.rectifier = rect
        self.K = rect.camera.K.copy()
        self.proc_size = (proc_w, proc_h)
        self.px_scale = proc_w / 640.0
        mask = np.where(rect.valid_mask, 255, 0).astype(np.uint8)
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        if eroded.any():
            mask = eroded
        self.detect_mask = mask
        self.valid_mask_bool = mask > 0
        self._ready = True

    def _preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = bgr.shape[:2]
        pw, ph = self.proc_size  # type: ignore[misc]
        if (w, h) != (pw, ph):
            interp = cv2.INTER_AREA if pw < w else cv2.INTER_LINEAR
            resized = cv2.resize(bgr, (pw, ph), interpolation=interp)
        else:
            resized = bgr
        rectified = self.rectifier.rectify(resized)  # type: ignore[union-attr]
        gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)
        return rectified, gray

    # --------------------------------------------------------------- helpers
    def _pnp_threshold(self) -> float:
        return max(1.0, float(self.config.pnp_reproj_threshold) * self.px_scale)

    def _init_reproj_threshold(self) -> float:
        return max(1.0, float(self.config.init_max_reproj_px) * self.px_scale)

    def _triangulate_reproj_threshold(self) -> float:
        return max(1.0, float(self.config.triangulate_max_reproj_px) * self.px_scale)

    def _klt_fb_threshold(self) -> float:
        return max(0.5, float(self.config.klt_fb_threshold) * self.px_scale)

    def _min_feature_distance(self) -> float:
        return max(3.0, float(self.config.min_feature_distance) * self.px_scale)

    def _detect_new_tracks(
        self, gray: np.ndarray, existing: list[FeatureTrack]
    ) -> list[FeatureTrack]:
        needed = int(self.config.max_features) - len(existing)
        if needed <= 0:
            return []
        existing_pts = (
            np.stack([tr.pt for tr in existing], axis=0).astype(float) if existing else None
        )
        pts = detect_corners(
            gray,
            self.detect_mask,  # type: ignore[arg-type]
            max_features=needed,
            quality=self.config.feature_quality,
            min_distance=self._min_feature_distance(),
            existing_pts=existing_pts,
            existing_min_dist=self._min_feature_distance(),
        )
        return [FeatureTrack(pt=np.asarray(p, dtype=float).copy()) for p in pts]

    def _replenish(self, gray: np.ndarray, tracks: list[FeatureTrack]) -> list[FeatureTrack]:
        if len(tracks) > int(self.config.max_features):
            tracks = tracks[: int(self.config.max_features)]
        tracks.extend(self._detect_new_tracks(gray, tracks))
        return tracks

    def _populate_keyframe_visual(self, kf: Keyframe, gray: np.ndarray) -> None:
        kp, desc = detect_and_compute_orb(gray, self.detect_mask, self.config.orb_features)  # type: ignore[arg-type]
        kf.keypoints = kp
        kf.descriptors = desc
        obs = self.map.valid_observations_in_keyframe(kf.id)
        kf.kp_point_ids = associate_keypoints_to_points(
            kp, obs, max_dist=max(2.5, 4.0 * self.px_scale)
        )
        kf.bow_words = hash_bow_words(desc)

    def _add_traj_record(
        self,
        frame_index: int,
        timestamp: float,
        status: str,
        is_keyframe: bool,
        T_wc: np.ndarray,
        ref_kf_id: int | None,
    ) -> None:
        rel = np.eye(4, dtype=float)
        ref = -1
        if ref_kf_id is not None and 0 <= int(ref_kf_id) < len(self.map.keyframes):
            ref = int(ref_kf_id)
            rel = pose_inverse(self.map.keyframes[ref].T_wc) @ np.asarray(T_wc, dtype=float)
        self._traj.append(
            _TrajectoryRecord(
                frame_index=int(frame_index),
                timestamp=float(timestamp),
                status=status,
                is_keyframe=bool(is_keyframe),
                kf_ref_id=ref,
                rel_T=rel,
                fallback_T=np.asarray(T_wc, dtype=float).copy(),
            )
        )

    def trajectory_rows(self) -> list[TrajectoryRow]:
        rows: list[TrajectoryRow] = []
        for rec in self._traj:
            T = rec.fallback_T.copy()
            if 0 <= rec.kf_ref_id < len(self.map.keyframes):
                T = self.map.keyframes[rec.kf_ref_id].T_wc @ rec.rel_T
            rows.append(
                TrajectoryRow(
                    frame_index=rec.frame_index,
                    timestamp=rec.timestamp,
                    T_wc=T.astype(float).copy(),
                    status=rec.status,
                    is_keyframe=rec.is_keyframe,
                )
            )
        return rows

    # ---------------------------------------------------------- initialization
    def _start_init(self, frame_index: int, timestamp: float, gray: np.ndarray) -> bool:
        pts = detect_corners(
            gray,
            self.detect_mask,  # type: ignore[arg-type]
            max_features=self.config.max_features,
            quality=self.config.feature_quality,
            min_distance=self._min_feature_distance(),
        )
        min_needed = max(20, min(int(self.config.init_min_points), 30))
        if pts.shape[0] < min_needed:
            self.init_state = None
            return False
        self.init_state = _InitState(
            start_frame_index=int(frame_index),
            start_timestamp=float(timestamp),
            init_gray=gray.copy(),
            pts0=pts.astype(float).copy(),
            prev_pts=pts.astype(float).copy(),
            alive=np.ones(pts.shape[0], dtype=bool),
        )
        self.init_start_frame = int(frame_index)
        return True

    def _process_initialization(
        self,
        frame_index: int,
        timestamp: float,
        gray: np.ndarray,
        proc_bgr: np.ndarray,
    ) -> FrameResult:
        empty = np.zeros((0, 2), dtype=float)
        if self.init_state is None:
            self._start_init(frame_index, timestamp, gray)
            self.prev_gray = gray.copy()
            self.frames_initializing += 1
            return FrameResult(
                frame_index,
                timestamp,
                "initializing",
                None,
                None,
                False,
                0,
                empty,
                len(self.map.points),
                image=proc_bgr,
            )
        st = self.init_state
        alive_idx = np.flatnonzero(st.alive)
        if alive_idx.size < 8 or self.prev_gray is None:
            self._start_init(frame_index, timestamp, gray)
            self.prev_gray = gray.copy()
            self.frames_initializing += 1
            return FrameResult(
                frame_index,
                timestamp,
                "initializing",
                None,
                None,
                False,
                0,
                empty,
                len(self.map.points),
                image=proc_bgr,
            )
        prev_pts = st.prev_pts[alive_idx]
        curr_pts, good = track_klt(
            self.prev_gray,
            gray,
            prev_pts,
            window=self.config.klt_window,
            max_level=self.config.klt_max_level,
            fb_threshold=self._klt_fb_threshold(),
            valid_mask=self.valid_mask_bool,
        )
        good_idx = alive_idx[good]
        st.prev_pts[good_idx] = curr_pts[good]
        st.alive[alive_idx[~good]] = False
        self.prev_gray = gray.copy()
        alive_idx = np.flatnonzero(st.alive)
        min_alive = max(20, min(int(self.config.init_min_points), 30))
        if alive_idx.size < min_alive:
            self._start_init(frame_index, timestamp, gray)
            self.frames_initializing += 1
            return FrameResult(
                frame_index,
                timestamp,
                "initializing",
                None,
                None,
                False,
                0,
                empty,
                len(self.map.points),
                image=proc_bgr,
            )
        pts0 = st.pts0[alive_idx]
        pts1 = st.prev_pts[alive_idx]
        median_motion = float(np.median(np.linalg.norm(pts1 - pts0, axis=1)))
        frames_elapsed = int(frame_index) - st.start_frame_index
        if (
            frames_elapsed >= int(self.config.init_min_frames)
            and median_motion >= float(self.config.init_min_pixel_motion) * self.px_scale
            and alive_idx.size >= int(self.config.init_min_points)
        ):
            init_res = initialize_two_view(
                pts0,
                pts1,
                self.K,  # type: ignore[arg-type]
                min_points=int(self.config.init_min_points),
                min_parallax_deg=float(self.config.init_min_parallax_deg),
                max_reproj_px=self._init_reproj_threshold(),
                essential_threshold_px=max(
                    1.0, float(self.config.init_essential_threshold_px) * self.px_scale
                ),
                max_homography_inlier_ratio=float(self.config.init_max_homography_inlier_ratio),
                seed=int(self.config.seed),
            )
            if init_res is not None:
                return self._on_init_success(
                    frame_index, timestamp, gray, proc_bgr, st, alive_idx, init_res
                )
        self.frames_initializing += 1
        return FrameResult(
            frame_index,
            timestamp,
            "initializing",
            None,
            None,
            False,
            0,
            empty,
            len(self.map.points),
            image=proc_bgr,
        )

    def _on_init_success(
        self,
        frame_index: int,
        timestamp: float,
        gray: np.ndarray,
        proc_bgr: np.ndarray,
        st: _InitState,
        alive_idx: np.ndarray,
        init_res,
    ) -> FrameResult:
        kf0 = self.map.create_keyframe(st.start_frame_index, st.start_timestamp, init_res.T_wc1)
        kf1 = self.map.create_keyframe(frame_index, timestamp, init_res.T_wc2)
        pids: list[int] = []
        for i in range(init_res.points_world.shape[0]):
            mp = self.map.create_point(init_res.points_world[i], ref_kf_id=kf0.id)
            self.map.add_observation(kf0, mp.id, init_res.pts1[i])
            self.map.add_observation(kf1, mp.id, init_res.pts2[i])
            pids.append(mp.id)
        mapped = {int(pos): pids[k] for k, pos in enumerate(init_res.index_pairs)}
        tracks: list[FeatureTrack] = []
        for pos, orig_idx in enumerate(alive_idx):
            pt = st.prev_pts[orig_idx].astype(float).copy()
            pid = mapped.get(int(pos))
            if pid is not None:
                tracks.append(FeatureTrack(pt=pt, point_id=int(pid)))
            else:
                tracks.append(
                    FeatureTrack(pt=pt, point_id=None, anchor_kf=kf1.id, anchor_pt=pt.copy())
                )
        tracks = self._replenish(gray, tracks)
        self._populate_keyframe_visual(kf0, st.init_gray)
        self._populate_keyframe_visual(kf1, gray)
        self.place_db.add(kf0.id, kf0.bow_words)
        self.place_db.add(kf1.id, kf1.bow_words)
        self.tracks = tracks
        self.prev_gray = gray.copy()
        self.state = "tracking"
        self.init_state = None
        self.last_keyframe_id = kf1.id
        self.last_pose = kf1.T_wc.copy()
        self.keyframes_since_ba = 0
        self.init_successes += 1
        self.init_success_frame = int(frame_index)
        self._add_traj_record(
            st.start_frame_index,
            st.start_timestamp,
            "initialized",
            True,
            kf0.T_wc,
            ref_kf_id=kf0.id,
        )
        self._add_traj_record(
            frame_index, timestamp, "initialized", True, kf1.T_wc, ref_kf_id=kf1.id
        )
        return FrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            status="initialized",
            T_wc=kf1.T_wc.copy(),
            keyframe_id=kf1.id,
            loop_closed=False,
            inlier_count=len(pids),
            inlier_points=init_res.pts2.copy(),
            num_map_points=len(self.map.points),
            keyframe_inserted=True,
            image=proc_bgr,
            extra={"init_points": len(pids), "init_start_frame": st.start_frame_index},
        )

    # -------------------------------------------------------------- keyframes
    def _try_loop(self, kf: Keyframe, candidate_id: int, score: float) -> dict | None:
        cfg = self.config
        if (int(candidate_id), int(kf.id)) in {(int(a), int(b)) for a, b in self.loop_pairs}:
            return None
        cand = self.map.keyframes[candidate_id]
        matches = match_orb(
            kf.descriptors, cand.descriptors, ratio=cfg.loop_match_ratio, max_distance=64.0
        )
        if matches.shape[0] < cfg.loop_min_matches:
            return None
        cur2: list[np.ndarray] = []
        old2: list[np.ndarray] = []
        cur3: list[np.ndarray] = []
        old3: list[np.ndarray] = []
        for i, j in matches:
            i = int(i)
            j = int(j)
            if i >= len(kf.kp_point_ids) or j >= len(cand.kp_point_ids):
                continue
            pid_cur = int(kf.kp_point_ids[i])
            pid_old = int(cand.kp_point_ids[j])
            if pid_cur < 0 or pid_old < 0 or pid_cur == pid_old:
                continue
            if pid_cur not in self.map.points or pid_old not in self.map.points:
                continue
            cur2.append(kf.keypoints[i])
            old2.append(cand.keypoints[j])
            cur3.append(self.map.points[pid_cur].xyz)
            old3.append(self.map.points[pid_old].xyz)
        if len(cur3) < cfg.loop_min_3d_pairs:
            return None
        ver = estimate_loop_sim3(
            np.asarray(cur2, dtype=float),
            np.asarray(old2, dtype=float),
            np.asarray(cur3, dtype=float),
            np.asarray(old3, dtype=float),
            self.K,  # type: ignore[arg-type]
            min_matches=min(cfg.loop_min_matches, cfg.loop_min_3d_pairs),
            min_pairs=cfg.loop_min_3d_pairs,
            min_inliers=cfg.loop_min_inliers,
            threshold_scale=cfg.loop_inlier_threshold_scale,
            ransac_iters=cfg.loop_ransac_iters,
            seed=cfg.seed,
        )
        if ver is None:
            return None
        S = ver.sim3_current_to_old
        if not (cfg.loop_scale_min <= S.s <= cfg.loop_scale_max):
            return None
        res = apply_loop_correction(
            self.map,
            candidate_id,
            kf.id,
            S,
            previous_loop_pairs=self.loop_pairs,
            max_iters=50,
            f_scale=0.1,
        )
        if not res.success:
            return None
        self.loop_pairs.append((candidate_id, kf.id))
        event = {
            "frame_index": int(kf.frame_index),
            "current_kf": int(kf.id),
            "candidate_kf": int(candidate_id),
            "score": float(score),
            "submap_scale": float(S.s),
            "matches": int(matches.shape[0]),
            "pairs_3d": int(len(cur3)),
            "inliers": int(ver.num_inliers),
            "median_residual": float(ver.median_residual),
            "graph_cost_before": float(res.initial_cost),
            "graph_cost_after": float(res.final_cost),
        }
        self.loop_events.append(event)
        return event

    def _insert_keyframe(
        self,
        frame_index: int,
        timestamp: float,
        T_wc: np.ndarray,
        gray: np.ndarray,
        tracks: list[FeatureTrack],
    ) -> tuple[Keyframe, dict | None]:
        cfg = self.config
        kf = self.map.create_keyframe(frame_index, timestamp, T_wc)
        for tr in tracks:
            if tr.point_id is not None and tr.point_id in self.map.points:
                if tr.point_id not in kf.points2d:
                    self.map.add_observation(kf, tr.point_id, tr.pt)
        # Triangulate tracks anchored at a previous keyframe
        for tr in tracks:
            if tr.point_id is not None:
                continue
            if (
                tr.anchor_kf is None
                or tr.anchor_pt is None
                or tr.anchor_kf == kf.id
                or not (0 <= tr.anchor_kf < len(self.map.keyframes))
            ):
                tr.anchor_kf = kf.id
                tr.anchor_pt = tr.pt.copy()
                continue
            anchor = self.map.keyframes[tr.anchor_kf]
            pts, valid, reproj = triangulate_points(
                anchor.T_wc,
                kf.T_wc,
                tr.anchor_pt.reshape(1, 2),
                tr.pt.reshape(1, 2),
                self.K,  # type: ignore[arg-type]
            )
            ok = bool(valid[0]) and bool(
                np.isfinite(pts[0]).all() and reproj[0] <= self._triangulate_reproj_threshold()
            )
            if ok:
                par = get_parallax_angle_deg(anchor.T_wc, kf.T_wc, pts[0])
                ok = bool(np.isfinite(par) and par >= cfg.triangulate_min_parallax_deg)
            if ok:
                mp = self.map.create_point(pts[0], ref_kf_id=anchor.id)
                self.map.add_observation(anchor, mp.id, tr.anchor_pt)
                self.map.add_observation(kf, mp.id, tr.pt)
                tr.point_id = mp.id
                tr.anchor_kf = None
                tr.anchor_pt = None
            else:
                tr.anchor_kf = kf.id
                tr.anchor_pt = tr.pt.copy()
        self._populate_keyframe_visual(kf, gray)

        loop_event: dict | None = None
        cooldown = max(5, int(cfg.loop_min_keyframe_gap) // 2)
        if (
            cfg.loop_enabled
            and kf.id >= cfg.loop_min_keyframe_gap
            and kf.id - self.last_loop_kf_id >= cooldown
            and self.place_db.num_keyframes > 0
        ):
            exclude = {
                kid
                for kid in range(len(self.map.keyframes))
                if kf.id - kid < cfg.loop_min_keyframe_gap
            }
            exclude.add(kf.id)
            candidates = self.place_db.query(
                kf.bow_words, top_k=cfg.loop_max_candidates, exclude=exclude
            )
            for score, cand_id in candidates:
                if score < cfg.loop_min_score:
                    continue
                loop_event = self._try_loop(kf, int(cand_id), float(score))
                if loop_event is not None:
                    self.last_loop_kf_id = kf.id
                    break
        self.place_db.add(kf.id, kf.bow_words)

        self.keyframes_since_ba += 1
        if (
            cfg.local_ba_enabled
            and len(self.map.keyframes) >= 3
            and self.keyframes_since_ba >= max(1, int(cfg.local_ba_interval))
        ):
            start = max(0, kf.id - int(cfg.local_ba_window) + 1)
            window_ids = list(range(start, kf.id + 1))
            ba_res = run_local_ba(
                self.map,
                self.K,  # type: ignore[arg-type]
                window_ids,
                max_iters=cfg.local_ba_max_iters,
                f_scale=cfg.local_ba_f_scale,
                min_observations=cfg.local_ba_min_observations,
            )
            self.keyframes_since_ba = 0
            self.local_ba_runs += 1
            if ba_res is not None and ba_res.success:
                self.local_ba_successes += 1
        return kf, loop_event

    # ------------------------------------------------------------- tracking
    def _relocalize(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int], int] | None:
        cfg = self.config
        kp, desc = detect_and_compute_orb(gray, self.detect_mask, cfg.orb_features)  # type: ignore[arg-type]
        if kp.shape[0] == 0:
            return None
        n_kf = len(self.map.keyframes)
        if n_kf == 0:
            return None
        words = hash_bow_words(desc)
        cand_ids: list[int] = []
        seen: set[int] = set()
        db_ids = [
            kid for _, kid in self.place_db.query(words, top_k=max(cfg.loop_max_candidates, 6))
        ]
        recent_ids = [kf.id for kf in self.map.keyframes[-min(10, n_kf) :]][::-1]
        for kid in db_ids + recent_ids:
            if 0 <= kid < n_kf and kid not in seen:
                seen.add(kid)
                cand_ids.append(int(kid))
        if n_kf <= cfg.reloc_max_keyframes:
            for kid in range(n_kf - 1, -1, -1):
                if kid not in seen:
                    cand_ids.append(kid)
        cand_ids = cand_ids[: max(1, int(cfg.reloc_max_keyframes))]
        best = None
        best_inliers = 0
        for kid in cand_ids:
            kf = self.map.keyframes[kid]
            matches = match_orb(desc, kf.descriptors, ratio=cfg.loop_match_ratio, max_distance=64.0)
            if matches.shape[0] < cfg.reloc_min_matches:
                continue
            obj: list[np.ndarray] = []
            img: list[np.ndarray] = []
            pids: list[int] = []
            for i, j in matches:
                i = int(i)
                j = int(j)
                if j >= len(kf.kp_point_ids):
                    continue
                pid = int(kf.kp_point_ids[j])
                if pid < 0 or pid not in self.map.points:
                    continue
                obj.append(self.map.points[pid].xyz)
                img.append(kp[i])
                pids.append(pid)
            if len(obj) < cfg.reloc_min_matches:
                continue
            pnp = solve_pnp(
                np.asarray(obj, dtype=float),
                np.asarray(img, dtype=float),
                self.K,  # type: ignore[arg-type]
                reproj_threshold=self._pnp_threshold(),
                iterations=cfg.pnp_iterations,
                min_inliers=cfg.reloc_min_inliers,
                seed=cfg.seed,
            )
            if pnp is None or pnp.inlier_count <= best_inliers:
                continue
            inl = pnp.inlier_mask
            img_arr = np.asarray(img, dtype=float)
            inlier_pts = img_arr[inl]
            inlier_pids = [pids[j] for j in np.flatnonzero(inl)]
            best = (pnp.T_wc.copy(), inlier_pts, inlier_pids, int(pnp.inlier_count))
            best_inliers = int(pnp.inlier_count)
            if best_inliers >= 30:
                break
        if best is None:
            return None
        return best[0], best[1], best[2], best[3]

    def _finish_relocalization(
        self,
        frame_index: int,
        timestamp: float,
        gray: np.ndarray,
        proc_bgr: np.ndarray,
        reloc: tuple[np.ndarray, np.ndarray, list[int], int],
    ) -> FrameResult:
        T_wc, inlier_pts, inlier_pids, inlier_count = reloc
        pairs: list[tuple[np.ndarray, int]] = []
        seen_pids: set[int] = set()
        for pt, pid in zip(inlier_pts, inlier_pids, strict=False):
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            pairs.append((np.asarray(pt, dtype=float).copy(), int(pid)))
        tracks = [FeatureTrack(pt=pt, point_id=pid) for pt, pid in pairs]
        tracks = self._replenish(gray, tracks)
        kf, loop_event = self._insert_keyframe(frame_index, timestamp, T_wc, gray, tracks)
        self.last_keyframe_id = kf.id
        final_T = kf.T_wc.copy()
        self.tracks = tracks
        self.prev_gray = gray.copy()
        self.last_pose = final_T.copy()
        self.state = "tracking"
        self.frames_relocalized += 1
        self._add_traj_record(frame_index, timestamp, "relocalized", True, final_T, ref_kf_id=kf.id)
        return FrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            status="relocalized",
            T_wc=final_T,
            keyframe_id=kf.id,
            loop_closed=loop_event is not None,
            inlier_count=inlier_count,
            inlier_points=inlier_pts.copy(),
            num_map_points=len(self.map.points),
            keyframe_inserted=True,
            image=proc_bgr,
            extra={"loop_event": loop_event} if loop_event else {},
        )

    def _handle_tracking_failure(
        self,
        frame_index: int,
        timestamp: float,
        gray: np.ndarray,
        proc_bgr: np.ndarray,
    ) -> FrameResult:
        reloc = self._relocalize(gray)
        if reloc is not None:
            return self._finish_relocalization(frame_index, timestamp, gray, proc_bgr, reloc)
        self.state = "lost"
        self.frames_lost += 1
        self.tracks = []
        self.prev_gray = gray.copy()
        return FrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            status="lost",
            T_wc=None,
            keyframe_id=None,
            loop_closed=False,
            inlier_count=0,
            inlier_points=np.zeros((0, 2), dtype=float),
            num_map_points=len(self.map.points),
            image=proc_bgr,
        )

    def _process_tracking(
        self,
        frame_index: int,
        timestamp: float,
        gray: np.ndarray,
        proc_bgr: np.ndarray,
    ) -> FrameResult:
        cfg = self.config
        if self.prev_gray is None or not self.tracks:
            return self._handle_tracking_failure(frame_index, timestamp, gray, proc_bgr)
        prev_pts = np.stack([tr.pt for tr in self.tracks], axis=0).astype(float)
        curr_pts, good = track_klt(
            self.prev_gray,
            gray,
            prev_pts,
            window=cfg.klt_window,
            max_level=cfg.klt_max_level,
            fb_threshold=self._klt_fb_threshold(),
            valid_mask=self.valid_mask_bool,
        )
        tracks: list[FeatureTrack] = []
        for i in np.flatnonzero(good):
            tr = self.tracks[int(i)].copy()
            tr.pt = curr_pts[int(i)].astype(float)
            tracks.append(tr)
        mapped_indices = [
            i
            for i, tr in enumerate(tracks)
            if tr.point_id is not None and tr.point_id in self.map.points
        ]
        if len(mapped_indices) < max(4, cfg.pnp_min_inliers):
            return self._handle_tracking_failure(frame_index, timestamp, gray, proc_bgr)
        obj = np.stack([self.map.points[tracks[i].point_id].xyz for i in mapped_indices], axis=0)  # type: ignore[index]
        img = np.stack([tracks[i].pt for i in mapped_indices], axis=0)
        pnp = solve_pnp(
            obj,
            img,
            self.K,  # type: ignore[arg-type]
            reproj_threshold=self._pnp_threshold(),
            iterations=cfg.pnp_iterations,
            min_inliers=cfg.pnp_min_inliers,
            seed=cfg.seed,
        )
        if pnp is None or pnp.inlier_count < cfg.pnp_min_inliers:
            return self._handle_tracking_failure(frame_index, timestamp, gray, proc_bgr)
        T_wc = pnp.T_wc
        inliers_arr = np.flatnonzero(pnp.inlier_mask)
        obj_in = obj[inliers_arr]
        depths = world_to_camera(T_wc, obj_in)[:, 2]
        pos = depths[depths > 0]
        med_depth = float(np.median(pos)) if pos.size else 0.0
        if self.last_pose is not None:
            ang = rotation_angle_deg(self.last_pose[:3, :3].T @ T_wc[:3, :3])
            dt = float(np.linalg.norm(T_wc[:3, 3] - self.last_pose[:3, 3]))
            if ang > 75.0 or (med_depth > 0 and dt > 3.0 * med_depth):
                return self._handle_tracking_failure(frame_index, timestamp, gray, proc_bgr)
        keep_mapped = {int(mapped_indices[j]) for j in inliers_arr}
        new_tracks = [tr for i, tr in enumerate(tracks) if tr.point_id is None or i in keep_mapped]
        new_tracks = self._replenish(gray, new_tracks)
        inlier_pts = img[inliers_arr].astype(float).copy()

        need_kf = False
        if self.last_keyframe_id is not None and self.last_keyframe_id < len(self.map.keyframes):
            last_kf = self.map.keyframes[self.last_keyframe_id]
            frames_since = int(frame_index) - last_kf.frame_index
            trans = float(np.linalg.norm(T_wc[:3, 3] - last_kf.T_wc[:3, 3]))
            rot = rotation_angle_deg(last_kf.T_wc[:3, :3].T @ T_wc[:3, :3])
            if frames_since >= cfg.keyframe_min_frame_gap and (
                (med_depth > 0 and trans > cfg.keyframe_translation_ratio * med_depth)
                or rot > cfg.keyframe_rotation_deg
                or frames_since >= cfg.keyframe_max_frame_gap
            ):
                need_kf = True
        else:
            need_kf = True

        loop_event: dict | None = None
        if need_kf:
            kf, loop_event = self._insert_keyframe(frame_index, timestamp, T_wc, gray, new_tracks)
            self.last_keyframe_id = kf.id
            final_T = kf.T_wc.copy()
            kf_id_out: int | None = kf.id
            self._add_traj_record(frame_index, timestamp, "tracked", True, final_T, ref_kf_id=kf.id)
        else:
            final_T = T_wc.copy()
            kf_id_out = None
            self._add_traj_record(
                frame_index, timestamp, "tracked", False, final_T, ref_kf_id=self.last_keyframe_id
            )
        self.tracks = new_tracks
        self.prev_gray = gray.copy()
        self.last_pose = final_T.copy()
        self.state = "tracking"
        self.frames_tracked += 1
        return FrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            status="tracked",
            T_wc=final_T,
            keyframe_id=kf_id_out,
            loop_closed=loop_event is not None,
            inlier_count=int(pnp.inlier_count),
            inlier_points=inlier_pts,
            num_map_points=len(self.map.points),
            keyframe_inserted=need_kf,
            image=proc_bgr,
            extra={"loop_event": loop_event} if loop_event else {},
        )

    def _process_lost(
        self,
        frame_index: int,
        timestamp: float,
        gray: np.ndarray,
        proc_bgr: np.ndarray,
    ) -> FrameResult:
        reloc = self._relocalize(gray)
        if reloc is not None:
            return self._finish_relocalization(frame_index, timestamp, gray, proc_bgr, reloc)
        self.frames_lost += 1
        return FrameResult(
            frame_index=frame_index,
            timestamp=timestamp,
            status="lost",
            T_wc=None,
            keyframe_id=None,
            loop_closed=False,
            inlier_count=0,
            inlier_points=np.zeros((0, 2), dtype=float),
            num_map_points=len(self.map.points),
            image=proc_bgr,
        )

    # ----------------------------------------------------------------- public
    def process_frame(self, frame_index: int, timestamp: float, bgr: np.ndarray) -> FrameResult:
        if bgr is None or bgr.ndim != 3 or bgr.shape[0] < 8 or bgr.shape[1] < 8:
            self.frames_lost += 1
            return FrameResult(
                frame_index=int(frame_index),
                timestamp=float(timestamp),
                status="lost",
                T_wc=None,
                keyframe_id=None,
                loop_closed=False,
                inlier_count=0,
                inlier_points=np.zeros((0, 2), dtype=float),
                num_map_points=len(self.map.points),
            )
        if not self._ready:
            self._setup(bgr)
        proc_bgr, gray = self._preprocess(bgr)
        self.frames_processed += 1
        if self.state in ("uninitialized", "initializing"):
            result = self._process_initialization(
                int(frame_index), float(timestamp), gray, proc_bgr
            )
            self.state = "tracking" if result.status == "initialized" else "initializing"
        elif self.state == "tracking":
            result = self._process_tracking(int(frame_index), float(timestamp), gray, proc_bgr)
        elif self.state == "lost":
            result = self._process_lost(int(frame_index), float(timestamp), gray, proc_bgr)
        else:
            result = self._process_initialization(
                int(frame_index), float(timestamp), gray, proc_bgr
            )
        result.image = proc_bgr
        return result

    def max_processing_width(self) -> int:
        if self.proc_size is not None:
            return int(self.proc_size[0])
        return int(self.config.process_width)

    def summary(self) -> dict:
        return {
            "frames_processed": int(self.frames_processed),
            "frames_initializing": int(self.frames_initializing),
            "frames_tracked": int(self.frames_tracked),
            "frames_relocalized": int(self.frames_relocalized),
            "frames_lost": int(self.frames_lost),
            "init_successes": int(self.init_successes),
            "init_start_frame": self.init_start_frame,
            "init_success_frame": self.init_success_frame,
            "keyframes": len(self.map.keyframes),
            "map_points": len(self.map.points),
            "loop_closures": len(self.loop_events),
            "loop_pairs": [[int(a), int(b)] for a, b in self.loop_pairs],
            "local_ba_runs": int(self.local_ba_runs),
            "local_ba_successes": int(self.local_ba_successes),
            "processing_size": list(self.proc_size) if self.proc_size else None,
            "px_scale": float(self.px_scale),
            "scale_note": "arbitrary monocular scale; world origin = first tracked frame; no gravity alignment",
            "warnings": list(self.warnings),
            "loop_events": list(self.loop_events),
        }
