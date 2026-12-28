"""Map data structures: keyframes, map points, observations."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MapPoint:
    id: int
    xyz: np.ndarray
    ref_kf_id: int
    observations: dict[int, np.ndarray] = field(default_factory=dict)
    color: np.ndarray | None = None

    @property
    def num_observations(self) -> int:
        return len(self.observations)

    def add_observation(self, kf_id: int, pt: np.ndarray) -> None:
        self.observations[int(kf_id)] = np.asarray(pt, dtype=float).reshape(2).copy()


@dataclass
class Keyframe:
    id: int
    frame_index: int
    timestamp: float
    T_wc: np.ndarray
    points2d: dict[int, np.ndarray] = field(default_factory=dict)
    keypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=float))
    descriptors: np.ndarray = field(default_factory=lambda: np.zeros((0, 32), dtype=np.uint8))
    kp_point_ids: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=int))
    bow_words: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))


class Map:
    def __init__(self) -> None:
        self.keyframes: list[Keyframe] = []
        self.points: dict[int, MapPoint] = {}
        self._next_point_id = 0

    def create_point(self, xyz: np.ndarray, ref_kf_id: int) -> MapPoint:
        pid = self._next_point_id
        self._next_point_id += 1
        mp = MapPoint(
            id=pid, xyz=np.asarray(xyz, dtype=float).reshape(3).copy(), ref_kf_id=int(ref_kf_id)
        )
        self.points[pid] = mp
        return mp

    def create_keyframe(self, frame_index: int, timestamp: float, T_wc: np.ndarray) -> Keyframe:
        kf = Keyframe(
            id=len(self.keyframes),
            frame_index=int(frame_index),
            timestamp=float(timestamp),
            T_wc=np.asarray(T_wc, dtype=float).reshape(4, 4).copy(),
        )
        self.keyframes.append(kf)
        return kf

    def add_observation(self, kf: Keyframe, point_id: int, pt: np.ndarray) -> None:
        if point_id not in self.points:
            return
        p = np.asarray(pt, dtype=float).reshape(2).copy()
        kf.points2d[int(point_id)] = p
        self.points[int(point_id)].add_observation(kf.id, p)

    def point_ids(self) -> np.ndarray:
        return np.fromiter(self.points.keys(), dtype=int)

    def points_array(self) -> np.ndarray:
        if not self.points:
            return np.zeros((0, 3), dtype=float)
        return np.stack([self.points[pid].xyz for pid in sorted(self.points)], axis=0)

    def keyframe_poses_array(self) -> np.ndarray:
        if not self.keyframes:
            return np.zeros((0, 4, 4), dtype=float)
        return np.stack([kf.T_wc for kf in self.keyframes], axis=0)

    def valid_observations_in_keyframe(self, kf_id: int) -> dict[int, np.ndarray]:
        kf = self.keyframes[kf_id]
        return {pid: pt for pid, pt in kf.points2d.items() if pid in self.points}
