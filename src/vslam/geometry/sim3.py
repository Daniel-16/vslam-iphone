"""Sim(3) helpers: X' = s * R @ X + t."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .se3 import pose_from_rt, so3_exp, so3_log


@dataclass(frozen=True)
class Sim3:
    s: float
    R: np.ndarray
    t: np.ndarray

    @staticmethod
    def identity() -> Sim3:
        return Sim3(1.0, np.eye(3, dtype=float), np.zeros(3, dtype=float))

    @staticmethod
    def from_rt(s: float, R: np.ndarray, t: np.ndarray) -> Sim3:
        s = float(s)
        if not np.isfinite(s) or s <= 0:
            raise ValueError(f"Sim3 scale must be positive, got {s}")
        return Sim3(
            s,
            np.asarray(R, dtype=float).reshape(3, 3).copy(),
            np.asarray(t, dtype=float).reshape(3).copy(),
        )

    @staticmethod
    def from_pose(T: np.ndarray, s: float = 1.0) -> Sim3:
        T = np.asarray(T, dtype=float)
        return Sim3.from_rt(s, T[:3, :3], T[:3, 3])

    def to_pose(self) -> np.ndarray:
        return pose_from_rt(self.R, self.t)

    def compose(self, other: Sim3) -> Sim3:
        """Return self o other."""
        s = self.s * other.s
        R = self.R @ other.R
        t = self.s * (self.R @ other.t) + self.t
        return Sim3.from_rt(s, R, t)

    def __matmul__(self, other: Sim3) -> Sim3:
        return self.compose(other)

    def inverse(self) -> Sim3:
        R_inv = self.R.T
        t_inv = -(1.0 / self.s) * (R_inv @ self.t)
        return Sim3.from_rt(1.0 / self.s, R_inv, t_inv)

    def apply(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float).reshape(-1, 3)
        return self.s * (pts @ self.R.T) + self.t

    def residual_vector(self) -> np.ndarray:
        """7-vector measuring deviation from identity: [rvec(3), t(3), ln s]."""
        return np.concatenate([so3_log(self.R), self.t, [np.log(self.s)]])

    @staticmethod
    def from_residual_vector(v: np.ndarray) -> Sim3:
        v = np.asarray(v, dtype=float).reshape(7)
        return Sim3.from_rt(float(np.exp(v[6])), so3_exp(v[:3]), v[3:6])

    @staticmethod
    def from_params(params: np.ndarray) -> Sim3:
        """Vertex parameterization: [rvec(3), t(3), log_s]."""
        p = np.asarray(params, dtype=float).reshape(7)
        return Sim3.from_rt(float(np.exp(p[6])), so3_exp(p[:3]), p[3:6])

    def to_params(self) -> np.ndarray:
        return np.concatenate([so3_log(self.R), self.t, [np.log(self.s)]])


def sim3_between(T_i: Sim3, T_j: Sim3) -> Sim3:
    """Relative Sim3 T_i^{-1} o T_j."""
    return T_i.inverse().compose(T_j)
