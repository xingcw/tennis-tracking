"""Pinhole camera model with world pose, projection and back-projection."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Camera:
    K: np.ndarray                       # 3x3 intrinsics
    rvec: np.ndarray                    # world -> camera rotation (Rodrigues)
    tvec: np.ndarray                    # world -> camera translation
    image_size: tuple[int, int]         # (width, height)
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.K = np.asarray(self.K, float).reshape(3, 3)
        self.rvec = np.asarray(self.rvec, float).reshape(3)
        self.tvec = np.asarray(self.tvec, float).reshape(3)
        self.dist = np.asarray(self.dist, float).reshape(-1)

    # ---- pose helpers -------------------------------------------------
    @property
    def R(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def center(self) -> np.ndarray:
        """Camera centre in world coordinates."""
        return -self.R.T @ self.tvec

    @property
    def P(self) -> np.ndarray:
        """3x4 projection matrix (pinhole, no distortion)."""
        return self.K @ np.hstack([self.R, self.tvec[:, None]])

    @classmethod
    def look_at(cls, K, eye, target, image_size, up=(0, 0, 1), dist=None):
        eye, target, up = (np.asarray(a, float) for a in (eye, target, up))
        fwd = target - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd])          # rows: camera x, y, z in world
        t = -R @ eye
        return cls(K=K, rvec=cv2.Rodrigues(R)[0].ravel(), tvec=t, image_size=tuple(image_size),
                   dist=np.zeros(5) if dist is None else dist)

    # ---- projection ---------------------------------------------------
    def to_cam(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float)
        return X @ self.R.T + self.tvec

    def project(self, X: np.ndarray) -> np.ndarray:
        """Project world points (...,3) to undistorted pixel coords (...,2)."""
        Xc = self.to_cam(X)
        uvw = Xc @ self.K.T
        return uvw[..., :2] / uvw[..., 2:3]

    def project_distorted(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, float).reshape(-1, 3)
        uv, _ = cv2.projectPoints(X, self.rvec, self.tvec, self.K, self.dist)
        return uv.reshape(-1, 2)

    def depth(self, X: np.ndarray) -> np.ndarray:
        return self.to_cam(X)[..., 2]

    def undistort_px(self, uv: np.ndarray) -> np.ndarray:
        """Raw image pixels -> ideal pinhole pixels (same K)."""
        uv = np.asarray(uv, float).reshape(-1, 1, 2)
        if not np.any(self.dist):
            return uv.reshape(-1, 2)
        out = cv2.undistortPoints(uv, self.K, self.dist, P=self.K)
        return out.reshape(-1, 2)

    def rays(self, uv_undist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World-frame rays (origin, unit direction) through undistorted pixels."""
        uv = np.asarray(uv_undist, float).reshape(-1, 2)
        h = np.hstack([uv, np.ones((len(uv), 1))])
        d_cam = h @ np.linalg.inv(self.K).T
        d = d_cam @ self.R            # R^T * d_cam for row vectors
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return np.repeat(self.center[None], len(uv), 0), d

    def backproject_to_plane(self, uv_undist: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Intersect pixel rays with the horizontal plane Z = z. Returns (N,3)."""
        o, d = self.rays(uv_undist)
        s = (z - o[:, 2]) / d[:, 2]
        return o + s[:, None] * d

    def ground_jacobian(self, uv_undist, z: float = 0.0, eps: float = 0.5) -> np.ndarray:
        """d(X,Y on plane z)/d(u,v) per point, shape (N,2,2). Useful for error budgets."""
        uv = np.asarray(uv_undist, float).reshape(-1, 2)
        J = np.zeros((len(uv), 2, 2))
        for k in range(2):
            du = np.zeros(2)
            du[k] = eps
            a = self.backproject_to_plane(uv + du, z)[:, :2]
            b = self.backproject_to_plane(uv - du, z)[:, :2]
            J[:, :, k] = (a - b) / (2 * eps)
        return J

    # ---- io -------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"K": self.K.tolist(), "dist": self.dist.tolist(), "rvec": self.rvec.tolist(),
                "tvec": self.tvec.tolist(), "image_size": list(self.image_size),
                "camera_center_world": self.center.tolist(), "meta": self.meta}

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path) -> "Camera":
        d = json.loads(Path(path).read_text())
        return cls(K=d["K"], rvec=d["rvec"], tvec=d["tvec"], image_size=tuple(d["image_size"]),
                   dist=d.get("dist", [0] * 5), meta=d.get("meta", {}))


def intrinsics_from_hfov(width: int, height: int, hfov_deg: float) -> np.ndarray:
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
