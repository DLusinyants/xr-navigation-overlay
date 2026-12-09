"""Rigid transforms and a stereo head-mounted display (HMD) camera model.

Frames (all millimetres):

* ``cam``     optical tracking camera (world)
* ``hmd``     headset, tracked by the camera; x right, y down, z forward
* ``eye``     each eye's virtual camera, offset by half the IPD along hmd x
* ``patient`` patient reference array; the CT plan lives here after registration
* ``tool``    tracked instrument; tip at the origin, +z from handle toward tip
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def make(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make(R.T, -R.T @ t)


def apply(T: np.ndarray, pts) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float))
    return pts @ T[:3, :3].T + T[:3, 3]


def euler(rx=0.0, ry=0.0, rz=0.0) -> np.ndarray:
    return Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()


@dataclass
class StereoHMD:
    width: int = 960
    height: int = 720
    focal_px: float = 900.0
    ipd_mm: float = 63.0          # interpupillary distance

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.focal_px, 0, (self.width - 1) / 2],
                         [0, self.focal_px, (self.height - 1) / 2],
                         [0, 0, 1.0]])

    def eye_offset(self, eye: str) -> np.ndarray:
        s = -0.5 if eye == "left" else 0.5
        return np.array([s * self.ipd_mm, 0.0, 0.0])

    def project(self, T_cam_hmd: np.ndarray, pts_cam, eye: str):
        """Project camera-frame points into one eye. Returns (uv, depth_mm)."""
        p = apply(inv(T_cam_hmd), pts_cam) - self.eye_offset(eye)
        z = p[:, 2]
        uv = (p @ self.K.T)[:, :2] / np.where(z > 1e-6, z, np.nan)[:, None]
        return uv, z

    def mm_per_px(self, depth_mm: float) -> float:
        return depth_mm / self.focal_px
