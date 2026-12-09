"""Stereo overlay rendering for an optical see-through headset.

On a see-through display black is transparent, so everything is drawn as
bright lines on black: virtual anatomy, the planned trajectory, the tracked
instrument and a guidance readout.
"""

from __future__ import annotations

import cv2
import numpy as np

from .geometry import StereoHMD, apply
from .guidance import Guidance, Plan

ANATOMY = (255, 200, 80)    # BGR
PLAN = (80, 220, 80)
TOOL_OK = (80, 255, 80)
TOOL_ADJUST = (60, 170, 255)


def vertebra_wireframe(levels=(-30.0, 0.0, 30.0)) -> list[np.ndarray]:
    """Polylines (patient frame, mm) outlining lumbar vertebrae: body rings,
    pedicles and spinous processes. x = left/right, y = anterior (+)/posterior (-),
    z = cranial/caudal."""
    lines = []
    th = np.linspace(0, 2 * np.pi, 48)
    for zc in levels:
        for dz in (-11.0, 11.0):
            lines.append(np.stack([20 * np.cos(th), 14 + 14 * np.sin(th), np.full_like(th, zc + dz)], 1))
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):   # body side walls
            x, y = 20 * np.cos(a), 14 + 14 * np.sin(a)
            lines.append(np.array([[x, y, zc - 11.0], [x, y, zc + 11.0]]))
        for s in (-1, 1):
            lines.append(np.array([[s * 8, 2, zc], [s * 13, -16, zc]], float))
            lines.append(np.array([[s * 13, -16, zc], [s * 4, -22, zc]], float))
        lines.append(np.array([[0, -22, zc], [0, -38, zc - 6]], float))
    return lines


def _polyline(img, uv, color, thickness=2):
    ok = np.all(np.isfinite(uv), axis=1)
    pts = np.round(uv[ok]).astype(np.int32)
    if len(pts) >= 2:
        cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, color, thickness, cv2.LINE_AA)


def render_eye(hmd: StereoHMD, eye: str, T_cam_hmd, T_cam_patient, plan: Plan,
               T_cam_tool, g: Guidance, tool_length=150.0) -> np.ndarray:
    img = np.zeros((hmd.height, hmd.width, 3), np.uint8)
    for line in vertebra_wireframe():
        uv, _ = hmd.project(T_cam_hmd, apply(T_cam_patient, line), eye)
        _polyline(img, uv, ANATOMY, 1)

    seg = apply(T_cam_patient, np.stack([plan.entry - 40 * plan.direction, plan.target]))
    uv, _ = hmd.project(T_cam_hmd, seg, eye)
    _polyline(img, uv, PLAN, 2)
    for p in (plan.entry, plan.target):
        uvp, _ = hmd.project(T_cam_hmd, apply(T_cam_patient, p), eye)
        if np.all(np.isfinite(uvp)):
            cv2.circle(img, tuple(np.round(uvp[0]).astype(int)), 5, PLAN, 2, cv2.LINE_AA)

    tool = apply(T_cam_tool, [[0, 0, -tool_length], [0, 0, 0]])
    uv, _ = hmd.project(T_cam_hmd, tool, eye)
    _polyline(img, uv, TOOL_OK if g.aligned else TOOL_ADJUST, 3)

    color = TOOL_OK if g.aligned else TOOL_ADJUST
    cv2.putText(img, g.label(), (20, hmd.height - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1,
                cv2.LINE_AA)
    cv2.putText(img, f"{eye} eye", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
                cv2.LINE_AA)
    return img


def render_stereo(hmd: StereoHMD, *args, **kwargs) -> np.ndarray:
    left = render_eye(hmd, "left", *args, **kwargs)
    right = render_eye(hmd, "right", *args, **kwargs)
    gap = np.full((hmd.height, 8, 3), 60, np.uint8)
    return np.hstack([left, gap, right])
