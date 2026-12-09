"""Motion-to-photon latency and how pose prediction reduces overlay drift.

When the surgeon turns their head, the headset renders with a pose that is
already ``latency`` seconds old, so virtual anatomy slides off the real
anatomy. Extrapolating the head pose forward by the known latency (constant
angular and linear velocity) removes most of that error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .geometry import StereoHMD, make


def head_motion(t: np.ndarray, base_pos, yaw_amp_deg=15.0, pitch_amp_deg=6.0,
                freq_hz=0.5, sway_mm=8.0):
    """Natural-ish head motion: yaw/pitch oscillation plus small sway. Returns 4x4 poses."""
    poses = []
    for ti in t:
        yaw = yaw_amp_deg * np.sin(2 * np.pi * freq_hz * ti)
        pitch = pitch_amp_deg * np.sin(2 * np.pi * freq_hz * 1.3 * ti + 0.7)
        R = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
        p = np.asarray(base_pos, float) + np.array([sway_mm * np.sin(2 * np.pi * 0.3 * ti), 0, 0])
        poses.append(make(R, p))
    return poses


def _interp_pose(times, poses, tq):
    """Pose at time tq by slerp / lerp of a sampled pose stream."""
    tq = np.clip(tq, times[0], times[-1])
    rots = Rotation.from_matrix(np.stack([P[:3, :3] for P in poses]))
    R = Slerp(times, rots)([tq]).as_matrix()[0]
    pos = np.stack([P[:3, 3] for P in poses])
    p = np.array([np.interp(tq, times, pos[:, k]) for k in range(3)])
    return make(R, p)


def predict_pose(T_prev, T_now, dt_samples, horizon):
    """Constant-velocity extrapolation of the head pose ``horizon`` seconds ahead."""
    dR = Rotation.from_matrix(T_now[:3, :3] @ T_prev[:3, :3].T).as_rotvec() / dt_samples
    v = (T_now[:3, 3] - T_prev[:3, 3]) / dt_samples
    R = Rotation.from_rotvec(dR * horizon).as_matrix() @ T_now[:3, :3]
    return make(R, T_now[:3, 3] + v * horizon)


@dataclass
class DriftStats:
    latency_ms: float
    mean_px: float
    p95_px: float
    mean_px_predicted: float
    p95_px_predicted: float
    mm_at_target: float            # mean drift converted to mm at the target depth
    mm_at_target_predicted: float


def overlay_drift(hmd: StereoHMD, target_cam, latency_ms: float, duration_s: float = 4.0,
                  tracker_hz: float = 120.0, base_pos=(0.0, 0.0, -450.0)) -> DriftStats:
    """Pixel drift of a target overlay with and without pose prediction."""
    dt = 1.0 / tracker_hz
    times = np.arange(0.0, duration_s, dt)
    poses = head_motion(times, base_pos)
    lat = latency_ms / 1000.0
    target_cam = np.atleast_2d(target_cam)

    err, err_pred, depths = [], [], []
    for i in range(2, len(times)):
        t_display = times[i] + lat
        if t_display > times[-1]:
            break
        truth = _interp_pose(times, poses, t_display)
        stale = poses[i]
        pred = predict_pose(poses[i - 1], poses[i], dt, lat)
        uv_true, z = hmd.project(truth, target_cam, "left")
        uv_stale, _ = hmd.project(stale, target_cam, "left")
        uv_pred, _ = hmd.project(pred, target_cam, "left")
        err.append(np.linalg.norm(uv_stale - uv_true, axis=1).mean())
        err_pred.append(np.linalg.norm(uv_pred - uv_true, axis=1).mean())
        depths.append(z.mean())

    err, err_pred = np.array(err), np.array(err_pred)
    mm = hmd.mm_per_px(float(np.mean(depths)))
    return DriftStats(latency_ms, float(err.mean()), float(np.percentile(err, 95)),
                      float(err_pred.mean()), float(np.percentile(err_pred, 95)),
                      float(err.mean() * mm), float(err_pred.mean() * mm))
