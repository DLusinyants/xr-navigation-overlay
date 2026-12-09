"""Render a stereo AR overlay as a tracked instrument approaches a planned
pedicle trajectory, then measure overlay drift from headset latency.

    python examples/run_demo.py --out results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from xrnav import (Plan, StereoHMD, apply, euler, guidance, inv, make, overlay_drift,
                   render_stereo)


def tool_pose_along(plan: Plan, T_cam_patient, depth_mm, offset_mm=0.0, tilt_deg=0.0):
    """Instrument pose (camera frame) on/near the plan: tip at ``depth_mm`` past
    the entry, shifted sideways by ``offset_mm`` and tilted by ``tilt_deg``."""
    d = plan.direction
    side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side)
    tip = plan.entry + depth_mm * d + offset_mm * side
    # Build a tool frame whose +z is the (tilted) working direction.
    from scipy.spatial.transform import Rotation
    z = Rotation.from_rotvec(np.radians(tilt_deg) * np.cross(d, side)).apply(d)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T_patient_tool = make(np.stack([x, y, z], 1), tip)
    return T_cam_patient @ T_patient_tool, T_patient_tool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    hmd = StereoHMD()
    # Patient lies prone in front of the surgeon; the plan is a right L4 pedicle screw.
    # patient x (left-right) -> away from the surgeon, y (anterior) -> down, z (cranial) -> right
    T_cam_patient = make(np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]]), [0, 30, 0])
    T_cam_hmd = make(euler(rx=-60), [0, -300, -150])          # looking down at the field
    plan = Plan(entry=np.array([13.0, -18.0, 0.0]), target=np.array([3.0, 24.0, -3.0]))

    frames = []
    for depth, off, tilt in [(-25, 4.0, 6.0), (-5, 1.5, 2.0), (12, 0.3, 0.4)]:
        T_cam_tool, T_patient_tool = tool_pose_along(plan, T_cam_patient, depth, off, tilt)
        g = guidance(plan, T_patient_tool)
        print(g.label())
        frames.append(render_stereo(hmd, T_cam_hmd, T_cam_patient, plan, T_cam_tool, g))
    cv2.imwrite(str(out / "overlay_approach.png"), frames[0])
    cv2.imwrite(str(out / "overlay_aligned.png"), frames[-1])

    print("\nOverlay drift from motion-to-photon latency (head turning +/-15 deg at 0.5 Hz)")
    print(f"{'latency':>8} {'raw mean':>9} {'raw p95':>8} {'pred mean':>10} {'pred p95':>9} "
          f"{'raw mm':>7} {'pred mm':>8}")
    target_cam = apply(T_cam_patient, plan.entry)
    for lat in (10, 20, 40, 60):
        s = overlay_drift(hmd, target_cam, lat)
        print(f"{lat:>6}ms {s.mean_px:>8.1f}px {s.p95_px:>7.1f}px {s.mean_px_predicted:>9.2f}px "
              f"{s.p95_px_predicted:>8.2f}px {s.mm_at_target:>6.2f} {s.mm_at_target_predicted:>8.3f}")
    print(f"\nimages written to {out}/")


if __name__ == "__main__":
    main()
