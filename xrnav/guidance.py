"""Instrument-to-plan guidance metrics, as shown on a navigation display."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import apply


@dataclass
class Plan:
    entry: np.ndarray       # patient frame, mm
    target: np.ndarray      # patient frame, mm

    @property
    def direction(self) -> np.ndarray:
        d = self.target - self.entry
        return d / np.linalg.norm(d)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.target - self.entry))


@dataclass
class Guidance:
    tip_to_entry_mm: float      # straight-line distance from tool tip to entry point
    lateral_offset_mm: float    # distance of tool tip from the planned line
    angle_deg: float            # angle between tool shaft and planned trajectory
    depth_mm: float             # how far the tip is along the plan (negative = above entry)
    remaining_mm: float         # distance left to the target along the plan
    aligned: bool

    def label(self) -> str:
        state = "ALIGNED" if self.aligned else "ADJUST"
        return (f"{state}  offset {self.lateral_offset_mm:4.1f} mm  angle {self.angle_deg:4.1f} deg  "
                f"depth {self.depth_mm:5.1f} / {self.depth_mm + self.remaining_mm:4.1f} mm")


def guidance(plan: Plan, T_patient_tool: np.ndarray, tol_mm: float = 1.0,
             tol_deg: float = 1.0) -> Guidance:
    """Compare a tool pose (expressed in the patient frame) to the plan."""
    tip = apply(T_patient_tool, [0, 0, 0])[0]
    # Tool frame: tip at the origin, +z points from the handle toward the tip
    # (the working direction, into the patient).
    axis = T_patient_tool[:3, :3] @ np.array([0.0, 0.0, 1.0])
    d = plan.direction
    rel = tip - plan.entry
    depth = float(rel @ d)
    lateral = float(np.linalg.norm(rel - depth * d))
    angle = float(np.degrees(np.arccos(np.clip(axis @ d, -1, 1))))
    return Guidance(tip_to_entry_mm=float(np.linalg.norm(rel)), lateral_offset_mm=lateral,
                    angle_deg=angle, depth_mm=depth, remaining_mm=plan.length - depth,
                    aligned=lateral <= tol_mm and angle <= tol_deg)
