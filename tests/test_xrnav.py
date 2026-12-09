import numpy as np
import pytest

from xrnav import (Plan, StereoHMD, euler, guidance, head_motion, inv, make, overlay_drift,
                   predict_pose, render_stereo)


def test_point_on_axis_hits_principal_point():
    hmd = StereoHMD(ipd_mm=0.0)
    uv, z = hmd.project(np.eye(4), [[0, 0, 500.0]], "left")
    assert np.allclose(uv[0], hmd.K[:2, 2])
    assert z[0] == pytest.approx(500.0)


def test_stereo_disparity_matches_depth():
    hmd = StereoHMD()
    for depth in (300.0, 450.0, 600.0):
        uvl, _ = hmd.project(np.eye(4), [[0, 0, depth]], "left")
        uvr, _ = hmd.project(np.eye(4), [[0, 0, depth]], "right")
        disparity = uvl[0, 0] - uvr[0, 0]
        assert disparity == pytest.approx(hmd.focal_px * hmd.ipd_mm / depth)


def test_points_behind_viewer_are_not_drawn():
    uv, _ = StereoHMD().project(np.eye(4), [[0, 0, -100.0]], "left")
    assert np.all(np.isnan(uv))


def test_guidance_on_plan_is_aligned():
    plan = Plan(np.array([0, 0, 0.0]), np.array([0, 0, 40.0]))
    g = guidance(plan, make(np.eye(3), [0, 0, 10.0]))
    assert g.aligned and g.lateral_offset_mm == pytest.approx(0)
    assert g.depth_mm == pytest.approx(10) and g.remaining_mm == pytest.approx(30)


def test_guidance_detects_offset_and_tilt():
    plan = Plan(np.array([0, 0, 0.0]), np.array([0, 0, 40.0]))
    g = guidance(plan, make(euler(rx=3.0), [2.0, 0, 5.0]))
    assert not g.aligned
    assert g.lateral_offset_mm == pytest.approx(2.0)
    assert g.angle_deg == pytest.approx(3.0)


def test_prediction_is_exact_for_constant_velocity():
    T0 = make(euler(ry=0.0), [0, 0, 0])
    T1 = make(euler(ry=1.0), [1, 0, 0])
    pred = predict_pose(T0, T1, 0.01, 0.02)
    assert np.allclose(pred[:3, :3], euler(ry=3.0), atol=1e-9)
    assert np.allclose(pred[:3, 3], [3, 0, 0])


def test_drift_grows_with_latency_and_prediction_helps():
    hmd = StereoHMD()
    target = np.array([0, 0, 0.0])
    a = overlay_drift(hmd, target, 20, duration_s=2.0)
    b = overlay_drift(hmd, target, 60, duration_s=2.0)
    assert b.mean_px > a.mean_px
    assert a.mean_px_predicted < 0.2 * a.mean_px


def test_render_produces_stereo_image():
    hmd = StereoHMD(width=320, height=240, focal_px=300)
    plan = Plan(np.array([0, 0, 0.0]), np.array([0, 20.0, 0]))
    T_hmd = make(np.eye(3), [0, 0, -300.0])
    T_tool = make(euler(rx=-90), [0, 0, 0])
    img = render_stereo(hmd, T_hmd, np.eye(4), plan, T_tool, guidance(plan, T_tool))
    assert img.shape == (240, 2 * 320 + 8, 3)
    assert img.sum() > 0
    _ = head_motion(np.array([0.0]), [0, 0, 0])
    _ = inv(T_hmd)
