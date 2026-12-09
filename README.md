# XR Navigation Overlay

Software for a head-mounted, optical see-through display used in navigated
spine surgery. It overlays registered 3D anatomy, the planned screw trajectory
and the live tracked instrument in stereo, shows real-time alignment guidance,
and measures how motion-to-photon latency shifts the overlay off the patient.

![Stereo overlay, instrument aligned](docs/overlay_aligned.png)

## What it does

- **Tracking chain** (`xrnav/geometry.py`): camera, headset, eye, patient
  reference and instrument frames composed as 4x4 rigid transforms.
- **Stereo projection**: separate pinhole models for each eye, offset by the
  interpupillary distance. Disparity is checked against `f · IPD / depth` in
  the tests.
- **Guidance** (`xrnav/guidance.py`): lateral offset from the planned line,
  angle between the instrument and the plan, insertion depth and distance
  left to target. The readout turns green when within 1 mm and 1°.
- **Rendering** (`xrnav/render.py`): bright-on-black line rendering (black is
  transparent on see-through optics) of vertebral anatomy, plan and tool for
  both eyes.
- **Latency analysis** (`xrnav/latency.py`): simulates natural head motion,
  renders with a stale pose, and measures overlay drift with and without
  constant-velocity pose prediction.

## Results

Guidance as the instrument approaches the plan:

```
ADJUST  offset  4.0 mm  angle  6.0 deg  depth -25.0 / 43.3 mm
ADJUST  offset  1.5 mm  angle  2.0 deg  depth  -5.0 / 43.3 mm
ALIGNED  offset  0.3 mm  angle  0.4 deg  depth  12.0 / 43.3 mm
```

Overlay drift at the entry point while the head turns ±15° at 0.5 Hz
(120 Hz tracking):

```
 latency  raw mean  raw p95  pred mean  pred p95  raw mm  pred mm
    10ms      5.7px     7.9px      0.19px     0.27px   2.69    0.092
    20ms     11.3px    15.9px      0.58px     0.82px   5.38    0.276
    40ms     22.5px    31.7px      1.94px     2.75px  10.73    0.922
    60ms     33.7px    47.4px      4.10px     5.81px  16.04    1.951
```

Without prediction, even 10 ms of latency makes the overlay appear millimetres
off during normal head movement. With pose prediction, drift stays under 1 mm
up to about 40 ms. This is why AR navigation systems pair low-latency
rendering with head-pose prediction.

## Usage

```bash
pip install -r requirements.txt
python examples/run_demo.py --out results
pytest
```

## Next steps

- Per-eye display calibration (SPAAM-style) instead of ideal intrinsics.
- Render CT surface meshes in place of the wireframe.
- Add tracker-to-display time synchronisation and jitter filtering.

## License

MIT
