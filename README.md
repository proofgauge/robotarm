# robotarm

**6-DOF robotic arm forward/inverse kinematics, minimum-jerk trajectory planning and joint torque/power telemetry simulator.**
CPU-only, pure Python + NumPy/Pillow, MIT licensed.

![demo](docs/demo.gif)

![proof sheet](docs/proof-sheet.png)

## Features

- **Denavit-Hartenberg forward kinematics** for two serial 6R models (industrial pedestal arm and humanoid arm) and the analytic geometric Jacobian (linear + angular), cross-checked against finite differences.
- **Damped least-squares (Levenberg-Marquardt) inverse kinematics** with warm starts, step limiting, joint-limit clamping and adaptive damping that grows as the manipulability index `w = sqrt(det(J Jᵀ))` drops near singularities. Each sample records position and orientation errors separately.
- **Minimum-jerk 5th-order polynomial** trajectories (10s³ − 15s⁴ + 6s⁵) through Cartesian waypoints.
- **Torque & power telemetry**: gravity + payload joint torques τᵢ (N·m) from the geometric Jacobian columns, inertial terms from reflected link inertia, and actuator mechanical power Σ|τ·q̇| (W).
- **Dark robotics-lab 3D renderer**: floor grid, metallic links, servo joints colour-coded by torque load (cyan → amber → red), glowing trajectory ribbons with weld sparks, payload boxes, joint-torque bar strip and a telemetry HUD.
- **Local dark-mode web studio** with sliders and one-click PNG / trajectory JSON export.

## Presets

| Preset | Description |
| --- | --- |
| `optimus-reach` | Humanoid arm reaching and placing a precision battery cell along a minimum-jerk curve |
| `welding-arc` | Gigafactory arm tracing a continuous curved weld seam with a glowing spark trail |
| `pick-and-place` | High-speed palletizing cycle with payload switching and peak-torque monitoring |
| `singularity-dodge` | Reach toward the workspace boundary showing damped-least-squares stability and manipulability drop |
| `figure-eight` | Continuous 3D Lissajous figure-8 tracking benchmark with sub-millimetre error telemetry |
| `dual-arm-handover` | Coordinated twin-arm mid-air payload handover |

## Quick start

```bash
pip install -e .

robotarm list
robotarm render --preset figure-eight --frame 0.7 -o figure8.png
robotarm trajectory --preset pick-and-place --payload 8 -o pick.json
robotarm sheet -o proof-sheet.png
robotarm demo -o demo.gif
robotarm studio --port 8765
```

`render` and `trajectory` accept `--payload` (kg), `--damping` (λ), `--speed` and `--frames`.
Use a nonnegative payload, positive damping and speed, and at least two frames.
In Studio, changing the timeline reuses the current trajectory. The server keeps
up to eight recent trajectories in memory.

## Keeping exports separate

Use `.png` for `render` and `sheet`, `.json` for `trajectory` and `.gif` for `demo`.
The CLI checks the suffix before simulating. It exits with status 2 if the name
is already taken. Add `--force` to update an existing regular file. This flag
still rejects a mismatched suffix, a directory or a symlink.

Try this short offline example in a fresh directory.

```sh
robotarm trajectory --preset figure-eight --frames 3 -o trace.json
robotarm render --preset figure-eight --frames 3 --width 320 --height 180 -o pose.png
robotarm trajectory --preset figure-eight --frames 3 --speed 2 --force -o trace.json
```

The updated JSON contains three samples over three seconds. The PNG stays
unchanged. The three samples exercise the file formats. Use more samples for
motion analysis.

The Python writers in `robotarm.renderer` retain their previous replacement
default. Pass `overwrite=False` to `render_preset`, `render_proof_sheet` or
`render_demo_gif` to protect an existing output.

Allow space for a new copy beside the destination. The writers check the staged
image or JSON byte count before publishing the file. An ordinary write failure
or cancellation before replacement leaves the previous export intact. Keep
backups for crashes and avoid concurrent writers using `--force`.

Run `python -m pytest -q tests/test_file_exports.py` to check the output formats,
short writes, interruptions and filename conflicts.

## Check a pose before reading the power plot

```bash
robotarm trajectory --preset singularity-dodge --frames 40 -o reach.json
python -c 'import json; print(json.load(open("reach.json"))["telemetry"])'
```

In this example the largest position error is about 0.020 mm, yet six samples
miss the requested pose. The largest angular error is about 0.817 rad (47°).
Near a reach limit the solver can fall back to tracking position alone. Inspect
`arms[i].ik_converged`, `ik_error_mm` and `ik_rotation_error_rad` at the same
index in `time_s` to see where that happens.

- `ik_dls` checks the final position against `tol` (default 0.00002 m). With
  a target orientation, the rotation angle must also be below 0.001 rad.
  A half-turn has error π rad. A position-only request has no angular
  measurement (`rotation_error_rad` is `None`).
- `unconverged_arm_samples` counts missed poses across all arms. A frame can
  contribute two misses in a two-arm scene.
- `peak_power_w` is the peak of the simultaneous sum of absolute joint powers.
  The original per-arm maximum is now available as `peak_arm_power_w`.
  For `dual-arm-handover` at 40 frames these are about 127.59 W and 78.04 W.
  Integrating the total with the trapezoidal rule gives
  `absolute_mechanical_work_j` (about 137 J). This measure counts both driving
  and braking effort and cannot predict electrical consumption.

The model places each link mass at its distal frame and uses diagonal link
inertia. It computes payload acceleration from sampled end-effector positions
and includes its contribution once via the transposed linear Jacobian.
Changing the frame count can change numerical derivatives and peak loads.
This educational simulation omits contact forces, motor losses, collision
checks and hardware limits beyond the model's joint ranges.

## Compare the same motion at two frame counts

```python
from robotarm.presets import build_targets
import numpy as np

a, load = build_targets("pick-and-place", 53)
b, fine_load = build_targets("pick-and-place", 105)
np.testing.assert_allclose(a, b[::2], atol=1e-12)
np.testing.assert_array_equal(load, fine_load[::2])
```

Each waypoint segment is sampled directly from its fifth-order time law.
The payload changes at the pickup and release waypoints. Empty intervals
carry zero payload, and a zero override leaves the entire motion unloaded.
Increasing the frame count changes the sampled derivatives but preserves
targets at common times.

During the handover pause, the two tools sit on opposite edges of an 8 cm
cube. The trajectory JSON field `handover_anchor_xyz_m` follows the centre
of its top face as inferred from the arm currently carrying the load.
An empty transfer has a null anchor. The load switches at half duration.
The force model still treats the load as a point at the active tool and
omits grasp and contact forces.

## Python API

```python
from robotarm import simulate, telemetry, fk, ik_dls, INDUSTRIAL
import numpy as np

scn = simulate("welding-arc", frames=120, payload=3.0)
print(telemetry(scn))          # max/rms IK error (mm), min manipulability, peak torque & power

q = np.array([0.2, -0.8, 1.2, 0.0, -1.0, 0.0])
target = fk(INDUSTRIAL, q)[:3, 3]
res = ik_dls(INDUSTRIAL, target, np.zeros(6), damping=0.05)
print(res.q, res.error * 1000, "mm")
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT © 2026 proofgauge

### Using Studio in a narrow window

At widths up to 800 px, use the Settings and Preview links to move between the controls and a full-width image. The browser test checks both links, the rendered preview width and the form labels at eight window sizes.

Start Studio on the loopback interface. With Node.js, Playwright and its Chromium
browser installed for testing, run this command in another terminal from the
repository root, substituting the local URL printed by Studio.

```sh
node tests/check-studio.cjs http://127.0.0.1:8000/
```

Set `STUDIO_BROWSER` to `firefox` or `webkit` to run the same test with the
corresponding installed Playwright browser.
