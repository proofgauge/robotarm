# robotarm

**6-DOF robotic arm forward/inverse kinematics, minimum-jerk trajectory planning and joint torque/power telemetry simulator.**
CPU-only, pure Python + NumPy/Pillow, MIT licensed.

![demo](docs/demo.gif)

![proof sheet](docs/proof-sheet.png)

## Features

- **Denavit-Hartenberg forward kinematics** for two serial 6R models (industrial pedestal arm and humanoid arm) and the analytic geometric Jacobian (linear + angular), cross-checked against finite differences.
- **Damped least-squares (Levenberg-Marquardt) inverse kinematics** with warm starts, step limiting, joint-limit clamping and adaptive damping that grows as the manipulability index `w = sqrt(det(J Jᵀ))` drops near singularities. Position tracking stays sub-millimetre.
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
robotarm sheet -o docs/proof-sheet.png
robotarm demo -o docs/demo.gif
robotarm studio --port 8765
```

`render` and `trajectory` accept `--payload` (kg), `--damping` (λ), `--speed` and `--frames`.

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
