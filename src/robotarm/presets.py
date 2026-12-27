"""Declarative preset table for the six robotarm scenarios."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kinematics import (
    HUMANOID,
    INDUSTRIAL,
    ArmModel,
    ArmTrace,
    min_jerk,
    simulate_arm,
)


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    kind: str  # industrial | humanoid | dual
    duration: float
    payload: float
    damping: float
    accent: tuple[int, int, int]
    azimuth: float = 38.0
    pitch: float = 26.0
    sparks: bool = False


PRESET_LIST: tuple[Preset, ...] = (
    Preset("optimus-reach", "Optimus Reach", "Humanoid arm places a precision battery cell", "humanoid", 4.0, 1.2, 0.04, (56, 220, 255)),
    Preset("welding-arc", "Welding Arc", "Gigafactory arm traces a curved weld seam", "industrial", 5.0, 2.5, 0.04, (255, 176, 48), sparks=True),
    Preset("pick-and-place", "Pick & Place", "High-speed palletizing with payload switching", "industrial", 4.0, 6.0, 0.05, (96, 240, 180)),
    Preset("singularity-dodge", "Singularity Dodge", "Near-boundary reach with DLS damping stability", "industrial", 5.0, 1.5, 0.12, (255, 96, 160)),
    Preset("figure-eight", "Figure Eight", "3D Lissajous figure-8 tracking benchmark", "industrial", 6.0, 1.0, 0.03, (140, 170, 255)),
    Preset("dual-arm-handover", "Dual-Arm Handover", "Twin arms exchange a payload mid-air", "dual", 5.0, 3.0, 0.05, (255, 210, 90), azimuth=30.0),
)

PRESETS: dict[str, Preset] = {p.key: p for p in PRESET_LIST}
PRESET_KEYS: tuple[str, ...] = tuple(PRESETS)


def list_presets() -> list[Preset]:
    return list(PRESET_LIST)


def get_preset(key: str) -> Preset:
    try:
        return PRESETS[key]
    except KeyError as exc:
        raise KeyError(f"unknown preset {key!r}; choose from {', '.join(PRESET_KEYS)}") from exc


def _timed(points: list[tuple[float, float, float]], weights: list[float], n: int) -> np.ndarray:
    """Evaluate the analytic segments at the actual sample times."""
    durations = np.asarray(weights, dtype=float)
    if len(points) != len(weights) + 1 or not len(weights) or not np.all(
        np.isfinite(durations) & (durations > 0)
    ):
        raise ValueError("Supply one positive duration per waypoint pair")
    times = np.r_[0.0, np.cumsum(durations)]
    sample = np.linspace(0.0, times[-1], n)
    i = np.searchsorted(times[1:-1], sample, side="right")
    s = min_jerk((sample - times[i]) / durations[i])
    pts = np.asarray(points)
    return pts[i] + s[:, None] * (pts[i + 1] - pts[i])


# During the pause the grippers hold opposite edges of a single cube.
HANDOVER_HALF_WIDTH = 0.04


def handover_anchor(arm: ArmTrace, k: int) -> np.ndarray:
    """Top centre position of the shared box inferred from one gripper."""
    shift = -np.sign(arm.model.base_offset[1]) * HANDOVER_HALF_WIDTH
    return arm.ee[k] + np.array([0.0, shift, 0.0])


def build_targets(key: str, n: int, side: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return world-frame (targets Nx3, payload Nx1) for a preset; `side` selects the dual-arm hand."""
    if not isinstance(n, int) or n < 2:
        raise ValueError("Use at least two trajectory samples")
    s = np.arange(n) / (n - 1)
    p = get_preset(key)
    if key == "optimus-reach":
        pts = [(0.36, -0.22, 0.34), (0.46, -0.12, 0.56), (0.50, 0.14, 0.54), (0.44, 0.28, 0.30), (0.42, 0.30, 0.44)]
        weights = [10, 10, 10, 6]
        path = _timed(pts, weights, n)
        pay = np.where(s < sum(weights[:3]) / sum(weights), p.payload, 0.0)
    elif key == "welding-arc":
        u = min_jerk(s)
        path = np.stack([0.62 + 0.14 * np.cos(np.pi * (0.1 + 0.8 * u)), -0.34 + 0.68 * u, 0.24 + 0.04 * np.sin(2 * np.pi * u)], axis=1)
        pay = np.full(n, p.payload)
    elif key == "pick-and-place":
        pts = [(0.62, -0.28, 0.42), (0.62, -0.28, 0.14), (0.62, -0.28, 0.50), (0.30, 0.50, 0.55), (0.22, 0.58, 0.22), (0.22, 0.58, 0.48), (0.55, 0.10, 0.55)]
        weights = [8, 8, 14, 8, 6, 8]
        path = _timed(pts, weights, n)
        carry = (s >= weights[0] / sum(weights)) & (s < sum(weights[:4]) / sum(weights))
        pay = np.where(carry, p.payload, 0.0)
    elif key == "singularity-dodge":
        u = min_jerk(s)
        r = 0.50 + 0.40 * np.sin(np.pi * u) ** 2
        ang = -0.9 + 1.8 * u
        path = np.stack([r * np.cos(ang), r * np.sin(ang), 0.40 + 0.10 * np.cos(2 * np.pi * u)], axis=1)
        pay = np.full(n, p.payload)
    elif key == "figure-eight":
        t = 2 * np.pi * s
        path = np.stack([0.55 + 0.10 * np.sin(2 * t), 0.26 * np.sin(t), 0.40 + 0.08 * np.sin(2 * t + np.pi / 2)], axis=1)
        pay = np.full(n, p.payload)
    elif key == "dual-arm-handover":
        if side < 0:  # giver: carries the payload from its own side to the centre, then retreats
            pts = [(0.30, -0.62, 0.32), (0.34, -0.40, 0.52), (0.30, -HANDOVER_HALF_WIDTH, 0.48), (0.30, -HANDOVER_HALF_WIDTH, 0.48), (0.34, -0.40, 0.50), (0.30, -0.62, 0.34)]
            path = _timed(pts, [1.0, 1.0, 0.6, 1.0, 1.0], n)
            pay = np.where(s < 0.5, p.payload, 0.0)
        else:  # receiver: waits at the centre, takes the payload and carries it to its own side
            pts = [(0.30, HANDOVER_HALF_WIDTH, 0.48), (0.30, HANDOVER_HALF_WIDTH, 0.48), (0.34, 0.40, 0.50), (0.30, 0.62, 0.34)]
            path = _timed(pts, [2.6, 1.0, 1.0], n)
            pay = np.where(s >= 0.5, p.payload, 0.0)
    else:
        raise KeyError(key)
    return path, pay


@dataclass
class Scenario:
    preset: Preset
    arms: list[ArmTrace]
    dt: float
    fps_frames: int

    @property
    def frames(self) -> int:
        return len(self.arms[0].q)


def dual_models() -> tuple[ArmModel, ArmModel]:
    left = right = HUMANOID
    left = ArmModel(left.name, left.a, left.alpha, (0.30,) + left.d[1:], left.limits, left.link_mass, (0.0, -0.40, 0.0), np.pi / 2)
    right = ArmModel(right.name, right.a, right.alpha, (0.30,) + right.d[1:], right.limits, right.link_mass, (0.0, 0.40, 0.0), -np.pi / 2)
    return left, right


def simulate(
    key: str,
    frames: int = 60,
    payload: float | None = None,
    damping: float | None = None,
    speed: float = 1.0,
    target_shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Scenario:
    p = get_preset(key)
    damp = p.damping if damping is None else damping
    if not isinstance(frames, int) or frames < 2 or not 0 < speed < np.inf:
        raise ValueError("Use at least two frames and positive finite speed")
    if payload is not None and not 0 <= payload < np.inf:
        raise ValueError("Payload must be a nonnegative finite mass")
    dt = p.duration / (frames - 1) / speed
    shift = np.asarray(target_shift, dtype=float)
    if shift.shape != (3,) or not np.isfinite(shift).all():
        raise ValueError("Target shift must contain three finite coordinates")

    def run(model: ArmModel, side: float = 0.0) -> ArmTrace:
        path, pay = build_targets(key, frames, side)
        if payload is not None:
            pay = np.where(pay > 0, payload, 0.0)
        path = path + shift
        seed = np.array([0.0, -1.0, -1.2, 0.0, -0.9, 0.0])
        if side:
            seed = np.array([0.0, -0.9, -1.1, 0.0, -0.9, 0.0])
        return simulate_arm(model, path, dt, payload=pay, damping=damp, q_seed=seed)

    if p.kind == "dual":
        left, right = dual_models()
        arms = [run(left, -0.40), run(right, 0.40)]
    else:
        model = HUMANOID if p.kind == "humanoid" else INDUSTRIAL
        arms = [run(model)]
    return Scenario(p, arms, dt, frames)


def telemetry(scn: Scenario) -> dict[str, float | str | None]:
    err = max(float(a.error_mm.max()) for a in scn.arms)
    rms = float(np.sqrt(np.mean(np.concatenate([a.error_mm for a in scn.arms]) ** 2)))
    power = np.sum([a.power for a in scn.arms], axis=0)
    angle = max((float(a.rotation_error_rad.max()) for a in scn.arms if a.rotation_error_rad is not None), default=None)
    return {
        "preset": scn.preset.key,
        "duration_s": (scn.frames - 1) * scn.dt,
        "max_rotation_error_rad": angle,
        "unconverged_arm_samples": sum(int((~a.converged).sum()) for a in scn.arms if a.converged is not None),
        "frames": scn.frames,
        "max_error_mm": round(err, 4),
        "rms_error_mm": round(rms, 4),
        "min_manipulability": round(min(float(a.manip.min()) for a in scn.arms), 5),
        "peak_torque_nm": round(max(float(np.abs(a.torque).max()) for a in scn.arms), 2),
        "peak_arm_power_w": round(max(float(a.power.max()) for a in scn.arms), 2),
        "peak_power_w": round(float(power.max()), 2),
        "absolute_mechanical_work_j": float(0.5 * scn.dt * (power[:-1] + power[1:]).sum()),
    }


def trajectory_json(scn: Scenario) -> dict:
    data = {
        "generator": "robotarm 1.0.0",
        "telemetry": telemetry(scn),
        "dt": scn.dt,
        "time_s": (np.arange(scn.frames) * scn.dt).tolist(),
        "arms": [
            {
                "model": a.model.name,
                "joint_angles_rad": np.round(a.q, 6).tolist(),
                "target_xyz_m": np.round(a.target, 6).tolist(),
                "end_effector_xyz_m": np.round(a.ee, 6).tolist(),
                "ik_error_mm": np.round(a.error_mm, 5).tolist(),
                "ik_rotation_error_rad": a.rotation_error_rad.tolist() if a.rotation_error_rad is not None else None,
                "ik_converged": a.converged.tolist() if a.converged is not None else None,
                "manipulability": np.round(a.manip, 6).tolist(),
                "joint_torque_nm": np.round(a.torque, 4).tolist(),
                "power_w": np.round(a.power, 4).tolist(),
                "payload_kg": np.round(a.payload, 4).tolist(),
            }
            for a in scn.arms
        ],
    }
    if scn.preset.kind == "dual":
        data["handover_anchor_xyz_m"] = [
            next((handover_anchor(a, k).tolist() for a in scn.arms if a.payload[k] > 0), None)
            for k in range(scn.frames)
        ]
    return data
