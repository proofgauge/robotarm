"""robotarm: 6-DOF robotic arm IK, minimum-jerk trajectory and torque telemetry simulator."""

from .kinematics import (
    HUMANOID,
    INDUSTRIAL,
    ArmModel,
    ArmTrace,
    fk,
    fk_frames,
    ik_dls,
    jacobian,
    manipulability,
    min_jerk,
    simulate_arm,
)
from .presets import (
    PRESET_KEYS,
    PRESETS,
    Preset,
    Scenario,
    get_preset,
    list_presets,
    simulate,
    telemetry,
)
from .renderer import render_demo_gif, render_frame, render_proof_sheet

__all__ = [
    "HUMANOID",
    "INDUSTRIAL",
    "PRESETS",
    "PRESET_KEYS",
    "ArmModel",
    "ArmTrace",
    "Preset",
    "Scenario",
    "fk",
    "fk_frames",
    "get_preset",
    "ik_dls",
    "jacobian",
    "list_presets",
    "manipulability",
    "min_jerk",
    "render_demo_gif",
    "render_frame",
    "render_proof_sheet",
    "simulate",
    "simulate_arm",
    "telemetry",
]

__version__ = "1.0.0"
