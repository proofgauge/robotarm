"""Independent pose, virtual-work and aggregate telemetry checks."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from robotarm import INDUSTRIAL, fk, ik_dls, render_frame, simulate, simulate_arm, telemetry
from robotarm.cli import main
from robotarm.kinematics import G, joint_torques, numerical_jacobian, rotation_error
from robotarm.presets import trajectory_json
from robotarm.studio import _scenario, parse_params, studio_html

Q = np.array([0.1, -0.9, 1.3, 0.0, -1.0, 0.0])


def angular_distance(a, b):
    return np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1.0, 1.0))


@pytest.mark.parametrize("angle", [1e-10, 0.2, 1.9, np.pi - 1e-8, np.pi, np.pi + 1e-8])
def test_rotation_vector_matches_axis_angle(angle):
    current = fk(INDUSTRIAL, Q)[:3, :3]
    axis = np.array([1.0, 2.0, -1.5])
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    delta = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * skew @ skew
    error = rotation_error(current, delta @ current)
    assert np.linalg.norm(error) == pytest.approx(min(angle, 2 * np.pi - angle), abs=1e-10)
    assert np.linalg.norm(np.cross(axis, error)) < 1e-9
    if angle != np.pi:
        assert np.sign(error @ axis) == np.sign(np.sin(angle))


def test_reachable_half_turn_is_not_initially_converged():
    initial = fk(INDUSTRIAL, Q)
    target = initial[:3, :3] @ np.diag([-1, -1, 1])
    incomplete = ik_dls(INDUSTRIAL, initial[:3, 3], Q, target_rot=target, max_iter=1)
    assert not incomplete.converged and incomplete.rotation_error_rad > 2.0
    result = ik_dls(INDUSTRIAL, initial[:3, 3], Q, target_rot=target)
    final = fk(INDUSTRIAL, result.q)
    assert result.converged and result.error < 2e-5
    assert angular_distance(final[:3, :3], target) < 1e-3


def test_tolerance_and_rotation_input_are_respected():
    target = fk(INDUSTRIAL, Q)[:3, 3] + [0.0001, 0, 0]
    assert not ik_dls(INDUSTRIAL, target, Q, tol=1e-6, max_iter=0).converged
    assert ik_dls(INDUSTRIAL, target, Q, tol=1e-3, max_iter=0).converged
    with pytest.raises(ValueError):
        ik_dls(INDUSTRIAL, target, Q, target_rot=-np.eye(3))


def test_payload_matches_cartesian_virtual_work_once():
    qdd = np.array([0.8, -0.6, 1.3, 0.7, -1.0, 2.0])
    acceleration = np.array([0.5, -0.2, 1.0])
    payload = 5.0
    unloaded = joint_torques(INDUSTRIAL, Q, qdd, 0)
    loaded = joint_torques(INDUSTRIAL, Q, qdd, payload, acceleration)
    jac = numerical_jacobian(INDUSTRIAL, Q)
    expected = jac.T @ (payload * (acceleration + [0, 0, G]))
    np.testing.assert_allclose(loaded - unloaded, expected, atol=1e-7)
    diagonal = joint_torques(INDUSTRIAL, Q, qdd, payload)
    expected = payload * (G * jac[2] + np.sum(jac**2, axis=0) * qdd)
    np.testing.assert_allclose(diagonal - unloaded, expected, atol=1e-7)


def test_two_arm_simultaneous_power_and_time_axis():
    scene = simulate("dual-arm-handover", frames=20, speed=2.0)
    power = scene.arms[0].power + scene.arms[1].power
    data = json.loads(json.dumps(trajectory_json(scene), allow_nan=False))
    t = np.asarray(data["time_s"])
    assert t[0] == 0 and t[-1] == pytest.approx(scene.preset.duration / 2)
    assert data["telemetry"]["peak_power_w"] == pytest.approx(power.max(), abs=0.005)
    work = np.sum(np.diff(t) * (power[1:] + power[:-1]) / 2)
    assert data["telemetry"]["absolute_mechanical_work_j"] == pytest.approx(work)


def test_position_fallback_does_not_hide_orientation_error():
    scene = simulate("singularity-dodge", frames=40)
    arm = scene.arms[0]
    assert np.max(arm.error_mm) < 1.0
    missed = arm.rotation_error_rad >= 1e-3
    assert np.any(missed) and not np.any(arm.converged[missed])
    assert telemetry(scene)["unconverged_arm_samples"] == int((~arm.converged).sum())


def test_unconstrained_rotation_has_no_angle_measurement():
    scene = simulate("figure-eight", frames=4)
    scene.arms[0] = simulate_arm(INDUSTRIAL, scene.arms[0].target, scene.dt, tool_down=False)
    assert telemetry(scene)["max_rotation_error_rad"] is None
    assert trajectory_json(scene)["arms"][0]["ik_rotation_error_rad"] is None
    with render_frame(scene, 1, 480, 300) as image:
        assert image.size == (480, 300)


@pytest.mark.parametrize("args", [
    ["--speed", "0"], ["--frames", "1"], ["--payload", "-1"], ["--damping", "nan"],
    ["--preset", "pick-and-place", "--frames", "2", "--payload", "-1"],
])
def test_invalid_trajectory_writes_nothing(tmp_path, args):
    dest = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as exc:
        main(["trajectory", *args, "-o", str(dest)])
    assert exc.value.code == 2 and not dest.exists()


def test_timeline_reuses_one_trajectory():
    a = parse_params({"frame": ["0.15"]})
    b = parse_params({"frame": ["0.95"]})
    assert _scenario(a, frames=8) is _scenario(b, frames=8)
    assert _scenario(a, frames=8) is not _scenario({**b, "speed": 2}, frames=8)


def test_studio_script_syntax():
    script = studio_html().split("<script>")[1].split("</script>")[0]
    assert '.join("\\n")' in script
    if node := shutil.which("node"):
        subprocess.run([node, "--check"], input=script, text=True, check=True)
