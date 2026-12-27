"""Test suite for robotarm."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from robotarm import (
    HUMANOID,
    INDUSTRIAL,
    PRESET_KEYS,
    fk,
    fk_frames,
    ik_dls,
    jacobian,
    manipulability,
    min_jerk,
    render_frame,
    simulate,
    telemetry,
)
from robotarm.cli import main as cli_main
from robotarm.kinematics import (
    clamp_joints,
    joint_torques,
    min_jerk_segment,
    numerical_jacobian,
    simulate_arm,
)
from robotarm.presets import trajectory_json
from robotarm.studio import create_server, parse_params, studio_html

EXPECTED = {"optimus-reach", "welding-arc", "pick-and-place", "singularity-dodge", "figure-eight", "dual-arm-handover"}


def test_preset_table():
    assert set(PRESET_KEYS) == EXPECTED
    assert len(PRESET_KEYS) == 6


def test_dh_frames_are_rigid():
    q = np.array([0.3, -0.7, 1.1, 0.4, -0.8, 0.2])
    for t in fk_frames(INDUSTRIAL, q):
        r = t[:3, :3]
        assert np.allclose(r @ r.T, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(r), 1.0)


def test_analytic_jacobian_matches_numerical():
    rng = np.random.default_rng(3)
    for _ in range(8):
        q = rng.uniform(-1.5, 1.5, 6)
        assert np.allclose(jacobian(INDUSTRIAL, q)[:3], numerical_jacobian(INDUSTRIAL, q), atol=1e-6)


@pytest.mark.parametrize("model", [INDUSTRIAL, HUMANOID])
def test_fk_ik_roundtrip_sub_mm(model):
    rng = np.random.default_rng(11)
    ok = 0
    for _ in range(25):
        q_true = rng.uniform(-1.2, 1.2, 6)
        q_true[1] -= 0.6
        target = fk(model, q_true)[:3, 3]
        res = ik_dls(model, target, q_true + rng.normal(0, 0.15, 6), target_rot=fk(model, q_true)[:3, :3])
        if res.error < 1e-3:
            ok += 1
            assert np.linalg.norm(fk(model, res.q)[:3, 3] - target) * 1000 < 1.0
    assert ok >= 23


def test_joint_limit_clamping():
    q = np.array([10.0, -10.0, 10.0, 0.0, 9.0, -50.0])
    c = clamp_joints(INDUSTRIAL, q)
    for v, (lo, hi) in zip(c, INDUSTRIAL.limits, strict=True):
        assert lo <= v <= hi
    res = ik_dls(INDUSTRIAL, np.array([5.0, 5.0, 5.0]), np.zeros(6), max_iter=40)
    for v, (lo, hi) in zip(res.q, INDUSTRIAL.limits, strict=True):
        assert lo - 1e-12 <= v <= hi + 1e-12
    assert not res.converged


def test_manipulability_positive_and_drops_at_boundary():
    q = np.array([0.2, -0.8, 1.2, 0.1, 0.7, 0.0])
    assert manipulability(INDUSTRIAL, q) > 0
    stretched = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert manipulability(INDUSTRIAL, stretched) < manipulability(INDUSTRIAL, q)


def test_min_jerk_properties():
    assert min_jerk(0.0) == 0.0
    assert min_jerk(1.0) == 1.0
    assert np.isclose(min_jerk(0.5), 0.5)
    s = np.linspace(0, 1, 50)
    assert np.all(np.diff(min_jerk(s)) >= 0)
    seg = min_jerk_segment(np.zeros(3), np.ones(3), 21)
    v = np.diff(seg[:, 0])
    assert v[0] < v[len(v) // 2] and v[-1] < v[len(v) // 2]


def test_torque_scales_with_payload():
    q = np.array([0.1, -0.9, 1.3, 0.0, -1.0, 0.0])
    t0 = joint_torques(INDUSTRIAL, q, np.zeros(6), 0.0)
    t1 = joint_torques(INDUSTRIAL, q, np.zeros(6), 5.0)
    t2 = joint_torques(INDUSTRIAL, q, np.zeros(6), 10.0)
    assert np.abs(t1[1]) > np.abs(t0[1])
    assert np.abs(t2[1]) > np.abs(t1[1])
    a = simulate("pick-and-place", frames=30, payload=2.0)
    b = simulate("pick-and-place", frames=30, payload=8.0)
    assert telemetry(b)["peak_torque_nm"] > telemetry(a)["peak_torque_nm"]


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_scenarios_track_with_sub_mm_accuracy(key):
    scn = simulate(key, frames=40)
    t = telemetry(scn)
    assert t["max_error_mm"] < 1.0
    assert t["min_manipulability"] > 0
    assert t["peak_torque_nm"] > 0
    for arm in scn.arms:
        assert arm.q.shape == (40, 6)
        for j, (lo, hi) in enumerate(arm.model.limits):
            assert np.all(arm.q[:, j] >= lo - 1e-9) and np.all(arm.q[:, j] <= hi + 1e-9)


def test_figure_eight_is_closed_loop():
    a = simulate("figure-eight", frames=50).arms[0]
    assert np.linalg.norm(a.ee[0] - a.ee[-1]) < 1e-3


def test_deterministic_trajectories():
    a = trajectory_json(simulate("welding-arc", frames=30))
    b = trajectory_json(simulate("welding-arc", frames=30))
    assert json.dumps(a) == json.dumps(b)


def test_dual_arm_meets_at_handover():
    scn = simulate("dual-arm-handover", frames=61)
    left, right = scn.arms
    k = 30
    assert np.linalg.norm(left.ee[k] - right.ee[k]) < 0.3
    assert left.payload[5] > 0.45 and right.payload[5] < 0.45
    assert right.payload[-1] > 0.45


def test_simulate_arm_speed_changes_power():
    path = np.stack([np.full(20, 0.55), np.linspace(-0.2, 0.2, 20), np.full(20, 0.4)], axis=1)
    slow = simulate_arm(INDUSTRIAL, path, dt=0.2)
    fast = simulate_arm(INDUSTRIAL, path, dt=0.05)
    assert fast.power.max() > slow.power.max()


def test_renderer_frame_and_sheet(tmp_path):
    scn = simulate("figure-eight", frames=12)
    img = render_frame(scn, 6, 480, 300)
    assert img.size == (480, 300)
    assert np.asarray(img).std() > 10
    from robotarm.renderer import render_proof_sheet

    out = render_proof_sheet(tmp_path / "sheet.png", frames=12)
    with Image.open(out) as image:
        assert image.size == (1984, 912)


def test_demo_gif(tmp_path):
    from robotarm.renderer import render_demo_gif

    out = render_demo_gif(tmp_path / "demo.gif", presets=("figure-eight",), frames_per=4)
    with Image.open(out) as im:
        assert im.size == (480, 270)
        assert im.n_frames == 4


def test_cli(tmp_path, capsys):
    assert cli_main(["list"]) == 0
    assert "figure-eight" in capsys.readouterr().out
    png = tmp_path / "f.png"
    assert cli_main(["render", "--preset", "optimus-reach", "--frames", "10", "-o", str(png)]) == 0
    with Image.open(png) as image:
        assert image.size == (960, 600)
    js = tmp_path / "t.json"
    assert cli_main(["trajectory", "--preset", "pick-and-place", "--frames", "10", "--payload", "4", "-o", str(js)]) == 0
    data = json.loads(js.read_text())
    assert len(data["arms"][0]["joint_angles_rad"]) == 10
    with pytest.raises(SystemExit):
        cli_main(["render", "--preset", "nope", "-o", str(png)])


def test_studio_params_and_html():
    html = studio_html()
    for key in EXPECTED:
        assert key in html
    p = parse_params({"preset": ["welding-arc"], "tx": ["0.1"], "payload": ["3"]})
    assert p["preset"] == "welding-arc" and p["target_shift"][0] == 0.1 and p["payload"] == 3.0
    with pytest.raises(KeyError):
        parse_params({"preset": ["bad"]})


def test_studio_server_endpoints():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert b"ROBOTARM STUDIO" in urllib.request.urlopen(base + "/").read()
        png = urllib.request.urlopen(base + "/api/render.png?preset=dual-arm-handover&frame=0.5").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        tel = json.loads(urllib.request.urlopen(base + "/api/telemetry?preset=pick-and-place&payload=5").read())
        assert tel["preset"] == "pick-and-place"
        traj = json.loads(urllib.request.urlopen(base + "/api/trajectory.json?preset=figure-eight").read())
        assert traj["arms"][0]["joint_torque_nm"]
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/telemetry?preset=bad")
        with e.value as response:
            assert response.code == 400
    finally:
        server.shutdown()
        server.server_close()
