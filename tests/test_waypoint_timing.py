"""Frame count must not redefine path geometry or load transfer."""

import numpy as np
import pytest

from robotarm import simulate
from robotarm.presets import build_targets, handover_anchor, trajectory_json


@pytest.mark.parametrize("preset,side", [
    ("pick-and-place", 0), ("optimus-reach", 0),
    ("dual-arm-handover", -0.4), ("dual-arm-handover", 0.4),
])
@pytest.mark.parametrize("count", [21, 53, 88])
def test_common_samples_are_identical(preset, side, count):
    a, load = build_targets(preset, count, side)
    b, fine = build_targets(preset, count * 2 - 1, side)
    np.testing.assert_allclose(a, b[::2], atol=1e-12)
    np.testing.assert_array_equal(load, fine[::2])


def test_pick_and_place_load_switches_on_the_actual_waypoints():
    xyz, load = build_targets("pick-and-place", 53)
    np.testing.assert_allclose(xyz[8], [0.62, -0.28, 0.14])
    np.testing.assert_allclose(xyz[38], [0.22, 0.58, 0.22])
    np.testing.assert_array_equal(np.flatnonzero(load), np.arange(8, 38))
    np.testing.assert_allclose(xyz[4], (xyz[0] + xyz[8]) / 2)
    assert not simulate("pick-and-place", frames=15, payload=0).arms[0].payload.any()


@pytest.mark.parametrize("count", [40, 41])
def test_handover_uses_one_box_and_one_load(count):
    scene = simulate("dual-arm-handover", frames=count, payload=0.2)
    a, b = scene.arms
    np.testing.assert_allclose(a.payload + b.payload, 0.2)
    k = count // 2
    assert a.payload[k - 1] and b.payload[k]
    np.testing.assert_allclose(handover_anchor(a, k), handover_anchor(b, k), atol=4e-5)
    anchors = np.asarray(trajectory_json(scene)["handover_anchor_xyz_m"])
    np.testing.assert_allclose(anchors[k], anchors[k - 1], atol=4e-5)


def test_invalid_target_shape_cannot_broadcast_to_an_entire_trajectory():
    with pytest.raises(ValueError):
        simulate("figure-eight", target_shift=(1.0,))
