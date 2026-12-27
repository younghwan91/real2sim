"""The fall of a drawn ball and block, measured in the pictures, against what is true of them."""

import drawn_fall as drawn
import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.fall import modules

LAST = {"ball": [6, 9], "block": [5, 8]}
TOLD = {
    "ball": {"id": "ball", "kind": "sphere", "size_m": [drawn.BALL]},
    "block": {"id": "block", "kind": "box", "size_m": list(drawn.BLOCK), "rounding_m": drawn.ROUND},
}
DOWN = np.array([0, np.cos(drawn.TILT), np.sin(drawn.TILT)])
TURN = np.stack(
    [[1, 0, 0], [0, -np.sin(drawn.TILT), np.cos(drawn.TILT)], [0, -np.cos(drawn.TILT), -np.sin(drawn.TILT)]]
)


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    return drawn.draw(tmp_path_factory.mktemp("fall"))


def measured(film, name, size_free=False, down=DOWN, curve=None):
    clip, masks = film
    want = {
        "focal_px": [drawn.FOCAL * clip.size[0], 10.0], "readout_s": clip.readout_s, "hangs": drawn.HANGS, "falls": LAST, "curve": curve,
    }  # fmt: skip
    return modules._flight(clip, masks, TOLD[name], want, down, size_free)


def world(found):
    p = found.path
    return (
        TURN @ p.pos + [0, 0, drawn.HEIGHT],
        TURN @ p.vel,
        geom.mat_to_quat(TURN @ geom.quat_to_mat(p.quat)),
        TURN @ p.spin,
    )


BOTH = ["ball", pytest.param("block", marks=pytest.mark.slow)]  # the block takes half a minute


@pytest.mark.parametrize("name", BOTH)
def test_place_speed_and_spin(film, name):
    found, true, t = measured(film, name), drawn.falls()[name], LAST[name][1] / 30
    pos, vel, quat, spin = world(found)
    (at,), (turned,) = true(np.array([t]))
    off = pos - at
    assert np.abs(off[[0, 2]]).max() < 2e-3  # across the view
    assert abs(off[1]) < 8e-3  # along it: 1.2 % of the distance
    assert np.abs(vel - true.speed(t)).max() < 0.05
    assert abs(found.let_go - true.let_go) < 0.15 / 30
    if name == "block":  # the same block after half a turn about any of its axes
        turns = [geom.quat_mul(quat, q) for q in np.eye(4)]
        assert np.degrees(min(geom.quat_angle(q, turned) for q in turns)) < 3
        assert np.abs(spin - true.spin).max() < 0.5


@pytest.mark.slow
@pytest.mark.parametrize("name", ["ball", "block"])
def test_gravity_tells_the_size(film, name):
    larger, sigma = measured(film, name, size_free=True).larger
    assert abs(larger - 1) < 0.02
    assert 0 < sigma < 0.02


@pytest.mark.slow
def test_the_way_of_the_fall_tells_the_tilt_of_the_camera(film):
    guess = modules._down(np.radians(8.0), 0.0)
    (tilt, sigma), (roll, _) = modules._tilt({name: measured(film, name, down=guess) for name in TOLD})
    assert abs(tilt - drawn.TILT) < 2 * sigma
    assert abs(np.degrees(roll)) < 1.5


@pytest.mark.slow
def test_the_curve_of_the_camera_is_found_on_the_ball(tmp_path):
    bent = drawn.draw(tmp_path, curve=1.4)
    found = measured(bent, "ball")
    assert abs(found.curve - 1.4) < 0.12
    assert abs(world(found)[0][2] - drawn.falls()["ball"](np.array([9 / 30]))[0][0, 2]) < 1.5e-3
