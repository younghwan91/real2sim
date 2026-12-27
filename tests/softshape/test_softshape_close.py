"""The method against pillows of known shape, seen from one side. What it never saw is what counts."""

import numpy as np
import pytest
from softshape_mock import apart, camera, look, pillow, tips

from real2sim.contract import Refused
from real2sim.softshape import pillow as method
from real2sim.softshape.bend import on_top

TOLD = method.Cut((0.508, 0.66), 0.08)


def closed(true, touched=None):
    seen = look(camera(), {"pillow": true})
    return method.close(camera(), {"pillow": TOLD}, seen.masks, seen.lines, seen.points, np.inf, touched)["pillow"]


def test_a_contact_that_cannot_be_is_refused():
    true = pillow((0.508, 0.66), 36, (-0.12, 0.9), 0.03)
    with pytest.raises(Refused, match="touch_off"):
        closed(true, {"pillow": np.array([-0.13, 0.9, 0.02])})


def test_nothing_in_sight_is_refused():
    true = pillow((0.508, 0.66), 36, (-0.12, 0.9), 0.03)
    seen = look(camera(), {"pillow": true})
    with pytest.raises(Refused, match="not_seen"):
        method.evidence(
            camera(), "pillow", {"pillow": 0 * seen.masks["pillow"]}, seen.lines["pillow"], seen.points, np.inf
        )


def test_a_lower_top_leaves_the_seam_and_the_place_under_the_weight():
    shape, spot = pillow((0.508, 0.66), 36, (-0.12, 0.9), 0.0), np.array([-0.12, 0.92])
    which, goal, normal = method._lower(shape, spot, 0.007)
    down = shape.vertices[which, 2] - goal[:, 2]
    y = shape.vertices[which, 1]
    assert 0.0055 < down.max() < 0.007 and 0.08 < spot[1] - y[down.argmax()] < 0.15
    assert y.max() < spot[1] and not np.isin(which, shape.seam).any() and (shape.flat[which, 0] == 1).all()
    assert np.allclose(np.linalg.norm(normal, axis=1), 1) and (normal[down > 0.004, 2] > 0.5).all()


@pytest.mark.slow
def test_the_hidden_part_when_the_cut_is_right():
    true = pillow((0.508, 0.66), 36, (-0.12, 0.9), 0.035, gathered=0.08)
    top = np.array([-0.13, 0.9, on_top(true, (-0.13, 0.9))[2]])
    found = closed(true, {"pillow": top})
    off = apart(true, found.shape, camera())
    assert np.median(off["hidden"]) < 0.005 and np.quantile(off["hidden"], 0.95) < 0.03
    assert np.linalg.norm(tips(true) - tips(found.shape), axis=1).max() < 0.05
    assert np.quantile(found.shape.stretch()[:, 0], 0.95) < 0.02
    assert abs(on_top(found.shape, top[:2])[2] - top[2]) < 0.002


@pytest.mark.slow
def test_the_picture_does_not_tell_the_cut():
    """A pillow 4 cm deeper than it is told fits its picture as well, and its back is centimetres off: whoever needs the back has to know
    the cut from elsewhere."""
    true = pillow((0.53, 0.70), 38, (-0.12, 0.92), -0.07)
    found = closed(true)
    assert method.misses(found.shape, camera(), found.see)["outline_median"] < 1.0
    assert 0.03 < np.linalg.norm(tips(true) - tips(found.shape), axis=1)[2:].min() < 0.12
