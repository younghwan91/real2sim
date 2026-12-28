"""The two bags as they are sewn, and the deck that folds them."""

import numpy as np
import pytest

from real2sim.riders import bag, press
from real2sim.riders.numbers import Numbers

BAGS = {"driver": bag.driver_bag(56.0, 0.02), "passenger": bag.passenger_bag(0.36, 0.02)}


@pytest.mark.parametrize("name", BAGS)
def test_a_bag_is_closed_and_its_front_looks_out(name):
    sewn = BAGS[name]
    edges = np.concatenate([sewn.faces[:, [k, (k + 1) % 3]] for k in range(3)])
    there, back = {tuple(e) for e in edges}, {tuple(e[::-1]) for e in edges}
    assert len(there) == len(edges) and there == back
    assert bag.volume(sewn.x, sewn.faces) > 0


def test_the_bags_hold_what_the_survey_says():
    """NHTSA's means: 56 litres for a driver, of two discs blown up, and 120 for a passenger. Flat sides bulge by a fifth."""
    radius = bag.flat_radius(56.0)
    assert 1.2186 * radius**3 == pytest.approx(0.056)
    assert bag.area(BAGS["driver"].x, BAGS["driver"].faces) == pytest.approx(2 * np.pi * radius**2, rel=0.01)
    assert 120 / 1.25 < 1e3 * bag.volume(BAGS["passenger"].x, BAGS["passenger"].faces) < 120


def test_the_driver_has_the_mouth_behind_and_the_straps_inside():
    sewn = BAGS["driver"]
    assert np.hypot(*sewn.x[sewn.mouth, :2].T).max() < 0.06 and (sewn.x[sewn.mouth, 2] < 0.002).all()
    reach = np.linalg.norm(sewn.x[sewn.strings[:, 0]] - sewn.x[sewn.strings[:, 1]], axis=1)
    assert (reach < sewn.strap).all()  # loose until the bag is deep


@pytest.mark.parametrize("name", BAGS)
def test_the_box_has_room_for_the_mouth(name):
    """A wall that cuts it would tear the cloth."""
    sewn = BAGS[name]
    x = sewn.x[sewn.mouth] * [1, sewn.neck, 1]
    for axis, (low, high) in enumerate(sewn.box):
        assert low <= x[:, axis].min() + 1e-9 and x[:, axis].max() <= high


def test_the_press_names_every_corner_once():
    sewn = BAGS["driver"]
    text = press.deck(sewn, Numbers())
    nodes = text.split("/NODE\n")[1].split("\n/")[0].strip().split("\n")
    assert [int(line[:10]) for line in nodes] == list(range(1, len(nodes) + 1))
    assert np.allclose([float(v) for v in nodes[5][10:].split()], sewn.x[5], atol=1e-8)
    assert text.count("/RWALL/PLANE/") == 6 and text.endswith("/END\n")


def test_stretch_of_a_sheet_pulled_one_way():
    x, faces, _ = bag.cushion(0.2, 0.02)
    assert bag.stretch(x * [1.3, 1, 1], faces, x) == pytest.approx(1.3, abs=1e-6)
