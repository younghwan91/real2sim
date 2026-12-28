"""What stands in the deck of the small run."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from real2sim.riders import belt, model
from real2sim.riders.bag import driver_bag
from real2sim.riders.cabin import Piece
from real2sim.riders.numbers import Numbers
from real2sim.riders.seating import Seated, posture

SEATED = Seated(
    hip=(-1.930, 0.330, 0.529), pelvis=24.0, chest=-12.3, neck=-4.0, thigh=20.1, shin=48.5, knees=0.32, ankles=0.32, foot=30.0, hands=None
)  # fmt: skip


def _cabin(names: list[str]) -> list[Piece]:
    """Square plates that slow down together."""
    t = np.arange(0, 0.0205, 0.001)
    way = np.stack([15 * t - 100 * t**2, 0 * t, 0 * t], 1)
    x = np.array([[0, 0, 0], [0, 0.3, 0], [0, 0.3, 0.3], [0, 0, 0.3]], float)
    turn = np.tile(np.eye(3), (len(t), 1, 1))
    return [
        Piece(name, x + [k, 0, 0], np.array([[0, 1, 2, 3]]), x.mean(0) + [k, 0, 0], turn, way, 0 * t, np.arange(4))
        for k, name in enumerate(names)
    ]


@pytest.fixture(scope="module")
def made() -> SimpleNamespace:
    at, numbers = posture(SEATED), Numbers()
    one = model.Model(numbers, 15.0, 0.015)
    one.cabin(_cabin(["wheel", "dashboard", "rails left", "pillars"]), np.arange(0, 0.0205, 0.001), 0.02)
    who = model.Rider("driver", 1, at, 30.0)
    one.rider(who)
    hip = np.array(SEATED.hip)
    line, solid = np.linspace(hip + [-0.2, 0.2, 0.6], hip + [0, -0.2, 0], 60), model.body_solid(at)
    one.belt(who, belt.strip(solid, line, 0.003, 0.06), belt.strip(solid, line[::-1], 0.003), "pillars", "rails left")
    one.tape("driver 1", line[0] + [0, 0, 0.3], one.handles.cloth["belt driver shoulder"][20], "pillars")
    bag = driver_bag(numbers.driver_litres, 0.03)
    one.bag("driver", bag.x, bag.faces, bag.x, bag.mouth, "wheel", 1e-3, (1.0, 1.0))
    one.meet(who, "driver")
    one.round_the_bag("driver", ["wheel", "dashboard"])
    return SimpleNamespace(text=one.finish(), handles=one.handles)


def _numbers(text: str, keyword: str) -> set[int]:
    return {int(n) for n in re.findall(rf"^/{keyword}/(\d+)", text, re.MULTILINE)}


def _asked(text: str, kind: str) -> list[int]:
    blocks = re.findall(rf"^/TH/{kind}/\d+\n.*\n.*\n((?:[ \d]+\n)+)", text, re.MULTILINE)
    return [int(n) for block in blocks for n in block.split()]


def test_histories_ask_for_bodies_volumes_and_springs_that_exist(made):
    bodies, volumes = _asked(made.text, "RBODY"), _asked(made.text, "MONV")
    assert set(bodies) <= _numbers(made.text, "RBODY") and set(volumes) <= _numbers(made.text, "MONVOL/AIRBAG1")
    assert {made.handles.numbers[main] for main in made.handles.pieces.values()} <= set(bodies)
    assert {made.handles.numbers[made.handles.bodies["driver"][name]] for name in ("head", "chest")} <= set(bodies)
    springs = re.findall(r"^/SPRING/\d+\n((?:[ \d]+\n)+)", made.text, re.MULTILINE)
    elements = {int(line.split()[0]) for block in springs for line in block.strip().split("\n")}
    assert (
        _asked(made.text, "SPRING") == list(made.handles.reels.values())
        and set(made.handles.reels.values()) <= elements
    )


def test_a_bag_meets_nothing_by_a_law_that_rises_without_end(made):
    contacts = re.findall(r"^/INTER/(TYPE\d+)/\d+\n(.*)\n", made.text, re.MULTILINE)
    of_bags = {kind for kind, title in contacts if "bag" in title}
    assert of_bags == {"TYPE23"} and len([1 for _, title in contacts if "bag" in title]) == 4


def test_a_tape_hangs_between_roof_and_belt_and_can_tear(made):
    ids, belt_ = made.handles.cloth["tape driver 1"], made.handles.cloth["belt driver shoulder"]
    assert ids[-1] == belt_[20] and len(ids) == model.TAPE_CELLS + 1
    x = {
        int(n): np.array(place.split(), float)
        for n, place in re.findall(r"^ *(\d+) (.*)$", made.text.split("/NODE\n")[1].split("\n/")[0], re.MULTILINE)
    }
    line = np.stack([x[int(n)] for n in ids])
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    assert np.allclose(steps, steps[0], rtol=1e-3)
    prop = made.text.split("\ntape driver 1\n")[1].split("\n")
    assert float(prop[2][-20:]) == pytest.approx(steps[0] * Numbers().tape_tears, rel=1e-3)
