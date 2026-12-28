"""What stands in the deck of the small run."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

from real2sim.riders import belt, model
from real2sim.riders.bag import driver_bag, flat_radius
from real2sim.riders.cabin import Piece, Surface
from real2sim.riders.hybrid3 import BODIES
from real2sim.riders.numbers import Numbers
from real2sim.riders.seating import Seated, posture

SEATED = Seated(
    hip=(-1.930, 0.330, 0.529), pelvis=24.0, chest=-12.3, neck=-4.0, thigh=20.1, shin=48.5, knees=0.32, ankles=0.32, foot=30.0, hands=None
)  # fmt: skip


def _cabin(names: list[str]) -> list[Surface]:
    """Square plates that slow down together."""
    t = np.arange(0, 0.0205, 0.001)
    way = np.stack([15 * t - 100 * t**2, 0 * t, 0 * t], 1)
    x = np.array([[0, 0, 0], [0, 0.3, 0], [0, 0.3, 0.3], [0, 0, 0.3]], float)
    turn = np.tile(np.eye(3), (len(t), 1, 1))
    made = []
    for k, name in enumerate(names):
        its = x + [k, 0, 0]
        piece = Piece(name, its, its.mean(0), turn, way, np.zeros(4), np.arange(4))
        made.append(Surface(name, its, np.array([[0, 1, 2, 3]]), np.zeros(4, int), [piece]))
    return made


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
    if kind in ("SPRING", "NODE"):  # one in a line, a node with the number of its axes behind it
        rows = [line.split() for block in blocks for line in block.strip().split("\n")]
        assert {len(row) for row in rows} == {1 if kind == "SPRING" else 2}
        return [int(row[0]) for row in rows]
    return [int(n) for block in blocks for n in block.split()]


def test_histories_ask_for_bodies_volumes_and_springs_that_exist(made):
    bodies, volumes = _asked(made.text, "RBODY"), _asked(made.text, "MONV")
    assert set(bodies) <= _numbers(made.text, "RBODY") and set(volumes) <= _numbers(made.text, "MONVOL/AIRBAG1")
    assert {made.handles.numbers[main] for main in made.handles.pieces.values()} <= set(bodies)
    assert {made.handles.bodies["driver"][name] for name in ("head", "chest")} <= set(_asked(made.text, "NODE"))
    springs = re.findall(r"^/SPRING/\d+\n((?:[ \d]+\n)+)", made.text, re.MULTILINE)
    elements = {int(line.split()[0]) for block in springs for line in block.strip().split("\n")}
    asked = set(_asked(made.text, "SPRING"))
    assert set(made.handles.reels.values()) <= asked <= elements


def _contacts(text: str) -> list[tuple[str, str, list[str]]]:
    """Kind, title and cards of every contact."""
    found = re.findall(r"^/INTER/(TYPE\d+)/\d+\n(.*)\n((?:[^/].*\n)+)", text, re.MULTILINE)
    return [(kind, title, cards.split("\n")) for kind, title, cards in found]


def test_only_what_is_soft_and_deep_has_a_law_that_rises_without_end(made):
    """When the gap of such a law closes the engine makes the corner as heavy as it takes. A corner of a belt that carries 4.7 kN around a chest
    presses with 60 N: three times that leaves a quarter of the jacket."""
    n = Numbers()
    assert n.jacket_n_m * 0.75 * n.jacket / 0.25 > 3 * 60
    for kind, title, cards in _contacts(made.text):
        gap = float(cards[3][40:60])
        assert kind == "TYPE23" or gap >= 0.025, title
    assert len([1 for kind, title, _ in _contacts(made.text) if kind == "TYPE23" and "bag" in title]) == 4


def test_a_corner_of_the_bag_may_touch_dozens_of_layers_without_becoming_heavier(made):
    """The step allows a corner so many N/m, and the engine counts damping over step as stiffness."""
    n, step = Numbers(), 3e-6
    corner = n.cloth_kg_m3 * n.cloth_thick * 0.012**2 * np.sqrt(3) / 2
    allowed = 2 * corner / (step / 0.9) ** 2
    for kind, title, cards in _contacts(made.text):
        if kind == "TYPE23" and "bag" in title:
            stiff, damped = float(cards[3][:20]), float(cards[4][40:60])
            assert 30 * (stiff + damped * np.sqrt(2 * stiff * corner) / step) < allowed, title


def test_the_cabin_weighs_little_beside_the_riders(made):
    bodies = dict(re.findall(r"^/RBODY/(\d+)\n.*\n(.*)\n", made.text, re.MULTILINE))
    kg = {int(number): float(card[40:60]) for number, card in bodies.items()}
    cabin = sum(kg[made.handles.numbers[main]] for main in made.handles.pieces.values())
    parts = [*made.handles.bodies["driver"].values(), made.handles.ribs["driver"].main]
    riders = sum(kg[made.handles.numbers[main]] for main in parts)
    assert riders == pytest.approx(75.9, abs=0.5) and cabin < 0.1 * riders


def test_a_tape_hangs_between_roof_and_belt_and_tears_at_its_weakest_place(made):
    ids, belt_ = made.handles.cloth["tape driver 1"], made.handles.cloth["belt driver shoulder"]
    assert ids[-1] == belt_[20] and len(ids) == model.TAPE_CELLS + 1
    x = {
        int(n): np.array(place.split(), float)
        for n, place in re.findall(r"^ *(\d+) (.*)$", made.text.split("/NODE\n")[1].split("\n/")[0], re.MULTILINE)
    }
    line = np.stack([x[int(n)] for n in ids])
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    assert np.allclose(steps, steps[0], rtol=1e-3)
    tears = made.handles.tears["tape driver 1"]
    assert (tears == Numbers().tape_tears).sum() == 1 and np.sort(tears)[1] > 1.2 * tears.min()
    props = [text.split("\n") for text in made.text.split("/PROP/TYPE4/")[1:]]
    said = {float(lines[4][-20:]) for lines in props if lines[1] == "tape driver 1"}
    assert sorted(said) == pytest.approx(steps[0] * np.unique(tears), rel=1e-3)


def test_the_ribs_hang_on_the_spine_and_weigh_what_the_chest_lacks(made):
    ribs = made.handles.ribs["driver"]
    assert ribs.spring in _asked(made.text, "SPRING")
    kg = {
        int(number): float(card[40:60])
        for number, card in re.findall(r"^/RBODY/(\d+)\n.*\n(.*)\n", made.text, re.MULTILINE)
    }
    chest, plate = (kg[made.handles.numbers[main]] for main in (made.handles.bodies["driver"]["chest"], ribs.main))
    assert chest + plate == pytest.approx(BODIES["chest"].kg) and plate == pytest.approx(Numbers().ribs_kg)


def test_the_gas_cools_and_the_cloth_leaks(made):
    cards = made.text.split("/MONVOL/AIRBAG1/")[1].split("\n")
    n = Numbers()
    assert float(cards[2][20:40]) == pytest.approx(n.bag_heat)
    vents = [float(card[20:40]) for card in cards[7:9] if len(card) >= 40]
    cloth = 2 * np.pi * flat_radius(n.driver_litres) ** 2
    assert max(vents) == pytest.approx(1e-3 + n.bag_leak * cloth, rel=0.03)
