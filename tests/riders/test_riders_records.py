"""What is read out of the histories of the small run."""

import numpy as np
import pytest

from real2sim.contract import Refused
from real2sim.contract.crash import SIGNAL
from real2sim.engines.courant.files import Histories
from real2sim.riders import records
from real2sim.riders.cabin import Piece
from real2sim.riders.compose import Composed
from real2sim.riders.hybrid3 import turn
from real2sim.riders.model import Handles, Ribs
from real2sim.riders.outcome import Went

T = np.arange(0, 0.0501, 1e-4)


@pytest.fixture
def made() -> tuple[Handles, Histories, Went]:
    """One rider whose head turns by 10 rad/s about y and slows down by 300 m/s2, whose belt pulls with 2 kN, and who pushes with 5 kN."""
    handles = Handles(
        bodies={"driver": {"head": 7, "chest": 8, "pelvis": 9}}, axes={"driver": {n: np.array([k, k + 1, k + 2]) for n, k in (("head", 1), ("chest", 4), ("pelvis", 7))}},
        pieces={"wheel": 20, "floor": 21}, volumes={"driver": 30}, reels={"driver": 40}, ribs={"driver": Ribs(50, 41)}, rings={"driver": 10}, cloth={"belt driver shoulder": np.arange(11, 16)}, numbers={7: 107, 8: 108, 9: 109, 20: 120, 21: 121},
    )  # fmt: skip
    speed = np.stack([15 - 300 * T, 0 * T, 0 * T], 1)
    bag = np.zeros((len(T), 9))
    bag[:, 1], bag[:, 2] = 0.05, 101325.0 + 2e4 * (T > 0.02)
    spring = np.zeros((len(T), 15))
    spring[:, 1] = 2000.0
    ribs = np.zeros((len(T), 15))
    ribs[:, 7] = -0.03 * T / T[-1]
    push = lambda newton: np.stack([newton * T, 0 * T, 0 * T], 1)
    things = {
        **{("bodies", main): speed.copy() for main in (7, 8, 9)},
        ("bags", 30): bag,
        ("reels", 40): spring,
        ("ribs", 41): ribs,
    }
    things |= {("cabin", 120): push(4000.0), ("cabin", 121): push(1000.0)}
    whole = {
        name: 0 * T + value
        for name, value in (
            ("kinetic", 9e3),
            ("rotation", 1e3),
            ("internal", 2e3),
            ("contact", 1e2),
            ("hourglass", 0.0),
            ("springs", 5.0),
            ("external", 0.0),
            ("total", 1.2e4),
            ("mass", 212.1),
            ("added_mass", 2.1),
        )
    }
    clock = np.arange(0, 0.0501, 1e-3)
    x = np.zeros((len(clock), 15, 3))
    x[:, 10:] = [0.03, 0.04, 0.0]  # the belt leads from its ring at 0 three fifths ahead
    for k, t in enumerate(clock):
        R = turn("y", 10 * t)
        for first in (0, 3, 6):
            x[k, first + 1], x[k, first + 2] = R[:, 0], R[:, 1]
    return handles, Histories(T, whole, things), Went(clock, x)


def test_the_head_feels_along_its_own_axes(made):
    signals = records.signals(*made[1:], made[0])
    assert all(SIGNAL.fullmatch(name) for name in signals)
    clock, felt = signals["accel:driver_head:x"]
    assert felt == pytest.approx(-300 * np.cos(10 * clock), abs=1.0)
    clock, felt = signals["accel:driver_head:z"]
    assert felt == pytest.approx(-300 * np.sin(10 * clock), abs=1.0)
    assert signals["energy:kinetic"][1] == pytest.approx(1e4) and signals["added_mass"][1] == pytest.approx(0.01)


def test_the_summary_says_what_belts_and_bags_did(made):
    told = records.summary(made[1], made[0])
    assert told["belt_kn"] == {"driver": 2.0}
    assert told["bag_kpa"] == {"driver": 20.0} and told["bag_litres"] == {"driver": 50}
    assert told["chest_mm"] == {"driver": 30.0}
    assert told["added_mass"] == pytest.approx(0.01)


def test_what_leaves_a_bag_is_what_goes_through_its_holes(made):
    """Through 10 cm2 at 400 m/s, thinned by the way out: 1/3 of the density of air at the 800 K that it had inside."""
    handles, taken, _ = made
    bag = taken.things["bags", 30]
    bag[:, 4], bag[:, 5], bag[:, 6] = 800.0, 1e-3, 400.0
    said = records.vented(taken, handles)["driver"]
    assert said["ms"][:3] == [0.0, 1.0, 2.0] and {len(said[name]) for name in ("ms", "kg_s", "kelvin", "mps")} == {51}
    assert said["gas_kg"] == pytest.approx(0.035, abs=0.001)  # NCAC's driver inflator
    kelvin = 800 - 400.0**2 / 2 / 1530
    assert said["kelvin"][25] == pytest.approx(kelvin, abs=1)
    assert said["kg_s"][25] == pytest.approx(101325 * 0.0247 / 8.314 / kelvin * 1e-3 * 400, rel=0.01)


def test_a_rider_who_is_thrown_off_his_seat_is_refused(made):
    """Who sits still has a speed that does not change. 7 m/s2 upwards are 0.7 times the weight more."""
    handles, taken, _ = made
    assert records.at_the_touch(taken, handles) == {"driver": pytest.approx(1.0)}
    for main in (7, 8, 9):
        taken.things["bodies", main][:, 2] = 7 * T
    with pytest.raises(Refused, match="not_at_rest: .*1.71"):
        records.at_the_touch(taken, handles)


def test_what_the_riders_do_to_the_car_beyond_their_weight(made):
    """They push with 5 kN and pull ahead at the ring with 3/5 of 2; fixed to a car that slows down by 40 m/s2 their 200 kg would push with 8."""
    handles, taken, went = made
    t, beyond = records.beyond_their_weight(
        taken, handles, went, np.array([0, 0.025, 0.05]), np.array([15.0, 14.0, 13.0]), 200.0
    )
    assert beyond[10:-10] == pytest.approx(5000 + 1200 - 8000, abs=50) and len(t) == len(beyond)


def test_the_way_of_a_car_that_is_pushed_a_little(made):
    t = np.linspace(0, 0.1, 1001)
    assert records.way(t, 0 * t + 1000.0, 1000.0)[-1] == pytest.approx(0.5 * 1.0 * 0.1**2, rel=0.01)


def test_the_books_of_the_momentum(made):
    """200 kg of riders lose what the car takes up, 6.2 kN: that leaves nothing. When the car took up a tenth less that would show."""
    handles, taken, went = made
    clock = np.arange(-1, 51) / 1000
    way = np.stack([15 * clock - 20 * np.maximum(clock, 0) ** 2, 0 * clock, 0 * clock], 1)
    seat = Piece(
        "rails left",
        np.zeros((1, 3)),
        np.zeros(3),
        np.tile(np.eye(3), (len(clock), 1, 1)),
        way,
        np.zeros(1),
        np.zeros(1, int),
    )
    composed = Composed("", handles, 0.0, 0.0, {"rails left": seat}, {}, np.eye(4))
    taken.whole["momentum_x"] = 200 * 15 - 6200 * T + 1.0 * (15 - 40 * T)
    assert records.on_the_car(taken, composed, went, clock)["momentum_off"] < 0.002
    taken.whole["momentum_x"] -= 620 * T
    assert records.on_the_car(taken, composed, went, clock)["momentum_off"] == pytest.approx(
        620 * T[-1] / 3000, rel=0.1
    )
