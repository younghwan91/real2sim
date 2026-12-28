"""The tape measure and the energy: on a car that is crushed by known amounts, and on signals whose balance is known."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Course, geom
from real2sim.crash.exam import after, lab, run
from real2sim.crash.exam.rules import Rules

RULES = Rules.read()


def standing(crash, own: np.ndarray, gone: np.ndarray | None = None) -> Course:
    """A course that ends with the car's nodes at these places in its own frame, driven back, turned and lifted a little."""
    turn = geom.quat_to_mat(geom.rotvec_to_quat([0.0, 0.05, 0.02]))
    ends = geom.transform(crash.impact.T_world_car, own @ turn.T + [-0.3, 0.02, 0.1])
    first = crash.course.x0
    move = np.stack([np.zeros_like(first, np.int16), Course.way(ends, first)])
    none = np.full(len(crash.car.shells), np.inf, np.float32)
    return replace(crash.course, t=np.array([-0.02, 0.3]), move=move, gone=none if gone is None else gone)


def crushed(crash, by) -> np.ndarray:
    """The nodes with everything ahead of x = -1.1 m pressed back, at the front by `by(y)` m."""
    x = crash.car.nodes.astype(float)
    front = x[:, 0] > -1.1
    x[front, 0] -= by(x[front, 1]) * (x[front, 0] + 1.1) / 1.1
    return x


def test_the_tape_finds_the_crush_at_every_place(crash) -> None:
    wide = lambda y: 0.40 + 0.10 * np.cos(np.pi * y / 1.6)
    its = after.compare(crash.car, standing(crash, crushed(crash, wide)), RULES)
    inside = [n for n, y in enumerate(RULES.six_y_m, 1) if abs(y) < 0.7]  # the small car has no left side
    for n in inside:
        assert its[f"c{n}_mm"] == pytest.approx(wide(RULES.six_y_m[n - 1]) * 1e3, abs=6), n
    assert its["most_mm"] == pytest.approx(500, abs=3) and its["most_off_mm"] == pytest.approx(46, abs=3)


def test_what_has_torn_off_is_not_measured(crash) -> None:
    own = crushed(crash, lambda y: 0.3 + 0 * y)
    cover = crash.car.rows("bumperplastic")
    own[crash.car.nodes_of(cover), 0] = 0.4  # the cover flew ahead
    gone = np.where(np.isin(crash.car.shell_part, cover), 0.05, np.inf).astype(np.float32)
    assert after.compare(crash.car, standing(crash, own), RULES)["most_mm"] < 0
    its = after.compare(crash.car, standing(crash, own, gone), RULES)
    assert its["most_mm"] == pytest.approx(300, abs=3)  # to the bonnet behind it
    assert its["c1_mm"] is None and its["six_rms_mm"] is None  # there nothing is left of the small car


def balance(crash, **energies: float) -> dict[str, float | None]:
    """Energies as shares of the kinetic one at the start, growing evenly; what they take is missing from the kinetic one."""
    t = np.linspace(0, 0.3, 301)
    rows = lambda x: np.stack([t, 1e5 * x]).astype(np.float32)
    signals = {name: x for name, x in crash.course.signals.items() if not name.startswith("energy:")}
    signals |= {f"energy:{name}": rows(share * t / 0.3) for name, share in energies.items() if name != "kinetic"}
    signals["energy:kinetic"] = rows(1 - energies.get("kinetic", 0.0) * t / 0.3)
    signals["added_mass"] = np.stack([t, 0.004 * t / 0.3]).astype(np.float32)
    course = replace(crash.course, signals=signals)
    return run.compare(crash.car, course, lab.computed(course, crash.car, crash.impact, RULES))


def test_energy_from_nowhere_is_seen_and_work_from_outside_is_not_blamed(crash) -> None:
    whole = {"kinetic": 0.9, "internal": 0.80, "contact": 0.08, "hourglass": 0.02}
    assert balance(crash, **whole)["energy_off_share"] < 1e-6
    assert balance(crash, **(whole | {"contact": 0.15}))["energy_off_share"] == pytest.approx(0.07, abs=1e-4)
    assert balance(crash, **(whole | {"internal": 0.83, "external": 0.03}))["energy_off_share"] < 1e-6
    booked = balance(
        crash, **(whole | {"contact": 0.15})
    )  # work that was booked and never done: the car itself has lost no more
    assert booked["made_share"] < 1e-6 and balance(crash, **(whole | {"internal": 1.0}))["made_share"] > 0.1
    its = balance(crash, **whole)
    assert (its["hourglass_share"], its["contact_share"], its["added_mass_share"]) == pytest.approx((0.02, 0.08, 0.004))


def test_a_run_that_does_not_say_where_its_energy_went_has_no_balance(crash) -> None:
    assert balance(crash, kinetic=0.9, internal=0.9)["energy_off_share"] is None


def test_a_wall_that_takes_more_than_the_car_loses_is_seen(crash) -> None:
    """The made-up wall pushes as hard as the made-up car of 1253 kg is slowed down. An engine that books a push that never acts says more."""
    made = lambda its: run.compare(crash.car, its, lab.computed(its, crash.car, crash.impact, RULES))[
        "impulse_off_share"
    ]
    force = crash.course.signals["wall_force_x"]
    seat = crash.course.signals["accel:left_rear_seat:x"]
    kg = float(-np.trapezoid(force[1], force[0]) / np.trapezoid(seat[1], seat[0]))
    right = replace(crash.course, settings={"mass_kg": kg})
    double = right.signals | {"wall_force_x": force * np.array([[1.0], [1.3]], np.float32)}
    assert made(right) < 0.02 and made(replace(right, signals=double)) == pytest.approx(0.3, abs=0.03)
    assert made(crash.course) is None  # nobody says what the car weighs


def test_a_sensor_that_was_sampled_too_thinly_gives_itself_away(crash) -> None:
    """Until the wall lets go the made-up car moves as its sensors say; twice the acceleration does not."""
    early = replace(
        crash.course, t=crash.course.t[crash.course.t <= 0.08], move=crash.course.move[crash.course.t <= 0.08]
    )
    signals = {name: x * [[1], [2]] if name.startswith("accel:") else x for name, x in early.signals.items()}
    right, wrong = (
        run.compare(crash.car, its, lab.computed(its, crash.car, crash.impact, RULES))
        for its in (early, replace(early, signals=signals))
    )
    assert right["sensor_off_mm"] < 25 and wrong["sensor_off_mm"] > 200


def test_a_brake_goes_as_the_part_that_carries_it(crash, monkeypatch: pytest.MonkeyPatch) -> None:
    """Here the side panel stands in for it: until the wall lets go it goes as the sensors below the rear seat do."""
    monkeypatch.setattr(lab, "BRAKES", {"left_caliper": "sidepanelR", "right_caliper": "nothing of that name"})
    its = lab.computed(crash.course, crash.car, crash.impact, RULES)
    early = (its.t > 0.005) & (its.t < 0.07)
    apart = its.speed["left_caliper"][early] - its.speed["left_rear_seat"][early]
    assert np.abs(apart).max() < 0.7 and "right_caliper" not in its.speed
