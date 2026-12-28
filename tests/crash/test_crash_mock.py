"""`crash.mock`: made up, but what comes out has to hang together."""

from dataclasses import replace

import crash_toys
import numpy as np
import pytest

from real2sim.contract import Course, Impact, Load, Obstacle, Quantity, Structure, call
from real2sim.crash.mock import Crash
from real2sim.crash.modules import mock


@pytest.fixture(scope="module")
def car() -> Structure:
    return crash_toys.car()


def told(speed: float = 15.65, y: float = 0.0, width: float = 4.0, **change: object) -> Impact:
    at, face = np.eye(4), np.eye(4)
    at[:3, 3], face[:3, 3] = [1.6, 6.2, 0], [1.6, 6.2 + y, 0]
    wall = Obstacle("wall", face.tolist(), [0.5, width, 2.0], 0.6)
    impact = Impact(
        Quantity(speed, "m/s", 0.05, 0, 40, "measured", "a test"), at, wall, [Load("dummy", 80.0, [-2, 0, 0.5])], 0.2
    )
    return replace(impact, **change)


@pytest.fixture(scope="module")
def made(car: Structure, tmp_path_factory: pytest.TempPathFactory) -> Course:
    folder = tmp_path_factory.mktemp("mock")
    car.save(folder / "structure"), told().save(folder / "impact")
    job = call(mock, {name: folder / name for name in ("structure", "impact")}, folder / "out", {"begin_s": -0.02})
    assert "no result" in job.notes["terms"] and job.notes["crush_m"] == pytest.approx(0.526, abs=1e-3)
    return Course.load(folder / "out" / "course")


def part(car: Structure, name: str) -> np.ndarray:
    return car.nodes_of(car.rows(name))


def test_a_row_for_every_picture_from_before_the_touch_on(made: Course, car: Structure) -> None:
    assert made.made_up
    assert (len(made.t), made.t[0], made.t[20], made.t[-1]) == (221, -0.02, 0.0, 0.2)
    np.testing.assert_allclose(made.nodes(0.0), car.nodes + [1.6, 6.2, 0], atol=1e-4)
    np.testing.assert_allclose(made.nodes(-0.02)[-1], [1.6 - 2 - 0.02 * 15.65, 6.2, 0.4], atol=1e-4)


def test_the_front_folds_and_the_cabin_keeps_its_shape(made: Course, car: Structure) -> None:
    x = made.nodes(0.08)
    assert x[:, 0].max() < 1.6 + 1e-3, "nothing goes through the wall"
    rail, side = x[part(car, "railinner")], x[part(car, "sidepanel")]
    assert np.ptp(rail[:, 0]) < 0.6 and np.ptp(rail[:, 1]) > 0.03  # it was 1 m long and flat
    engine = x[part(car, "enginetransmission")]
    np.testing.assert_allclose(np.ptp(engine[:, 1]), 0.8, atol=1e-3)
    behind = car.nodes[part(car, "sidepanel"), 0] < -1.5
    apart = np.linalg.norm(side[behind][0] - side[behind][-1])
    first = car.nodes[part(car, "sidepanel")][behind]
    assert apart == pytest.approx(np.linalg.norm(first[0] - first[-1]), abs=2e-3)
    assert x[part(car, "hood"), 2].max() > 1.1


def test_the_tail_lifts_and_comes_down_and_the_car_goes_back(made: Course, car: Structure) -> None:
    tail = np.argmin(car.nodes[:, 0])
    way = made.nodes(np.array([0.0, 0.125, 0.2]), rows=np.array([tail]))[:, 0]
    assert way[1, 2] - way[0, 2] > 0.1 > way[2, 2] - way[0, 2] + 0.03
    speed = np.diff(made.nodes(np.array([0.1, 0.11]), rows=np.array([len(car.nodes) - 1]))[:, 0, 0])[0] / 0.01
    assert -3.0 < speed < -1.5


def test_strain_stays_where_it_folded_and_a_lamp_breaks(made: Course, car: Structure) -> None:
    grown = made.strain.astype(int)
    assert (np.diff(grown, axis=0) >= 0).all() and grown[0].max() == 0 and 100 < grown[-1].max() < 255
    rail, lamp = (car.shell_part == car.rows(name)[0] for name in ("railinner", "headlightl"))
    assert made.strained(0.2)[rail].max() > 0.3 and np.isfinite(made.gone[lamp]).any()
    assert not np.isfinite(made.gone[rail]).any()


def test_its_signals_belong_to_its_motion(made: Course) -> None:
    t, force = made.signals["wall_force_x"]
    kg = 7 * 10.0 + 80
    assert np.trapezoid(force, t) == pytest.approx(kg * (15.65 + 2.5), rel=0.03)  # the change of its momentum
    energy = made.signals["energy:kinetic"][1] + made.signals["energy:internal"][1]
    np.testing.assert_allclose(energy, kg * 15.65**2 / 2, rtol=1e-5)
    assert made.signals["accel:cg:x"][1].min() < -300


def test_a_wall_on_one_side_presses_that_side_and_turns_the_car(car: Structure) -> None:
    left = Crash(car, told(y=1.0, width=2.0)).nodes(0.08) - Crash(car, told(y=1.0, width=2.0)).nodes(0.0)
    hood = part(car, "hood")
    front = hood[car.nodes[hood, 0] > -0.05]
    y = car.nodes[front, 1]
    assert left[front][y > 0.4, 0].max() < 0.1 and left[front][y < -0.4, 0].min() > 0.4
    assert left[np.argmin(car.nodes[:, 0]), 1] < -0.02, "its tail goes to the other side"


def test_no_wheel_of_a_carried_car_turns(car: Structure) -> None:
    tyre, shapes = part(car, "tirerearleft"), []
    for comes in ("carried", "rolling"):
        x = Crash(car, told(comes=comes)).nodes(0.03)[tyre]
        shapes.append(np.abs((x - x.mean(0)) - (car.nodes[tyre] - car.nodes[tyre].mean(0))).max())
    assert shapes[0] < 0.02 and shapes[1] > 0.2  # 0.02: the tail lifts and the car leans


def test_a_stronger_front_gives_way_less(car: Structure) -> None:
    weak, strong = (Crash(car, told(change={"yield:front rails": f})) for f in (1.0, 1.5))
    assert strong.crush(1.0) < 0.9 * weak.crush(1.0) and strong.pulse < weak.pulse
