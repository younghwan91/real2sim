"""`crash.mock`: made up, but what comes out has to hang together."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Axle, Course, Impact, Load, Obstacle, Part, Quantity, Structure, call
from real2sim.crash.mock import Crash
from real2sim.crash.modules import mock

PARTS = ("hood", "railinner", "sidepanel", "enginetransmission", "tirefrontleft", "tirerearleft", "windshield")
GROUPS = {"front rails": [1], "engine and gearbox": [3], "wheels": [4, 5]}


def plate(corner: list[float], along: list[float], up: list[float], n: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    u, v = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing="ij")
    nodes = np.array(corner) + u[..., None] * along + v[..., None] * up
    k = np.arange((n + 1) * (m + 1)).reshape(n + 1, m + 1)
    return nodes.reshape(-1, 3), np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)


@pytest.fixture(scope="module")
def car() -> Structure:
    """Plates in the places of the things, 4.2 m long, 1.6 m wide; a wheel is a square around its axle."""
    places = [
        ([0, -0.7, 0.9], [-1, 0, 0], [0, 1.4, 0], 40, 10), ([0, 0.4, 0.4], [-1, 0, 0], [0, 0, 0.1], 40, 2),
        ([0, 0.8, 0.3], [-4.2, 0, 0], [0, 0, 0.7], 100, 6), ([-0.4, -0.4, 0.3], [0, 0.8, 0], [0, 0, 0.4], 6, 4),
        ([-1.1, 0.75, 0], [0.6, 0, 0], [0, 0, 0.6], 4, 4), ([-3.6, 0.75, 0], [0.6, 0, 0], [0, 0, 0.6], 4, 4),
        ([-1, -0.7, 0.9], [-0.7, 0, 0.5], [0, 1.4, 0], 6, 8),
    ]  # fmt: skip
    made = [plate(*place) for place in places]
    starts = np.cumsum([0, *(len(nodes) for nodes, _ in made)])
    nodes = np.concatenate([*(nodes for nodes, _ in made), [[-2.0, 0.0, 0.4]]])
    looks = ("paint", "bare", "paint", "engine", "rubber", "rubber", "glass")
    return Structure(
        nodes=nodes.astype(np.float32),
        node_ids=np.arange(len(nodes)),
        shells=np.concatenate([shells + start for (_, shells), start in zip(made, starts)]).astype(np.int32),
        shell_part=np.repeat(np.arange(len(made)), [len(shells) for _, shells in made]).astype(np.int32),
        solids=np.empty((0, 8), np.int32),
        solid_part=np.empty(0, np.int32),
        parts=[Part(i + 1, n, look, True, 0.001, 7890.0, 2e8, 10.0) for i, (n, look) in enumerate(zip(PARTS, looks))],
        groups=GROUPS,
        axles=[Axle([4], [-0.8, 0.0, 0.3]), Axle([5], [-3.3, 0.0, 0.3])],
        sensors={"cg": len(nodes) - 1},
        source={},
    )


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
    job = call(mock, {name: folder / name for name in ("structure", "impact")}, folder / "out")
    assert job.notes["made_up"] and job.notes["crush_m"] == pytest.approx(0.526, abs=1e-3)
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


def test_strain_stays_where_it_folded_and_glass_loses_a_few_elements(made: Course, car: Structure) -> None:
    grown = made.strain.astype(int)
    assert (np.diff(grown, axis=0) >= 0).all() and grown[0].max() == 0 and 100 < grown[-1].max() < 255
    rail, glass = (car.shell_part == PARTS.index(name) for name in ("railinner", "windshield"))
    assert made.strained(0.2)[rail].max() > 0.3 and np.isfinite(made.gone[glass]).sum() == 8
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


def test_a_stronger_front_gives_way_less(car: Structure) -> None:
    weak, strong = (Crash(car, told(change={"yield:front rails": f})) for f in (1.0, 1.5))
    assert strong.crush(1.0) < 0.9 * weak.crush(1.0) and strong.pulse < weak.pulse
