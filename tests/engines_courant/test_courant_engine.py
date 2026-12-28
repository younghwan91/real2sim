"""The module in its image, on a square tube that folds in front of a heavy block: the force has a formula from outside of any engine, and what
moves has to keep its energy and its momentum. The limits were written before the engine had computed the tube once."""

import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from courant_toys import MASS, SHEET, STRENGTH, WIDTH, rim, tube

from real2sim.car.modules import read
from real2sim.contract import Archive, Course, Impact, Job, Obstacle, Quantity, Structure, call, geom
from real2sim.engines.courant import cards, deck, native, sheets, solve
from real2sim.engines.courant.files import read_histories
from real2sim.engines.courant.modules import run

pytestmark = pytest.mark.skipif(
    not shutil.which("starter_sp"), reason="runs in the image engines.courant, see .github/workflows/courant.yml"
)
SPEED, END = 10.0, 0.012  # m/s, s: a tenth of a metre
MEAN = (
    13.06 * STRENGTH * SHEET ** (5 / 3) * WIDTH ** (1 / 3)
)  # N, Abramowicz and Wierzbicki 1989, folds that do not stretch
RANKS = {"ranks": 4}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> dict[str, Path]:
    folder, here = tmp_path_factory.mktemp("tube"), np.eye(4)
    here[0, 3] = 0.5
    Archive(file=tube(folder)).save(folder / "deck")
    call(read, {"deck": folder / "deck"}, folder / "car")
    speed = Quantity(SPEED, "m/s", 0.0, 0.0, 40.0, "truth", "made up")
    wall = Obstacle("wall", here.tolist(), [0.5, 2.0, 1.0], 0.2)
    Impact(speed=speed, T_world_car=here, obstacle=wall, end_s=END).save(folder / "impact")
    return {"deck": folder / "deck", "structure": folder / "car" / "structure", "impact": folder / "impact"}


def told(inputs: dict[str, Path], folder: Path, **other) -> dict[str, Path]:
    """The same with another impact."""
    replace(Impact.load(inputs["impact"]), **other).save(folder / "impact")
    return inputs | {"impact": folder / "impact"}


@pytest.fixture(scope="module")
def whole(inputs, tmp_path_factory) -> Job:
    return call(run, inputs, tmp_path_factory.mktemp("whole"), RANKS)


def way(job: Job, t: float, part: str = "mass") -> float:
    """m that a part, the block or the tube, has gone since the touch."""
    course, car = Course.load(job.outputs["course"]), Structure.load(job.inputs["structure"])
    its = car.nodes_of(car.rows(part))
    return float((course.nodes(t, its) - course.nodes(0.0, its))[:, 0].mean())


def force(job: Job) -> float:
    """N, the mean over the way: what the block has lost of its energy."""
    speed = (way(job, END) - way(job, END - 1e-3)) / 1e-3
    return 1e3 * MASS / 2 * (SPEED**2 - speed**2) / way(job, END - 5e-4)


def test_it_ends_where_it_should_and_keeps_its_energy(whole):
    assert whole.notes["finished"] and abs(whole.notes["reached_s"] - END) < 1e-4
    assert whole.notes["energy_off"] < 0.02, whole.notes


def test_the_tube_folds_as_hard_as_the_formula_says(whole):
    print(f"mean force {force(whole) / 1e3:.1f} kN, by the formula {MEAN / 1e3:.1f}")
    np.testing.assert_allclose(force(whole), MEAN, rtol=0.2)


def taken_up_and_lost(job: Job) -> tuple[float, float]:
    """N s along the way: by the obstacle, and by all that moves, until both have the mean speed of the last millisecond."""
    signals, its = Course.load(job.outputs["course"]).signals, Impact.load(job.inputs["impact"]).obstacle
    t = signals["wall_force_x"][0]
    push = np.asarray(its.T_world)[0, :3] @ np.stack([signals[f"wall_force_{axis}"][1] for axis in "xyz"])
    until, lost = t <= END - 5e-4, 0.0
    for part in Structure.load(job.inputs["structure"]).parts:
        lost += part.mass_kg * (SPEED - (way(job, END, part.name) - way(job, END - 1e-3, part.name)) / 1e-3)
    return float(np.trapezoid(push[until], t[until])), lost


def test_the_wall_takes_up_what_the_car_loses(whole):
    np.testing.assert_allclose(*taken_up_and_lost(whole), rtol=0.02)


def depth(its: Obstacle, x: np.ndarray) -> np.ndarray:
    """m that places are inside of a pole or a block, below 0 outside."""
    x = geom.transform(geom.invert(np.array(its.T_world)), x)
    if its.kind == "pole":
        return its.size_m[0] / 2 - np.linalg.norm(x[:, :2] - [its.size_m[0] / 2, 0], axis=1)
    return np.minimum(np.minimum(x[:, 0], its.size_m[0] - x[:, 0]), its.size_m[1] / 2 - np.abs(x[:, 1]))


def askew(friction: float) -> Obstacle:
    """A wall across the way at an angle of 0.5."""
    turn = [[np.cos(0.5), -np.sin(0.5), 0, 0.5], [np.sin(0.5), np.cos(0.5), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    return Obstacle("wall", np.array(turn).tolist(), [0.4, 2.0, 1.0], friction)


def standing(kind: str, beside: float, size: list[float]) -> Obstacle:
    return Obstacle(kind, [[1.0, 0, 0, 0.5], [0, 1, 0, beside], [0, 0, 1, 0], [0, 0, 0, 1]], size, 0.2)


@pytest.mark.parametrize(
    "its",
    [standing("pole", 0.0, [0.1, 0.6]), standing("block", 0.1, [0.4, 0.2, 0.6]), askew(0.0)],
    ids=["a pole in the middle", "a block before one half", "a smooth wall at an angle"],
)
def test_nothing_gets_into_what_stands_in_the_way(inputs, tmp_path, its):
    job = call(run, told(inputs, tmp_path, obstacle=its), tmp_path, RANKS)
    course = Course.load(job.outputs["course"])
    deepest = max(depth(its, course.nodes(t)).max() for t in course.t)
    print(
        f"{its.kind}: at most {1e3 * deepest:.2f} mm deep, {1e3 * way(job, END):.0f} mm on, energy off by {job.notes['energy_off']}"
    )
    assert deepest < 1e-3 and job.notes["energy_off"] < 0.02
    np.testing.assert_allclose(*taken_up_and_lost(job), rtol=0.02)


def test_a_tube_that_comes_askew_is_where_it_was_said_to_be(inputs, tmp_path):
    plain = Impact.load(inputs["impact"])
    turn = [[np.cos(0.3), np.sin(0.3), 0, 0.45], [-np.sin(0.3), np.cos(0.3), 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    its = replace(plain, T_world_car=np.array(turn), askew=0.3, end_s=0.004)
    job = call(run, told(inputs, tmp_path, T_world_car=its.T_world_car, askew=0.3, end_s=0.004), tmp_path, RANKS)
    course, car = Course.load(job.outputs["course"]), Structure.load(inputs["structure"])
    t = course.t[course.t < 0][-1]
    beside = course.nodes(t) - its.before(car, t)
    np.testing.assert_allclose(beside - beside.mean(0), 0, atol=1e-4)
    np.testing.assert_allclose(beside.mean(0)[1:], 0, atol=1e-4)  # along its way it is put where it touches
    signals = course.signals
    clock = signals["wall_force_x"][0] <= 0.0035
    x = np.trapezoid(signals["wall_force_x"][1][clock], signals["wall_force_x"][0][clock])
    lost = sum(
        part.mass_kg * (SPEED - (way(job, 0.004, part.name) - way(job, 0.003, part.name)) / 1e-3) for part in car.parts
    )
    np.testing.assert_allclose(x, lost, rtol=0.03)


def test_what_slides_along_a_wall_rubs_as_much_as_it_was_told(inputs, tmp_path):
    job = call(run, told(inputs, tmp_path, obstacle=askew(0.2)), tmp_path, RANKS)
    signals = Course.load(job.outputs["course"]).signals
    push, rub = (np.trapezoid(signals[f"wall_force_{axis}"][1], signals["wall_force_x"][0]) for axis in "xy")
    print(f"rubs with {abs(rub / push):.3f} of what it pushes")
    np.testing.assert_allclose(abs(rub / push), 0.2, atol=0.02)
    np.testing.assert_allclose(*taken_up_and_lost(job), rtol=0.02)


@pytest.mark.parametrize(
    ("change", "harder", "within"), [({"yield:steel": 0.8}, 0.8, 0.05), ({"thickness:steel": 1.2}, 1.2 ** (5 / 3), 0.1)]
)
def test_an_experiment_folds_as_much_harder_as_the_formula_says(whole, inputs, tmp_path, change, harder, within):
    ratio = force(call(run, told(inputs, tmp_path, change=change), tmp_path, RANKS)) / force(whole)
    print(f"{change}: {ratio:.3f} times the force, by the formula {harder:.3f}")
    np.testing.assert_allclose(ratio, harder, atol=within)


def test_a_run_that_is_stopped_goes_on_as_if_nothing_had_been(whole, inputs, tmp_path):
    first = call(run, inputs, tmp_path / "first", RANKS | {"hours": 0.002})
    assert not first.notes["finished"] and 0 < first.notes["reached_s"] < END - 1e-3, first.notes
    second = call(run, inputs | {"state": first.outputs["state"]}, tmp_path / "second", RANKS)
    course, all_at_once = (Course.load(job.outputs["course"]) for job in (second, whole))
    np.testing.assert_allclose(course.t, all_at_once.t, atol=2e-6)
    np.testing.assert_allclose(way(second, END), way(whole, END), rtol=0.01)
    np.testing.assert_allclose(force(second), force(whole), rtol=0.03)
    assert len(second.notes["spent"]) == 2 and " and " in course.origin


def begin(folder: Path, *blocks: str) -> None:
    """The files of a deck in the engine's own cards alone, read by the starter."""
    (folder / f"{deck.RUN}_0000.rad").write_text(native.file(deck.RUN, deck.MAKERS, *blocks))
    (folder / deck.MAKERS).write_text(cards.write([cards.Card("*KEYWORD"), deck.UNITS, cards.Card("*END")]))
    solve.start(folder, 1)


def test_a_warped_rim_turns_without_a_brake(tmp_path):
    begin(tmp_path, rim(15_600.0, 0.3, sheets.BELYTSCHKO_TSAY, 0.04))
    solve.orders(tmp_path, 1, 0.02, 1.0, 1.0, 1e-4, 1e-9)
    solve.go(tmp_path, 1, 1, 60.0)
    energy = read_histories(tmp_path / "runT01").whole
    moving = energy["kinetic"] + energy["rotation"]
    print(f"{moving[0] / 1e3:.1f} J of motion, {(moving[0] - moving[-1]) / 1e3:.2f} J lost in 20 ms")
    assert abs(moving[-1] / moving[0] - 1) < 1e-3 and energy["hourglass"].max() < 1e-3 * moving[0]


def test_a_brake_is_read_as_one_up_and_down(tmp_path):
    """The reader says nothing when it leaves out the lines of the directions."""
    text = native.nodes([1, 2, 3, 4], [[0, 0, 0], [9, 0, 0], [9, 9, 0], [0, 9, 0]]) + native.part(1, "plate", 1, 1)
    text += native.sheet(1, "plate", 1.0, 0, 1, 0.0, 1.0) + native.elastic(1, "plate", 7.89e-9, 2.1e5, 0.3)
    text += native.shells(1, [[1, 1, 2, 3, 4]]) + native.node_group(1, "plate", [1, 2, 3, 4])
    begin(tmp_path, text, native.brake(1, "brake", 1, 200.0, 0.06))
    listing = (tmp_path / f"{deck.RUN}_0000.out").read_text("latin-1")
    found = dict(re.findall(r"ALPHA IN (\w+)-DIRECTION[ .]+([\d.]+)", listing))
    assert float(found["Z"]) == 200 and float(found["X"]) == float(found["RY"]) == 0
