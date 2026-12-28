"""The module in its image, on a square tube that folds in front of a heavy block: the force has a formula from outside of any engine, and what
moves has to keep its energy and its momentum. The limits were written before the engine had computed the tube once."""

import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from courant_toys import MASS, SHEET, STRENGTH, WIDTH, tube

from real2sim.car.modules import read
from real2sim.contract import Archive, Course, Impact, Job, Obstacle, Quantity, Structure, call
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


def told(inputs: dict[str, Path], folder: Path, **change: float) -> dict[str, Path]:
    """The same with an experiment."""
    impact = replace(Impact.load(inputs["impact"]), change={name.replace("_", ":"): x for name, x in change.items()})
    impact.save(folder / "impact")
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


def test_the_wall_takes_up_what_the_car_loses(whole):
    t, push = Course.load(whole.outputs["course"]).signals["wall_force_x"]
    until = t <= END - 5e-4  # when both have the mean speed of the last millisecond
    lost = 0.0
    for part in Structure.load(whole.inputs["structure"]).parts:
        lost += part.mass_kg * (SPEED - (way(whole, END, part.name) - way(whole, END - 1e-3, part.name)) / 1e-3)
    np.testing.assert_allclose(np.trapezoid(push[until], t[until]), lost, rtol=0.02)


def test_with_less_strength_it_folds_that_much_easier(whole, inputs, tmp_path):
    softer = call(run, told(inputs, tmp_path, yield_steel=0.8), tmp_path, RANKS)
    np.testing.assert_allclose(force(softer) / force(whole), 0.8, atol=0.05)


def test_a_run_that_is_stopped_goes_on_as_if_nothing_had_been(whole, inputs, tmp_path):
    first = call(run, inputs, tmp_path / "first", RANKS | {"hours": 0.002})
    assert not first.notes["finished"] and 0 < first.notes["reached_s"] < END - 1e-3, first.notes
    second = call(run, inputs | {"state": first.outputs["state"]}, tmp_path / "second", RANKS)
    course, all_at_once = (Course.load(job.outputs["course"]) for job in (second, whole))
    np.testing.assert_allclose(course.t, all_at_once.t, atol=2e-6)
    np.testing.assert_allclose(way(second, END), way(whole, END), rtol=0.01)
    np.testing.assert_allclose(force(second), force(whole), rtol=0.03)
    assert len(second.notes["spent"]) == 2 and " and " in course.origin
