"""The neural rival: what it learns from and how its answers are read. The training itself only where PhysicsNeMo is installed."""

import numpy as np
import pytest

from real2sim.contract import Refused
from real2sim.crash.lab.library import again, build
from real2sim.crash.lab.rival import Task, compare, table
from real2sim.crash.lab.score import TIMES, Way, asked_for


@pytest.fixture(scope="module")
def library(car, digested):
    runs = {f"{speed}-{overlap}": digested(speed, overlap) for speed in (9.0, 15.0, 22.0) for overlap in (0.4, 1.0)}
    return build(car, runs | {"check": digested(17.0, 0.7)})


def test_a_library_gives_its_runs_back(car, library, digested):
    truth = digested(15.0, 0.4)
    its = again(car, library, truth.rows[::7])["15.0-0.4"]
    assert its.setting == truth.setting and its.stop == truth.stop
    off = np.linalg.norm((its.move - truth.move[:, ::7]) * 1e-4, axis=-1)
    assert np.sqrt((off**2).mean()) < 0.002
    np.testing.assert_allclose(its.cabin, truth.cabin, atol=1e-6)


@pytest.mark.parametrize(("at", "which"), [("times", 0), ("times", 2), ("ways", 2)])
def test_whoever_knows_a_run_by_heart_is_right_about_it(car, digested, at, which):
    runs = [digested(speed) for speed in (9.0, 15.0, 22.0)]
    task, run = Task(car, runs, at), runs[which]
    nodes = task.nodes(run.setting, lambda *_: task.said[which])
    truth = Way(car, [run], asked_for(car, run.rows))
    off = [np.linalg.norm(nodes(t) - truth.of_run(0, t), axis=1).max() for t in TIMES if t < run.t[-1]]
    assert max(off) < 0.002, off


def test_it_is_told_where_the_edge_of_the_obstacle_is(car, digested):
    task = Task(car, [digested(9.0), digested(15.0)], "times")
    y = car.nodes[task.row, 1]
    inside = task.told(digested(15.0, 0.4).setting)[0][:, -1]
    assert (inside[y > 0.2] > 0).all() and (inside[y < 0.1] < 0).all()
    assert task.told(digested(15.0).setting)[0][:, -1].min() == pytest.approx(0.5)


def test_nobody_is_asked_what_no_run_tells(car, library):
    how = {"solvers": ["GeoFLARE"], "at": ["times"], "steps": 1, "tokens": 64, "seed": 0}
    with pytest.raises(Refused, match="too_few_runs"):
        compare(car, library, [], **how)
    with pytest.raises(Refused, match="beyond_the_runs"):
        compare(car, library, ["22.0-1.0"], **how)


def test_the_networks_learn(car, library):
    pytest.importorskip("physicsnemo")
    how = {"at": ["times", "ways"], "steps": 60, "tokens": 512, "seed": 0}
    off = table(compare(car, library, ["check"], ["GeoFLARE", "GeoTransolver", "Transolver"], **how))
    for solver in ("GeoFLARE", "GeoTransolver", "Transolver"):
        for at in ("times", "ways"):
            assert off[f"{solver} at fixed {at}"] < 400
    assert off["mixed at equal ways"] < 20
