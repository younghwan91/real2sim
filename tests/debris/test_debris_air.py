"""Air on a grid against what paper says."""

import numpy as np
import pytest

from real2sim.debris.air import AIR, STEP, Air, Blow, Grid

HOLE = {"kg_mol": 0.0247, "smoke": 5.0}


def _box(cells: tuple[int, int, int], cell: float = 0.04) -> Grid:
    return Grid(-np.array(cells) * cell / 2, cells, cell)


def test_smoke_is_neither_made_nor_lost():
    air = Air(_box((30, 30, 30)), np.zeros((3, 30, 30, 30), np.float32), np.zeros((30, 30, 30), bool))
    blow = Blow(np.zeros(3), np.array([0.6, 0, 0.8]), 0.05, 200.0, 700.0, **HOLE)
    for _ in range(20):
        air.step(STEP, np.zeros(3), [blow])
    assert air.smoke.sum() * 0.04**3 == pytest.approx(20 * STEP * 0.05 * 5.0, rel=1e-3)
    assert air.smoke.min() >= 0 and 0 < air.thin.max() < 0.8


def test_a_free_jet_slows_down_as_jets_do():
    """On its axis it has 7 times the root of its push over the density of air, divided by the way."""
    cells = (50, 24, 24)
    air = Air(_box(cells), np.zeros((3, *cells), np.float32), np.zeros(cells, bool))
    cold = Blow(np.array([-0.96, 0, 0]), np.array([1.0, 0, 0]), 0.02, 50.0, 293.0, 0.029, 1.0)
    for _ in range(400):
        air.step(STEP, np.zeros(3), [cold])
    for way in (0.4, 0.6, 0.9):  # it gets no farther in 0.2 s
        there = air.speed[0, int((way - 0.92 + 1.0) / 0.04), 11:13, 11:13].mean()
        assert there == pytest.approx(7.0 * np.sqrt(0.02 * 50.0 / AIR) / way, rel=0.35), way


def _closed(cells: tuple[int, int, int], speed: float) -> Air:
    solid = np.zeros(cells, bool)
    solid[4:-4, 4:-4, 4:-4] = True
    solid[5:-5, 5:-5, 5:-5] = False
    moves = np.zeros((3, *cells), np.float32)
    moves[0, 4:-4, 4:-4, 4:-4] = speed
    return Air(_box(cells), moves, solid)


def test_the_air_in_a_closed_box_goes_with_it():
    """The box is braked by 300 m/s2, 0.15 m/s in each step. Outside the air parts before it; inside nothing is felt."""
    air, speed = _closed((24, 22, 20), 15.0), 15.0
    air.smoke[11:13, 10:12, 9:11] = 1.0
    for _ in range(40):
        speed -= 300 * STEP
        air.step(STEP, np.array([speed, 0, 0]), [])
    inside = air.speed[:, 5:-5, 5:-5, 5:-5]
    assert np.abs(inside[0] - speed).max() < 0.3 and np.abs(inside[1:]).max() < 0.3
    assert air.smoke[11:13, 10:12, 9:11].min() > 0.9 and air.smoke.sum() == pytest.approx(8, rel=1e-3)
    assert np.abs(air.speed[1:]).max() > 1.0


def test_hot_gas_in_a_braked_car_goes_back():
    """A ball half as heavy as the air around it, which it has to push aside: half of what brakes the car, 3 cm in 20 ms. On the grid it also melts."""
    air, speed = _closed((30, 22, 20), 15.0), 15.0
    air.thin[14:17, 9:13, 8:12] = 0.5
    air.smoke[14:17, 9:13, 8:12] = 1.0
    where = lambda: float((air.smoke.sum((1, 2)) @ np.arange(30)) / air.smoke.sum() * 0.04)
    begins = where()
    for _ in range(40):
        speed -= 300 * STEP
        air.step(STEP, np.array([speed, 0, 0]), [])
    assert begins - where() == pytest.approx(0.5 * 150 * 0.020**2, rel=0.5)


def test_gas_that_has_no_way_out_is_not_let_in():
    """A hole that points into a closed box blows beside it instead."""
    air = _closed((24, 22, 20), 0.0)
    for _ in range(4):
        air.step(STEP, np.zeros(3), [Blow(np.zeros(3), np.array([1.0, 0, 0]), 0.02, 100.0, 700.0, **HOLE)])
    assert air.smoke[4:-4, 4:-4, 4:-4].max() == 0 and air.smoke.sum() > 0


def test_a_jet_into_a_narrow_gap_makes_no_air_faster_than_itself():
    """One free cell before the hole gets all of its push."""
    cells = (20, 20, 20)
    solid = np.zeros(cells, bool)
    solid[8:13, 8:13, 8:13] = True
    solid[10, 10, 9:14] = False  # a pipe of one cell
    air = Air(_box(cells), np.zeros((3, *cells), np.float32), solid)
    blow = Blow(np.array([0.02, 0.02, -0.06]), np.array([0, 0, 1.0]), 0.25, 370.0, 740.0, **HOLE)
    for _ in range(30):
        air.step(STEP, np.zeros(3), [blow])
        assert np.abs(air.speed).max() < 700
