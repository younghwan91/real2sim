"""Air on a grid against what paper says."""

import numpy as np
import pytest

from real2sim.debris.air import AIR, STEP, Air, Blow, Grid
from real2sim.debris.smoke import SHAKES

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
    """On its axis it has 7 times the root of its push over the density of air, divided by the way: on average, because it sways. It leaves its hole as
    turbulent as jets do; smooth it would run on like honey, because this grid swallows next to nothing."""
    cells, chance = (44, 24, 24), np.random.default_rng(1)
    air = Air(_box(cells), np.zeros((3, *cells), np.float32), np.zeros(cells, bool))
    start, mean = np.array([air.grid.low[0] + 0.24, 0, 0]), 0
    for k in range(400):
        way = np.array([1.0, 0, 0]) + chance.normal(0, SHAKES, 3)
        air.step(STEP, np.zeros(3), [Blow(start, way / np.linalg.norm(way), 0.02, 50.0, 293.0, 0.029, 1.0)])
        mean = mean + (k >= 200) * air.speed[0] / 200
    for far in (0.5, 0.7, 0.9):  # it gets no farther in 0.2 s
        there = mean[int((0.24 + far) / 0.04), 11:13, 11:13].mean()
        assert there == pytest.approx(7.0 * np.sqrt(0.02 * 50.0 / AIR) / far, rel=0.35), far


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


def test_an_eddy_alone_neither_grows_nor_dies():
    """30 cm wide, for 10 ms, away from the rim, where the air calms down."""
    cells = (28, 28, 28)
    grid = _box(cells)
    x = grid.middles()
    round_ = 60 * np.exp(-(x[0] ** 2 + x[1] ** 2) / (2 * 0.15**2))
    air = Air(grid, np.stack([-round_ * x[1], round_ * x[0], 0 * x[0]]), np.zeros(cells, bool))
    inside = lambda: float((air.speed[:, 6:-6, 6:-6, 6:-6] ** 2).sum())
    begins = inside()
    for _ in range(20):
        air.step(STEP, np.zeros(3), [])
    assert inside() == pytest.approx(begins, rel=0.02)


def test_gas_that_has_no_way_out_is_not_let_in():
    """A hole that points into a closed box blows beside it instead."""
    air = _closed((24, 22, 20), 0.0)
    for _ in range(4):
        air.step(STEP, np.zeros(3), [Blow(np.zeros(3), np.array([1.0, 0, 0]), 0.02, 100.0, 700.0, **HOLE)])
    assert air.smoke[4:-4, 4:-4, 4:-4].max() == 0 and air.smoke.sum() > 0


def test_a_jet_into_a_narrow_gap_makes_no_air_faster_than_itself():
    """One free cell before the hole gets all of its push, and 380 m/s from the volume of the gas alone, which has no other way out."""
    cells = (20, 20, 20)
    solid = np.zeros(cells, bool)
    solid[8:13, 8:13, 8:13] = True
    solid[10, 10, 9:14] = False  # a pipe of one cell
    air = Air(_box(cells), np.zeros((3, *cells), np.float32), solid)
    blow = Blow(np.array([0.02, 0.02, -0.06]), np.array([0, 0, 1.0]), 0.25, 370.0, 740.0, **HOLE)
    for _ in range(30):
        air.step(STEP, np.zeros(3), [blow])
        assert np.abs(air.speed).max() < 1000


def test_a_narrow_gap_chokes_at_the_speed_of_sound():
    """A box with a hole of 16 cm2, into which gas comes so fast that it would have to leave at 2900 m/s."""
    air = _closed((24, 22, 20), 0.0)
    solid = air.solid.copy()
    solid[11, 10, 15] = False
    air.shut(solid)
    blow = Blow(np.zeros(3), np.array([1.0, 0, 0]), 2.0, 500.0, 700.0, **HOLE)
    for _ in range(10):
        air.step(STEP, np.zeros(3), [blow])
    assert 340 < np.abs(air.faces[2][11, 10, 15:17]).max() < 690
    assert 0.9 < air.smoke.sum() * 0.04**3 / (10 * STEP * 2.0 * 5.0) < 1.001  # some has left the grid
