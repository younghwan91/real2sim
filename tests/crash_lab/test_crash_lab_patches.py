"""A mesh that deforms, as patches with a few knots."""

import numpy as np
import pytest

from real2sim.crash.lab import patches
from real2sim.crash.lab.drawn import CORE, OUTSIDE, depths, drawn
from real2sim.crash.lab.light import openness


@pytest.fixture(scope="module")
def sheet():
    """Two square metres: one half goes and turns, the other folds in waves."""
    x, y = np.meshgrid(np.linspace(0, 2, 60), np.linspace(0, 1, 30), indexing="ij")
    rest = np.stack([x, y, 0 * x], -1).reshape(-1, 3).astype(np.float32)
    ways = []
    for t in np.linspace(0, 1, 14):
        turn = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        stiff = (rest - [0.5, 0.5, 0]) @ turn.T + [0.5 + t, 0.5, 0] - rest
        folds = np.stack(
            [-0.4 * t * (rest[:, 0] - 1) ** 2, 0 * rest[:, 0], 0.1 * t * np.sin(9 * rest[:, 0] + 4 * t)], 1
        )
        way = np.where(rest[:, :1] <= 1, stiff, folds)
        ways.append(np.c_[way, 0.03 * t * (rest[:, 0] > 1)])
    return rest, np.stack(ways, 1).astype(np.float32)


@pytest.fixture(scope="module")
def made(sheet):
    rest, ways = sheet
    return patches.build(rest, lambda rows: ways[rows], np.full(len(rest), 1e-3), (rest[:, 0] > 1).astype(int))


def test_every_vertex_belongs_to_one_patch(sheet, made):
    assert np.array_equal(np.sort(made.rows), np.arange(len(sheet[0])))
    assert made.count.sum() == len(sheet[0]) and np.array_equal(made.rest, sheet[0][made.rows])


def test_what_only_moves_and_turns_needs_four_knots(sheet, made):
    stiff = sheet[0][made.rows[made.first[:-1]], 0] <= 1
    assert (made.knots[stiff] == patches.RIGID).all() and (made.knots[~stiff] > patches.RIGID).any()


def test_the_knots_bring_the_vertices_where_they_were(sheet, made):
    ways = sheet[1][made.rows].transpose(1, 0, 2)
    back = made.ways(made.solve(lambda rows: sheet[1][rows]))
    assert np.sqrt(((back[..., :3] - ways[..., :3]) ** 2).sum(-1).mean()) < 1.2e-3
    assert np.abs(back[..., 3] * patches.VALUE_M - ways[..., 3]).max() < 3e-3


def test_mixed_knots_are_mixed_places(sheet, made):
    knots = made.solve(lambda rows: sheet[1][rows]).astype(np.float32)
    mixed = made.ways(0.3 * knots[4] + 0.7 * knots[9])
    assert np.allclose(mixed, 0.3 * made.ways(knots[4]) + 0.7 * made.ways(knots[9]), atol=1e-5)


def test_neighbours_run_through_their_edge_once_each_way(car):
    turned = car.shells.copy()
    turned[::3] = turned[::3, ::-1]
    before = car.shells
    try:
        car.shells = turned
        its = drawn(car)
    finally:
        car.shells = before
    begin, end = its.faces.ravel(), np.roll(its.faces, -1, 1).ravel()
    edges = begin.astype(np.int64) * len(its.node) + end
    assert len(np.unique(edges)) == len(edges)
    assert np.array_equal(np.sort(its.node[its.faces], 1), np.sort(car.shells[its.shell], 1))


def test_what_drives_the_car_is_taken_away_last(car):
    deep = depths(car)
    assert deep[0] == OUTSIDE and deep[2] == CORE and deep[8] == CORE


def test_light_comes_to_the_outside_and_not_between_two_plates():
    x, y = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, 21), indexing="ij")
    k = np.arange(441).reshape(21, 21)
    quads = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
    places = np.concatenate([np.stack([x, y, 0 * x + z], -1).reshape(-1, 3) for z in (0, 0.05)]).astype(np.float32)
    light = openness(places, np.concatenate([quads, quads + 441]), np.zeros(882, int)) / 255
    middle = 441 + 220
    assert light[0, middle] > 0.9 and light[1, middle] < 0.35
