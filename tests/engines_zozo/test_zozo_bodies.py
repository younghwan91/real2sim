"""The cloth, the filling and what stands beside them, before the solver sees them."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from real2sim.bench.soft.scene import tet_grid
from real2sim.contract import Assets, Refused, Rollout, Shape, geom, mesh
from real2sim.engines.zozo import Numbers, bodies, cover, filling, surface


def lump(n: int = 7, half: tuple[float, float, float] = (0.05, 0.04, 0.03)) -> tuple[np.ndarray, np.ndarray]:
    """An egg of cells: a grid pressed into an ellipsoid."""
    axis = np.linspace(-1, 1, n)
    x, cells = tet_grid(axis, axis, axis)
    far = np.linalg.norm(x, axis=1)
    x = x * (np.abs(x).max(1) / np.where(far == 0, 1, far))[:, None]
    return x * half, cells


def flat_cloth(n: int, edge: float) -> tuple[np.ndarray, np.ndarray]:
    line = np.arange(n) * edge
    flat = np.stack([a.ravel() for a in np.meshgrid(line, line, indexing="ij")], 1)
    first = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    lower, upper = np.stack([first, first + n, first + 1], 1), np.stack([first + 1, first + n, first + n + 1], 1)
    return flat, np.concatenate([lower, upper])


# --- surfaces ----------------------------------------------------------------------------------------


def test_crossings_are_found_and_neighbours_are_none() -> None:
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5], [1, 1, 0.1]], float
    )
    faces = np.array([[0, 1, 2], [3, 4, 5], [1, 6, 2]])
    assert surface.crossings(x, faces).tolist() == [[0, 1]]
    assert surface.crossings(x, faces[:1], x, faces[1:2]).tolist() == [[0, 0]]
    fold = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.1, 0.4], [0.5, 0.4, -0.4]], float)  # they share corner 0
    assert len(surface.crossings(fold, np.array([[0, 1, 2], [0, 3, 4]]))) == 1


def test_how_far_a_point_lies_from_a_surface() -> None:
    x, cells = lump(9, (0.1, 0.1, 0.1))
    ball = surface.Closed(x, mesh.surface(cells))
    way = np.random.default_rng(0).normal(size=(200, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    for far in (0.03, 0.08, 0.13):
        got, out = ball.beside(way * far)
        assert got == pytest.approx(np.full(200, far - 0.1), abs=0.004)  # the ball has flat faces
        assert ((out * way).sum(1) > 0.9)[far > 0.05 :].all()


# --- the cover ---------------------------------------------------------------------------------------


def test_a_cloth_is_taken_out_of_itself() -> None:
    flat, faces = flat_cloth(30, 0.01)
    x = np.column_stack([flat, np.zeros(len(flat))])
    x[[1, 30, 31], 2] = 0.01
    x[0] = 0.035, 0.035, -0.01  # the corner is folded over and pushed through the cloth
    assert len(surface.crossings(x, faces))
    free = cover.untangled(x, faces)
    assert not len(surface.crossings(free, faces))
    far = np.linalg.norm(flat, axis=1) > 0.2
    assert (free[far] == x[far]).all()


def test_a_cloth_is_laid_out_with_its_lengths() -> None:
    x, cells = lump(9)
    used, faces = np.unique(mesh.surface(cells), return_inverse=True)
    x, lines = x[used], surface.edges(faces.reshape(-1, 3))
    long = lambda x: np.linalg.norm(x[lines[:, 0]] - x[lines[:, 1]], axis=1)
    wanted = 1.05 * long(x)
    assert long(cover.laid_out(x, lines, wanted, 200)) / wanted == pytest.approx(np.ones(len(lines)), abs=0.002)


def test_what_is_crushed_gets_a_third_of_its_length_back_and_the_rest_keeps_its_own() -> None:
    flat, faces = flat_cloth(20, 0.01)
    x = np.column_stack([flat, np.zeros(len(flat))])
    assert cover.uncrushed(x, flat, faces, 0, 0.0) is x
    x[:, 0] = np.interp(x[:, 0], [0, 0.09, 0.1, 0.19], [0, 0.09, 0.091, 0.181])  # one row of a tenth of its width
    lines, y = surface.edges(faces), cover.uncrushed(x, flat, faces, 0, 0.0)
    before, after, cut = (np.linalg.norm(at[lines[:, 0]] - at[lines[:, 1]], axis=1) for at in (x, y, flat))
    crushed = before < cover.CRUSHED * cut
    assert crushed.any() and (after[crushed] / cut[crushed]).min() > 0.9 * cover.CRUSHED
    assert np.median(after[~crushed] / before[~crushed]) == pytest.approx(1, abs=1e-3)


def test_the_sheet_below_closes_the_one_above() -> None:
    line = np.linspace(-1, 1, 9)
    border = (
        [(a, -1) for a in line[:-1]]
        + [(1, a) for a in line[:-1]]
        + [(-a, 1) for a in line[:-1]]
        + [(-1, -a) for a in line[:-1]]
    )
    flat = np.concatenate([border, [(a, b) for a in line[1:-1] for b in line[1:-1]]]) * [0.25, 0.33]
    below = cover.lower_sheet(flat, len(border))
    assert (mesh.turned(flat, below) < 0).all() and -mesh.turned(flat, below).sum() / 2 == pytest.approx(0.5 * 0.66)
    _, count = np.unique(np.sort(below[:, ((0, 1), (1, 2), (2, 0))], 2).reshape(-1, 2), axis=0, return_counts=True)
    assert (count == 1).sum() == len(border)
    assert not (below < len(border)).all(1).any(), "such a triangle would lie in both sheets"


# --- the filling -------------------------------------------------------------------------------------


def test_the_filling_lies_inside_its_cover() -> None:
    x, cells = lump(5)
    cloth, skin = lump(13)
    closed = surface.Closed(cloth, mesh.surface(skin))
    x, cells = filling.inside(*filling.cut_in_eight(x, cells), closed)
    far = closed.beside(x[np.unique(mesh.surface(cells))])[0]
    assert far.max() < -0.0003 and np.median(far) == pytest.approx(-filling.GAP, abs=2e-4)
    assert not len(surface.crossings(x, mesh.surface(cells), closed.x, closed.faces))
    assert filling.quality(x, cells).min() > 0.05


def test_a_filling_that_goes_through_itself_loses_the_cells_that_do() -> None:
    """A bar bent to a ring whose ends meet and overlap: every cell is sound, and yet the solver would not start with it."""
    x, cells = tet_grid(np.linspace(0, 1, 40), np.linspace(-0.01, 0.01, 4), np.linspace(-0.01, 0.01, 4))
    angle, radius = 2.05 * np.pi * x[:, 0], 0.05 + x[:, 1]
    ring = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), x[:, 2] + 0.004 * x[:, 0]])
    cells = np.where((mesh.sizes(ring, cells) < 0)[:, None], cells[:, [0, 2, 1, 3]], cells)
    assert mesh.sizes(ring, cells).min() > 0 and len(surface.crossings(ring, mesh.surface(cells)))
    around, skin = lump(13, (0.1, 0.1, 0.1))
    left, fewer = filling.trimmed(ring, cells, surface.Closed(around, mesh.surface(skin)))
    assert not len(surface.crossings(left, mesh.surface(fewer)))
    assert 0.8 * len(cells) < len(fewer) < len(cells)


def test_cells_cut_in_eight_keep_the_volume() -> None:
    x, cells = lump(4)
    finer, many = filling.cut_in_eight(x, cells)
    assert len(many) == 8 * len(cells) and mesh.sizes(finer, many).min() > 0
    assert mesh.sizes(finer, many).sum() == pytest.approx(mesh.sizes(x, cells).sum())


def test_the_sag_of_a_column() -> None:
    """Straight down, a column of height h sinks by h^2 / 2 where density * gravity = Young's modulus * 1/m, and by w h more under w metres."""
    x, cells = tet_grid(np.linspace(0, 0.02, 2), np.linspace(0, 0.02, 2), np.linspace(0, 0.2, 21))
    top, even = x[:, 2] > 0.199, np.ones(len(cells))
    assert filling.sag(x, cells, 0.0, even, 0.0)[top, 2] == pytest.approx(-(0.2**2) / 2, rel=0.03)
    soft = np.where(x[cells][:, :, 2].mean(1) > 0.1, 0.1, 1.0)
    assert filling.sag(x, cells, 0.0, soft, 0.0)[top, 2].mean() == pytest.approx(-(0.015 + 0.005 * 10), rel=0.03)


def test_the_top_is_loose_down_to_its_depth() -> None:
    x = np.column_stack([np.zeros((5, 2)), 0.1 - np.array([0.0, 0.02, 0.03, 0.04, 0.1])])
    upper = np.column_stack([np.random.default_rng(0).uniform(-0.01, 0.01, (30, 2)), np.full(30, 0.1)])
    assert filling.looseness(x, upper, 0.03) == pytest.approx([1, 1, 0.5, 0, 0])


# --- all of it ---------------------------------------------------------------------------------------


def test_a_turned_pillow_is_found_where_it_lies() -> None:
    own = np.random.default_rng(1).normal(size=(40, 3))
    turn, place = geom.quat_to_mat([0.8, 0.0, 0.1, 0.59]), np.array([0.3, -2.0, 0.1])
    got = bodies._pose(own, (own @ turn.T + place).astype(np.float32))
    assert got[0] == pytest.approx(turn, abs=1e-6) and got[1] == pytest.approx(place, abs=1e-6)


def test_the_bodies_are_those_of_the_run(scene: tuple[Assets, Rollout]) -> None:
    assets, run = scene
    made = bodies.cut(assets, run, "cushion", "stone", 0.5, Numbers())
    cloth = made.cloth
    assert made.drawn + made.origin == pytest.approx(run.surface(assets, "cushion", 0.0), abs=1e-6)
    assert cloth.seen == pytest.approx(made.drawn[cloth.vertex]) and made.drawn[:, 2].min() > -0.003
    # above every vertex is a node, below every second grid line: with the ones left out they are the whole drawn cloth
    assert sorted([*cloth.vertex, *cloth.left]) == list(range(len(cloth.vertex) + len(cloth.left)))
    assert (cloth.side == 1).sum() == 39 * 47 and (cloth.side == -1).sum() < 0.3 * 39 * 47
    between = np.einsum("lk,lkj->lj", cloth.left_shares, cloth.flat[cloth.left_on])
    assert between == pytest.approx(np.load(assets.meshes / "cushion_panels.npz")["drawn_flat"][cloth.left])
    # closed, looking outwards, and the filling in it
    assert np.linalg.det(cloth.start[cloth.faces]).sum() / 6 == pytest.approx(1.8e-3, rel=0.04)
    assert not len(surface.crossings(cloth.start, cloth.faces))
    assert surface.Closed(cloth.start, cloth.faces).beside(made.filling.start)[0].max() < -0.0003
    assert (made.filling.unloaded - made.filling.start)[:, 2].max() > 0.001, "without its weight it is higher"
    # the twin began 1.5 mm inside of the cushion
    [twin] = made.beside
    assert not len(surface.crossings(twin.vertices, twin.faces, cloth.start, cloth.faces))
    assert surface.Closed(cloth.start, cloth.faces).beside(twin.vertices)[0].min() > 0.0005


def test_a_neighbour_goes_away_to_its_own_side(scene: tuple[Assets, Rollout]) -> None:
    assets, run = scene
    cloth = bodies.cut(assets, run, "cushion", "stone", 0.5, Numbers()).cloth
    twin = mesh.Mesh(cloth.start.copy(), cloth.faces)
    for axis, side in ((0, -1), (0, 1), (1, -1)):
        away = np.zeros(3)
        away[axis] = side * (np.ptp(cloth.start[:, axis]) - 0.002)
        moved = bodies._aside(twin.moved(away), cloth).vertices - twin.vertices - away
        assert (
            np.abs(np.delete(moved, axis, 1)).max() == 0
            and (moved[:, axis] * side).min() > -1e-12
            and np.abs(moved).max() > 0.001
        )
    with pytest.raises(Refused, match="neighbour_in_the_way"):
        bodies._aside(twin.moved([0.05, 0, 0]), cloth)


def test_of_the_weight_the_piece_that_comes_down_first_counts(scene: tuple[Assets, Rollout]) -> None:
    assets, _ = scene
    upright, turned = np.array([1.0, 0, 0, 0]), np.array([0.0, 1.0, 0, 0])
    piece = Shape("convex", mesh="stone_0.obj")
    both = [piece, dataclasses.replace(piece, pos=[0.0, 0.0, 0.1])]
    kettle = dataclasses.replace(assets, items=[dataclasses.replace(assets.get("stone"), collision=both)])
    for quat, high in ((upright, 0.0), (turned, 0.1)):
        assert bodies._sole(kettle, "stone", np.zeros(3), quat).vertices[:, 2].mean() == pytest.approx(high)
    kettle.items[0].collision[1] = Shape("sphere", [0.02])
    with pytest.raises(Refused, match="not_simulated"):
        bodies._sole(kettle, "stone", np.zeros(3), upright)


def test_without_its_panels_a_pillow_is_refused(scene: tuple[Assets, Rollout]) -> None:
    with pytest.raises(Refused, match="no_panels"):
        bodies._panels(scene[0], "stone")
