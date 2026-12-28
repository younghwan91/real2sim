"""The cabin of a car made of a few plates, on a way that is known."""

import numpy as np
import pytest

from real2sim.contract import Course, Structure, geom
from real2sim.contract.crash import Part
from real2sim.riders import cabin, model
from real2sim.riders.hybrid3 import turn
from real2sim.riders.numbers import Numbers

CLOCK = np.arange(-2, 101) / 1000.0
PLATES = {
    "dashmain": (-1.3, 0.0, 0.8),
    "steeringcolmwheel": (-1.6, 0.3, 0.9),
    "seat_cover_null": (-2.0, 0.3, 0.5),
    "floorleft1": (-1.7, 0.0, 0.2),
}


def car() -> Structure:
    grid = np.stack(np.meshgrid(np.arange(9), np.arange(7), indexing="ij"), -1).reshape(-1, 2) * 0.05
    nodes = np.concatenate(
        [np.c_[grid + p[:2], np.full(len(grid), p[2])] for p in map(np.array, PLATES.values())]
    ).astype(np.float32)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(8), np.arange(6), indexing="ij"))
    quad = np.stack([i * 7 + j, i * 7 + j + 1, (i + 1) * 7 + j + 1, (i + 1) * 7 + j], 1)
    shells = np.concatenate([quad + k * len(grid) for k in range(len(PLATES))]).astype(np.int32)
    parts = [Part(k + 1, name, "trim", True, 0.001, 1000.0, None, 1.0) for k, name in enumerate(PLATES)]
    return Structure(
        nodes=nodes, node_ids=np.arange(1, len(nodes) + 1), shells=shells, shell_part=np.repeat(np.arange(len(PLATES)), len(quad)).astype(np.int32),
        solids=np.zeros((0, 8), np.int32), solid_part=np.zeros(0, np.int32), parts=parts,
    )  # fmt: skip


def going(structure: Structure, bent: float = 0.0, nod: float = 1.0) -> Course:
    """15 m/s, slowed down by 200 m/s2 and nodding by so many rad/s; the dashboard ends as a V, `bent` deep."""
    x = []
    for t in CLOCK:
        s = max(t, 0.0)
        moved = structure.nodes @ turn("y", nod * s).T + [15.0 * t - 100 * s * s, 0, 0]
        its = np.unique(structure.shells[structure.shell_part == 0])
        moved[its, 0] += bent * s / CLOCK[-1] * np.abs(structure.nodes[its, 1] - 0.15) / 0.15
        x.append(moved)
    x = np.array(x)
    return Course(
        t=CLOCK, x0=x[0].astype(np.float32), move=np.stack([Course.way(p, x[0]) for p in x]), engine="mock@1",
        strain=np.zeros((1, len(structure.shells)), np.uint8), t_strain=np.zeros(1), gone=np.full(len(structure.shells), np.inf, np.float32),
    )  # fmt: skip


def test_a_stiff_cabin_is_one_piece_each_and_goes_its_way():
    its = car()
    for name in ("dashboard", "wheel", "seat left", "floor"):
        surface = cabin.carried(its, going(its), name, 0.015)
        [piece] = surface.pieces
        assert piece.name == name and piece.off.max() < 2e-4  # the steps in which a course is kept
        want = piece.x @ turn("y", 0.1).T + [15 * 0.1 - 1.0, 0, 0]
        assert np.abs(piece.at(-1, piece.x) - want).max() < 3e-4


def test_a_surface_that_bends_is_carried_by_as_many_pieces_as_it_takes():
    its = car()
    course = going(its, bent=0.06)
    [whole] = cabin.carried(its, course, "dashboard", np.inf).pieces
    assert whole.off.max() > 0.015
    surface = cabin.carried(its, course, "dashboard", 0.010)
    assert 2 <= len(surface.pieces) <= 4 and max(p.off.max() for p in surface.pieces) < 0.012
    assert sum(len(p.x) for p in surface.pieces) == len(surface.x) and surface.faces.max() == len(surface.x) - 1
    assert [p.name for p in surface.pieces] == [f"dashboard {k}" for k in range(1, len(surface.pieces) + 1)]
    for number, piece in enumerate(surface.pieces):
        assert np.array_equal(surface.x[surface.of == number], piece.x)


def test_things_that_go_different_ways_are_told_apart_wherever_they_lie():
    """Every second row of the plate flutters: no cut through the middle would part them, and two motions explain all of it."""
    its = car()
    course = going(its)
    plate = np.unique(its.shells[its.shell_part == 0])
    loose = plate[(np.arange(len(plate)) // 7) % 2 == 0]
    x = np.stack([course.nodes(t).astype(float) for t in CLOCK])
    x[:, loose, 2] += 0.05 * np.sin(200 * np.maximum(CLOCK, 0))[:, None]
    moved = Course(
        t=CLOCK, x0=x[0].astype(np.float32), move=np.stack([Course.way(p, x[0]) for p in x]), engine="mock@1",
        strain=course.strain, t_strain=course.t_strain, gone=course.gone,
    )  # fmt: skip
    surface = cabin.carried(its, moved, "dashboard", 0.010)
    assert len(surface.pieces) == 2 and max(p.off.max() for p in surface.pieces) < 1e-3
    assert {tuple(np.sort(p.rows)) for p in surface.pieces} == {tuple(loose), tuple(np.setdiff1d(plate, loose))}


def test_the_spin_of_a_piece():
    its = car()
    [floor] = cabin.carried(its, going(its), "floor", 0.015).pieces
    at, omega = cabin.spin(floor, CLOCK)
    assert omega[at > 0.01][:, 1] == pytest.approx(1.0, abs=0.35)  # from positions in steps of 0.1 mm
    assert omega[at > 0.01][:, 1].mean() == pytest.approx(1.0, abs=0.01)
    assert np.abs(omega[:, [0, 2]]).max() < 0.35


def test_the_bags_fire_by_the_rule():
    """7 inches of free flight at 200 m/s2 take 42.2 ms; 30 less."""
    its = car()
    [floor] = cabin.carried(its, going(its, nod=0.0), "floor", 0.015).pieces
    assert model.fires(15.0, floor, CLOCK, Numbers()) == pytest.approx(np.sqrt(2 * 0.1778 / 200) - 0.030, abs=5e-4)
    assert model.fires(5.0, floor, CLOCK, Numbers()) == float("inf")


def test_the_cabin_says_itself_how_it_stands_at_the_touch():
    """A car that has settled on its springs does not stand as in its own file."""
    its = car()
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = turn("y", -0.02), [1.5, 6.0, -0.03]
    course = going(its)
    settled = np.stack([geom.transform(T, course.nodes(t)) for t in CLOCK])
    moved = Course(
        t=CLOCK, x0=settled[0].astype(np.float32), move=np.stack([Course.way(p, settled[0]) for p in settled]), engine="mock@1",
        strain=course.strain, t_strain=course.t_strain, gone=course.gone,
    )  # fmt: skip
    assert np.abs(cabin.stands(its, moved) - T).max() < 2e-4
