"""A thing's sizes against its surface, its outline and its mass."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Assets, Camera, geom, mesh
from real2sim.things.kinds import KINDS, Body, Given, rests

EYE = Camera((640, 360), np.array([[800.0, 0, 320], [0, 800, 180], [0, 0, 1]]),
             geom.look_at(np.array([0, 0, 0.3]), np.array([0, 0.6, 0.0])), np.arange(2) / 30)  # fmt: skip
SIZES = {"sphere": [0.066], "box": [0.05, 0.07, 0.03], "cylinder": [0.06, 0.1], "cup": [0.09, 0.06, 0.1]}


def body(kind: str, size: list[float] | None = None) -> Body:
    return Body(kind, np.array(size or SIZES[kind]), 0.002 if kind == "box" else 0.0)


@pytest.fixture
def bracket(truth_stack_push) -> Body:
    given = Given.of(truth_stack_push.load("assets"), "bracket")
    return Body("mesh", np.array([given.longest]), given=given)


@pytest.mark.parametrize("kind", SIZES)
def test_the_outline_moves_with_the_sizes_as_told(kind: str) -> None:
    """The reach of the outline in every direction of the picture, with one size a little larger."""
    one, step = body(kind), 2e-3
    pos, quat = np.array([0.03, 0.6, 0.06]), geom.rotvec_to_quat([0.3, 0.2, 0.7])
    lines = one.look().lines(EYE, pos, quat)
    lines = lines[~lines.crease]
    ways = [np.array([np.cos(a), np.sin(a)]) for a in np.arange(8) * np.pi / 4 + 0.2]
    ahead = one.grows(lines.local)
    for k in range(len(SIZES[kind])):
        size = np.array(SIZES[kind])
        size[k] += step
        larger = body(kind, size.tolist()).look().lines(EYE, pos, quat)
        moved = EYE.project((lines.local + step * ahead[:, :, k]) @ geom.quat_to_mat(quat).T + pos)[0]
        far = [(larger.pixel @ way).max() - (lines.pixel @ way).max() for way in ways]
        told = [(moved @ way).max() - (lines.pixel @ way).max() for way in ways]
        assert np.max(far) > 0.5 and told == pytest.approx(far, abs=0.1)


@pytest.mark.parametrize("kind", SIZES)
def test_an_asset_is_whole(kind: str, tmp_path: Path) -> None:
    folder = tmp_path / "meshes"
    folder.mkdir()
    one = body(kind)
    asset, middle = one.asset("it", "dynamic", "wood", folder)
    assets = Assets([asset], folder, metric=True)
    assets.save(tmp_path / "assets")
    volume, com, inertia = mesh.solid(mesh.read_obj(folder / "it.obj"))
    assert np.abs(com).max() < 1e-9 and asset.volume == pytest.approx(volume)
    assert sorted(asset.inertia) == pytest.approx(np.linalg.eigvalsh(inertia).tolist())
    points, radius = one.hull()
    drawn = mesh.read_obj(folder / "it.obj").vertices + middle
    assert drawn.max(0) == pytest.approx(points.max(0) + radius, abs=2e-4) and drawn.min(0) == pytest.approx(
        points.min(0) - radius, abs=2e-4
    )
    assert asset.symmetry == KINDS[kind].symmetry


def test_a_cup_is_hollow(tmp_path: Path) -> None:
    """Its convex pieces fill the wall and the bottom and leave the room for a ball."""
    one = body("cup")
    asset, middle = one.asset("cup", "dynamic", "clay", tmp_path)
    pieces = [mesh.read_obj(tmp_path / s.mesh) for s in asset.collision]
    assert sum(mesh.solid(p)[0] for p in pieces) == pytest.approx(asset.volume, rel=0.06)
    room = np.array([[0, 0, -0.046], [0.025, 0, -0.03], [0, 0.04, 0.04], [0, 0, 0.04]]) - middle
    solid = np.array([[0, 0, -0.0485], [0.0285, 0, -0.049], [0, 0.0445, 0.0495]]) - middle
    for places, taken in ((room, False), (solid, True)):
        assert all(any(_in(p, place) for p in pieces) == taken for place in places)


def _in(piece: mesh.Mesh, place: np.ndarray) -> bool:
    a, b, c = np.moveaxis(piece.vertices[piece.faces], 1, 0)
    return bool((np.cross(b - a, c - a) * (place - a)).sum(1).max() < 1e-12)


def test_a_given_shape_grows_as_a_whole(bracket: Body, tmp_path: Path) -> None:
    twice = Body("mesh", 2 * bracket.size, given=bracket.given)
    true = bracket.given.asset
    asset, middle = twice.asset("bracket", "dynamic", "", tmp_path)
    assert asset.volume == pytest.approx(8 * true.volume, rel=1e-3) and np.abs(middle).max() < 1e-6
    assert sorted(asset.inertia) == pytest.approx([4 * x for x in sorted(true.inertia)], rel=1e-3)
    assert [s.kind for s in asset.collision] == ["convex"] * 3 and all(
        (tmp_path / s.mesh).exists() for s in asset.collision
    )


def test_how_things_lie() -> None:
    """Every way to lie has its lowest places at one height."""
    for kind in SIZES:
        points, _ = body(kind).hull()
        for quat in rests(kind):
            high = points @ geom.quat_to_mat(quat)[2]
            assert (high < high.min() + 1e-9).sum() >= {"sphere": 1, "cylinder": 2}.get(kind, 4)


@pytest.mark.parametrize(
    ("kind", "wall", "more"),
    [
        ("sphere", 0.0065, [1.381] * 3),
        ("box", 0.001, [1.454, 1.616, 1.428]),
        ("cylinder", 0.001, [1.490, 1.490, 1.713]),
    ],
)
def test_what_is_hollow_weighs_as_much_and_is_harder_to_turn(kind, wall, more, tmp_path: Path) -> None:
    """The density of something closed is that of all it encloses, as scales and a ruler tell it. The first one is like a tennis ball."""
    solid, hollow = (replace(body(kind), wall=w).asset("it", "dynamic", "", tmp_path)[0] for w in (None, wall))
    assert hollow.volume == solid.volume
    assert np.divide(hollow.inertia, solid.inertia) == pytest.approx(more, abs=0.005)
