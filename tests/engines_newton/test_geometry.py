"""What the adapter for Newton does before Newton begins: cutting the cloth, hanging things on it, saying no."""

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from small import HALF, ball, bricks, cloth, cube, filling, params, scene

from real2sim.contract import Refused, geom, load_engine, mesh
from real2sim.engines.newton import cover, geometry

X, FACES, FLAT = cloth()
FINE = lambda x: np.clip(0.01 + 0.1 * np.linalg.norm(x[:, :2], axis=1), 0.01, 0.02)


@pytest.fixture(scope="module")
def cut() -> cover.Cloth:
    return cover.cut(X, FACES, FLAT, FINE)


def test_the_new_cloth_is_closed_and_as_large_as_the_old_one(cut: cover.Cloth) -> None:
    edges = np.concatenate([cut.faces[:, [0, 1]], cut.faces[:, [1, 2]], cut.faces[:, [2, 0]]])
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert {(b, a) for a, b in edges.tolist()} == {(a, b) for a, b in edges.tolist()}, "every edge has two triangles"
    for own, given in (
        (mesh.sizes(cut.nodes, cut.faces), mesh.sizes(X, FACES)),
        (geometry.panels(cut.flat, cut.faces)[1], geometry.panels(FLAT, FACES)[1]),
    ):
        assert own.sum() == pytest.approx(given.sum(), rel=0.01)
    assert np.linalg.det(cut.nodes[cut.faces]).sum() == pytest.approx(np.linalg.det(X[FACES]).sum(), rel=0.02)
    assert np.array_equal(np.sort(mesh.seam(cut.faces, cut.flat)), np.arange(cut.seam))
    assert np.array_equal(cut.side == 0, np.arange(len(cut.side)) < cut.seam)


def test_the_new_cloth_is_fine_where_it_shall_be(cut: cover.Cloth) -> None:
    corners = cut.nodes[cut.faces]
    long = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2)
    upper, middle = (cut.side[cut.faces] > 0).all(1), np.linalg.norm(corners.mean(1)[:, :2], axis=1)
    assert np.median(long[upper & (middle < 0.03)]) == pytest.approx(0.012, rel=0.25)
    assert np.median(long[upper & (middle > 0.10)]) == pytest.approx(0.02, rel=0.25)
    e = np.roll(corners, -1, 1) - corners
    e /= np.linalg.norm(e, axis=2, keepdims=True)
    assert np.percentile(np.degrees(np.arccos(-(e * np.roll(e, -1, 1)).sum(2))), 2) > 20


def test_yarns_run_along_the_panels(cut: cover.Cloth) -> None:
    """A shape stretched along x stretches the first yarn on both panels and leaves the second alone."""
    edges, area = geometry.panels(FLAT, FACES)
    assert (area > 0).all() and (np.linalg.det(edges) > 0).all()
    wide = np.c_[FLAT * [1.1, 1.0], np.zeros(len(FLAT))][FACES]
    seen = np.stack([wide[:, 1] - wide[:, 0], wide[:, 2] - wide[:, 0]], -1) @ np.linalg.inv(edges)
    assert np.linalg.norm(seen[:, :, 0], axis=1) == pytest.approx(1.1) and np.linalg.norm(
        seen[:, :, 1], axis=1
    ) == pytest.approx(1)


def test_the_scenes_nodes_follow_the_cloth(cut: cover.Cloth) -> None:
    side = geometry.sides(FACES, FLAT)
    ties = geometry.tie(FLAT, side, cut)
    assert np.abs(mesh.carry(cut.nodes, *ties) - X).max() < 2e-3
    turn = geom.quat_to_mat(geom.rotvec_to_quat(np.array([0.3, -0.2, 0.5])))
    moved = cut.nodes @ turn.T * 1.02 + [0.1, 0, 0]
    assert np.abs(mesh.carry(moved - cut.nodes, *ties) + X - (X @ turn.T * 1.02 + [0.1, 0, 0])).max() < 2e-3
    pressed = np.where(cut.side[:, None] > 0, [0, 0, -0.01], [0, 0, 0.0])
    follow = mesh.carry(pressed, *ties)[:, 2]
    assert follow[side < 0] == pytest.approx(0, abs=4e-3) and np.median(follow[side > 0]) == pytest.approx(-0.01)
    assert cover.along(X, X @ turn.T + 1, cut.nodes) == pytest.approx(cut.nodes @ turn.T + 1)


def test_the_drawn_mesh_hangs_on_the_new_cloth(cut: cover.Cloth) -> None:
    """Its vertices are the scene's nodes here; the pressed place is narrower than the way between two of these."""
    alone = {"follow_nodes": np.arange(len(X))[:, None], "follow_weights": np.ones((len(X), 1))}
    tables = {k: {"pillow": v} for k, v in (alone | {"cover_flat": FLAT, "cover_faces": FACES}).items()}
    far = np.linalg.norm(cut.flat, axis=1)
    pressed = cut.nodes - np.stack([0 * far, 0 * far, 0.01 * np.exp(-((far / 0.02) ** 2)) * (cut.side > 0)], -1)
    drawn = geometry.draw(SimpleNamespace(**tables), "pillow", X, cut, np.stack([cut.nodes, pressed]))
    assert drawn.shape == (2, *X.shape) and np.abs(drawn[0] - X).max() < 1e-6
    middle = np.linalg.norm(FLAT, axis=1) < 1e-6
    assert (drawn[1] - X)[middle, 2].min() == pytest.approx(-0.01, abs=1.5e-3)
    assert np.abs((drawn[1] - X)[geometry.sides(FACES, FLAT) < 0]).max() < 1e-3


def test_between_samples_and_at_their_ends() -> None:
    times, x = np.array([0.0, 1.0, 2.0]), np.array([[0.0], [2.0], [3.0]])
    assert geometry.between(times, x, np.array([-1, 0.5, 1.0, 1.5, 9]))[:, 0] == pytest.approx([0, 1, 2, 2.5, 3])
    turns = np.array([[1.0, 0, 0, 0], [-1, 0.1, 0, 0], [1, -0.2, 0, 0]])
    assert (geometry.one_side(turns)[:, 0] > 0).all()
    assert geometry.earliest(np.array([[2**30, 7, 5]]), ["a"], ["support", "b", "b"]) == {("a", "b"): 5}


def test_what_it_cannot_do_it_refuses(tmp_path: Path) -> None:
    good = scene(tmp_path, 0.2, **ball(0.2))

    def refusal(made=good, **changes) -> str:
        with pytest.raises(Refused) as refused:
            load_engine("newton", made, params(**changes))
        return refused.value.code

    load_engine("newton", good, params())
    assert refusal(young=None) == refusal(cover=None) == refusal(rub=None) == refusal(cover=0.0) == "no_material"
    assert refusal(poisson=0.49) == refusal(rub=0.0) == "impossible_value"
    assert refusal(tension=0.01) == "not_simulated"
    assert refusal(**{"/pairs/down__steel:restitution": 0.4}) == "not_simulated"
    load_engine(
        "newton", good, params(**{"/pairs/steel__support:restitution": 0.4})
    )  # these two do not touch, it says so
    assert refusal(dataclasses.replace(good, cover_flat={})) == "no_panels"
    bare = scene(tmp_path / "bare", 0.2, cube(0.1, 1))
    assert refusal(bare) == "not_simulated", "a cover that is tied to its filling"
    two = {
        k: v | {"other": v["pillow"]} for k, v in (("soft", bare.soft), ("soft0", bare.soft0), ("cells", bare.cells))
    }
    assert refusal(dataclasses.replace(bare, **two), cover=None) == "not_simulated"


def test_the_small_pillow_is_sound() -> None:
    nodes, cells = filling()
    assert mesh.sizes(nodes, cells).min() > 0 and len(bricks(np.arange(8).reshape(2, 2, 2))) == 6
    assert np.abs(nodes[:, :2]).max(0) == pytest.approx(0.8 * HALF)
