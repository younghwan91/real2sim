"""The search for a start: what it takes off an unloaded shape, and that every set of the first guess of a pillow comes to rest."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "engines"))
from checks import Thing
from test_filling import grid
from test_superdex import CLOTH, FOAM, installed, numbers, press, scene

from real2sim.contract import Params, Quantity, Rope, Scene, Shape, Soft, load_engine
from real2sim.engines.superdex import Settings, rest
from real2sim.softshape import body
from real2sim.softshape.sewn import sewn
from real2sim.sysid.search import guessed
from real2sim.sysid.soft import evenly, near
from real2sim.sysid.soft_priors import COVER, FILLING, FLUFFED, LOOSE, WOVEN


def quantile(moves: np.ndarray, share: float) -> float:
    return float(np.quantile(np.linalg.norm(moves, axis=-1), share))


def unturned(nodes: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """The moves without the small turn of the whole body in them, which no unloaded shape can take back."""
    arms, moves = nodes - nodes.mean(0), moves - moves.mean(0)
    turns = np.stack([np.cross(axis, arms).ravel() for axis in np.eye(3)], 1)
    return moves - (turns @ np.linalg.lstsq(turns, moves.ravel(), rcond=None)[0]).reshape(-1, 3)


def test_the_dents_of_folds_are_no_sag() -> None:
    nodes, cells = grid((0.4, 0.4, 0.1), (16, 16, 4))
    sag, dents, high = np.zeros_like(nodes), np.zeros_like(nodes), nodes[:, 2] / 0.1
    sag[:, 2] = -0.01 * high**2 * np.cos(np.pi * nodes[:, 0] / 0.8)
    dents[:, 2] = -0.004 * high * (np.round(nodes[:, 0] / 0.025) % 2)
    seen = rest.Sag(nodes, cells)
    assert seen(np.tile([0.01, 0, 0.02], (len(nodes), 1))) == pytest.approx(0, abs=1e-12), "it goes as a whole"
    assert quantile(seen(sag) - sag + seen.together(sag), 1.0) < 1.5e-3
    assert np.ptp(seen(dents)[nodes[:, 2] > 0.099, 2]) < 1e-3


def test_the_folds_of_a_stiff_cover_are_not_copied_into_the_unloaded_shape() -> None:
    """In place of the engine: columns whose upper half gives way by a third, below a cover that is stiffer than all of them. It lets nothing
    more than 2 mm above the seen top, and its folds press every other row 4 mm below it, whatever the unloaded shape is."""
    seen, cells = grid((0.4, 0.4, 0.1), (16, 16, 4))
    top, fold = seen[:, 2] > 0.099, np.round(seen[:, 0] / 0.025) % 2 == 0

    def lie(shapes, low, steps=0, calm=0.0):
        x = shapes["pillow"][0].copy()
        x[:, 2] -= x[:, 2].min()
        x[:, 2] = np.minimum(x[:, 2], 0.05) + 0.67 * np.maximum(x[:, 2] - 0.05, 0)
        x[top, 2] = np.minimum(x[top, 2], np.where(fold, 0.096, 0.102)[top])
        return {"pillow": (x - [0, 0, low],)}

    sag = rest.Sag(seen, cells)
    off = lambda shapes, low: quantile(sag(lie(shapes, low)["pillow"][0] - seen), 0.95)
    shapes, low = rest.search({"pillow": seen}, {"pillow": cells}, lie, 5e-4)
    assert off({"pillow": (seen,)}, 5e-4) > 8e-3 and off(shapes, low) < 2.5e-3
    assert np.ptp(shapes["pillow"][0][top, 2]) < 2e-3


def test_a_correction_goes_further_where_only_a_share_of_it_comes_through() -> None:
    sag = np.ones((5, 3))
    assert rest.further(1.0, sag, 0.5 * sag) == pytest.approx(2.0)
    assert rest.further(2.0, sag, 0.5 * sag) == rest.FURTHEST
    assert rest.further(1.0, sag, -0.2 * sag) == 1.0


def drawn(count: int) -> list[dict[str, float]]:
    """Sets of the first guess of a pillow as `sysid.soft` draws them, for the thing `block` of `foam`."""
    guess = {f"/materials/foam:{k}": q for table in (FILLING, COVER, LOOSE, WOVEN) for k, q in table["pillow"].items()}
    guess |= {f"/objects/block:{k}": q for k, q in FLUFFED.items()}
    unknowns = near([u for u in guessed(guess) if not u.name.endswith(("exponent", "loss", "bending"))])
    rows = evenly(np.random.default_rng(0), unknowns, count)
    return [{u.name: u.value(x) for u, x in zip(unknowns, row)} for row in rows]


def sewn_pillow(folder: Path, seconds: float, things: dict[str, Thing]) -> Scene:
    """`block`, half as wide as a real pillow, sewn and filled as `softshape` does it."""
    shape = sewn((0.254, 0.33), 4.5e-3, (10, 13), 0.08)
    cloth = shape.vertices - [0, 0, shape.vertices[:, 2].min()]
    nodes, cells = body.fill(cloth, shape.faces, 500, radius=0.003, lip=0.35, within=0.002, ridge=cloth[shape.seam])
    return scene(
        folder, seconds, nodes, cells, things, soft=Soft("solid", 3e-4, "foam", cover="loose", gathered=0.08),
        cover0={"block": cloth}, cover_faces={"block": shape.faces}, cover_flat={"block": shape.cut},
    )  # fmt: skip


@installed
def test_every_set_of_the_first_guess_starts_where_it_is_seen_and_stays(tmp_path: Path) -> None:
    """Before the search went on from where it lay, two of these sixteen were lost. This small round pillow rolls by up to 0.03 rad, and that
    aside its sag is 0.1 to 0.8 mm; with five times the iterations the four worst of them keep 0.3 to 0.5 mm. Three times that may be left."""
    from real2sim.engines.superdex.world import World, _nodes

    one = sewn_pillow(tmp_path, 0.3, {})
    known = {k: q.value for k, q in numbers(FOAM | CLOTH, 0.4, density=17.0).values.items() if "steel" not in k}
    sag, settings, loosest = rest.Sag(one.soft0["block"], one.cells["block"]), Settings(push=2.5), 1.0
    for row in drawn(16):
        found, low = World.start(one, known | row, settings)
        assert quantile(sag(unturned(one.soft0["block"], found["block"][1] - one.soft0["block"])), 0.95) < 1.5e-3, row
        world = World(one, known | row, settings, found, low)
        for _ in range(20):
            world.step(1 / 60)
        moved = [_nodes(a) - x for a, x in zip((world.fillings["block"], world.covers["block"]), found["block"][1:])]
        world.close()
        assert quantile(np.concatenate(moved), 0.95) < 5e-4, row
        loosest = min(loosest, row["/objects/block:fluffed_share"])
    assert loosest < 0.03


@installed
def test_no_fold_snaps_over_once_a_film_has_begun(tmp_path: Path) -> None:
    """A ball hangs above the pillow and stays there. A search that stops when most nodes are calm leaves a fold here that moves by 3 mm in the
    first second. The frozen limit for the film is 0.5 px of 640, some 0.8 mm."""
    ball = {"ball": Thing(Shape("sphere", [0.05]), (0, 0, 0.5))}
    rope = Rope("strap", "ball", [0, 0, 0.05], [0, 0, 1.15], speed=0.0, start=0.0)
    film = dataclasses.replace(sewn_pillow(tmp_path, 1.0, ball), ropes=[rope])
    row = {k: Quantity(x, "1", 0, -1, 1e9, "truth", "test") for k, x in drawn(16)[15].items()}
    params = Params(numbers(FOAM | CLOTH, 0.4, density=17.0).values | row)
    run = load_engine("superdex", film, params, push=2.5).run([{}])[0]
    for x in (run.soft["block"], run.cover["block"]):
        assert np.linalg.norm(x - x[0], axis=2).max() < 8e-4


@installed
def test_eight_iterations_come_close_to_a_converged_run(tmp_path: Path) -> None:
    """A slab comes down by 6 cm, from one start. With the contact inside as stiff as elsewhere the force was 1.1 N off on average, now 0.2."""
    from real2sim.engines.superdex.world import World

    pressed, settings = sewn_pillow(tmp_path, 0.6, press(0.1, 0.122)), Settings(push=2.5)
    known = {
        k: q.value for k, q in numbers(FOAM | CLOTH, 0.4, density=17.0).values.items() if "steel__support" not in k
    }
    values = known | drawn(16)[2]
    found = World.start(pressed, values, settings)
    force, cloth = [], []
    for iterations in (settings.iterations, 40):
        run = World(pressed, values, dataclasses.replace(settings, iterations=iterations), *found).run()
        tenths = np.floor((run.t - 0.2) / 0.1 + 1e-9)
        force.append([run.driver_force["slab"][tenths == k, 2].mean() for k in range(4)])
        cloth.append(run.cover["block"][-1].astype(float))
    assert np.abs(np.subtract(*force)).mean() < 0.4
    assert quantile(cloth[0] - cloth[1], 0.5) < 1e-3
