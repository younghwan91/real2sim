"""Engines on scenes with a known answer, coarse and quick. MuJoCo runs here. SuperDex and Newton run in containers only (docs of `on_*`), and
ZOZO's solver in the image of `engines.zozo`, where .github/workflows/zozo.yml calls these tests too."""

import importlib.util

import numpy as np
import pytest

from real2sim.bench.soft import on_mujoco, on_zozo, scenes, truth

zozo = pytest.mark.skipif(importlib.util.find_spec("frontend") is None, reason="runs where ZOZO's solver is")


def test_a_squeezed_cube_with_our_law() -> None:
    """The law is added from outside, cell by cell, and has to hold up to 60 %, where the built-in one has long given way."""
    scene = scenes.make("cube", law="log", poisson=0.1, n=2)
    rows = scenes.measure(scene, on_mujoco.run(scene))["rows"]
    deep = [row for row in rows if row["squeeze"] >= 0.3]
    assert deep[-1]["squeeze"] == 0.6
    for row in deep:
        assert row["error_%"] == pytest.approx(0, abs=5)


def test_a_sheet_hangs_like_the_elastica() -> None:
    scene = scenes.make("sheet", n=12)
    seen = scenes.measure(scene, on_mujoco.run(scene))
    assert seen["drop_error_%"] == pytest.approx(0, abs=1.5) and seen["off_mm"] < 2


@zozo
def test_zozo_squeezes_a_cube_with_our_law() -> None:
    scene = scenes.make("cube", law="log", poisson=0.1)
    run = on_zozo.run(scene)
    rows = scenes.measure(scene, run)["rows"]
    for row in rows:
        print({k: round(v, 4) for k, v in row.items()})
    print("s per simulated s", round(run.cost, 1))
    assert rows[-1]["squeeze"] == 0.6 and all(
        row["error_%"] == pytest.approx(0, abs=5) for row in rows if row["squeeze"] >= 0.3
    )
    assert rows[-1]["wide"] == pytest.approx(rows[-1]["true_wide"], abs=0.01)


@zozo
def test_zozo_bends_a_beam_as_far_as_linear_cells_let_it() -> None:
    """MuJoCo and SuperDex are 15.8 and 15.9 % too stiff on this mesh, quadratic cells hit it to 0.2 %."""
    scene = scenes.make("beam", law="log")
    seen = scenes.measure(scene, on_zozo.run(scene))
    print(seen)
    assert seen["error_%"] == pytest.approx(-16, abs=2) and seen["drift_mm"] < 0.01


def test_the_force_that_is_read_off_the_cells() -> None:
    """An evenly squeezed cube presses on both plates as the closed form says, and nothing inside of it pushes the whole."""
    scene = scenes.make("cube", law="log", poisson=0.1, n=3)
    soft, side = scene.soft, scene.note["side"]
    stress, wide = truth.squeezed(soft.young, soft.poisson, "log", 0.4)
    plates = [on_zozo.closed(r) for r in scene.rigid]
    force = on_zozo.presses(scene, soft.x * [wide, wide, 0.4], plates, np.array([-0.021, 0.4 * side + 0.021]))
    assert force == pytest.approx([stress * side**2, -stress * side**2])
    bent = soft.x + 0.004 * np.random.default_rng(1).normal(size=soft.x.shape)
    push = on_zozo.pushed(soft, bent)
    assert np.abs(push.sum(0)).max() < 1e-9 * np.abs(push).sum() and np.abs(np.cross(bent, push).sum(0)).max() < 1e-9
