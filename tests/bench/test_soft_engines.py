"""MuJoCo's flex on two scenes with a known answer, coarse and quick. SuperDex, Newton and ZOZO run in containers only (docs of `on_*`)."""

import pytest

from real2sim.bench.soft import on_mujoco, scenes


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
