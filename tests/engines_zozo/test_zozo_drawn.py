"""The pressed cloth on the drawn mesh."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import zozo_small as small
from test_zozo_bodies import flat_cloth

from real2sim.contract import Assets, Rollout, geom, mesh
from real2sim.engines.zozo import Numbers, bodies, drawn
from real2sim.engines.zozo.modules import REST

UPRIGHT = np.array([1.0, 0, 0, 0])


def test_the_broad_part_of_a_motion() -> None:
    flat, faces = flat_cloth(75, 0.008)
    lift, inner = 0.02 * flat[:, 1], (np.abs(flat - 0.3) < 0.15).all(1)
    for wide in (0.07, 0.15, 0.3):
        fold = np.sin(2 * np.pi * flat[:, 0] / wide)
        moves = np.stack([fold, lift, np.ones(len(flat))], 1)
        [soft] = drawn.broadened(SimpleNamespace(flat=flat, faces=faces), moves[None], 0.025)
        left = (1 + (2 * np.pi / wide * 0.025) ** 2 / 4) ** -2
        assert soft[inner, 0] == pytest.approx(left * fold[inner], abs=0.02)
        assert soft[inner, 1] == pytest.approx(lift[inner], abs=2e-4)  # a slope stays
        assert soft[:, 2] == pytest.approx(np.ones(len(flat)))


def test_a_torn_spot_takes_the_computed_places() -> None:
    flat = flat_cloth(31, 0.02)[0] - 0.3  # the panel's middle is the origin, y leads away from the camera
    seen, back, front = np.column_stack([flat, np.zeros(len(flat))]), 30, 0
    start = seen.copy()
    start[[back, front], 2] = 0.02
    share = drawn.torn(SimpleNamespace(flat=flat, seen=seen, start=start))
    assert flat[back, 1] > 0 > flat[front, 1] and share[back] == 1
    far = np.linalg.norm(flat - flat[back], axis=1) > drawn.TORN
    assert not share[far].any(), "the one in front is seen: it stays"
    assert not drawn.torn(SimpleNamespace(flat=flat, seen=seen, start=seen)).any()


def test_cloth_is_put_back_onto_the_weight() -> None:
    """Onto the nearest of its sides, however few and large they are. What lies beside the weight stays, also close under its edges."""
    half, rng = np.array([0.05, 0.04, 0.03]), np.random.default_rng(0)
    turn, quat, pos = geom.quat_to_mat([0.94, 0, 0.34, 0]), np.array([0.94, 0, 0.34, 0]), np.array([0.1, 0.2, 0.3])
    points = rng.uniform(-1.1, 1.1, (4000, 3)) * half
    depth = (half - np.abs(points)).min(1)
    put, deep = drawn.Weight(mesh.box(2 * half)).off(points @ turn.T + pos, pos, quat / np.linalg.norm(quat))
    moved, inside = np.linalg.norm((put - pos) @ turn - points, axis=1), depth > 0
    assert deep == pytest.approx(depth.max())
    assert moved[inside] == pytest.approx(depth[inside] + drawn.AIR)
    assert moved[depth < -drawn.AIR].max() < 1e-12


def test_what_the_picture_gets_of_the_pressed_cloth(scene: tuple[Assets, Rollout]) -> None:
    assets, run = scene
    made = bodies.cut(assets, run, "cushion", "stone", small.TOUCH, Numbers())
    cloth, rest = made.cloth, round(REST * small.HZ)
    pos, quat = run.at("stone", small.TOUCH - 1 / small.HZ + np.arange(-rest, 15) / small.HZ)
    pos = pos - made.origin
    pressed = small.answer(made, pos, quat, small.HZ, Numbers())[0][rest:]
    seen, deep = drawn.draw(made, pressed, pos[rest:], quat[rest:], small.HZ)
    assert seen.shape == (15, len(made.drawn), 3) and seen[0] == pytest.approx(made.drawn + made.origin, abs=1e-6)

    now, was, foot = seen[-1] - made.origin, made.drawn, pos[-1]
    now, was, computed, upper = now[cloth.vertex], was[cloth.vertex], pressed[-1], cloth.side > 0
    far, ahead = np.linalg.norm(computed[:, :2] - foot[:2], axis=1), foot[1] - computed[:, 1]
    deep_enough = np.linalg.norm(computed - pressed[0], axis=1) > 0.02
    edge = 0.03  # m, the radius of the stone
    shown = upper & deep_enough & (far > 0.035) & (far < edge + drawn.AROUND[0]) & (ahead < edge + drawn.AHEAD[0])
    assert shown.sum() > 20 and now[shown] == pytest.approx(computed[shown], abs=1e-6), "where it was computed"
    apart = upper & (far > edge + drawn.AROUND[1]) & (ahead < edge + drawn.AHEAD[0])
    assert apart.sum() > 20 and (now - was)[apart] == pytest.approx((computed - pressed[0])[apart], abs=1e-6)
    assert (now[upper & (far < 0.025), 2] < foot[2] - 0.025).all() and deep >= 0, "under the foot"
    assert now[cloth.side < 0] == pytest.approx(was[cloth.side < 0], abs=3e-4), "the sheet on the table lies still"


def test_the_cord_goes_with_the_seam_and_turns_with_it(scene: tuple[Assets, Rollout]) -> None:
    assets, run = scene
    made = bodies.cut(assets, run, "cushion", "stone", small.TOUCH, Numbers())
    skin, nodes = drawn.Skin(made), made.cloth.seen
    assert skin(np.zeros_like(nodes)) == pytest.approx(made.drawn, abs=1e-12)
    turn = geom.quat_to_mat([0.96, 0.0, 0.28, 0.0])
    off = np.linalg.norm(skin(nodes @ turn.T - nodes) - made.drawn @ turn.T, axis=1)
    assert np.delete(off, made.cloth.left).max() < 1e-12
    assert off[made.cloth.left].max() < 1e-3, "these keep their way from the plane between three nodes, unturned"
