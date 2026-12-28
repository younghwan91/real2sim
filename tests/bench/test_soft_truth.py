"""The known answers against numbers from elsewhere: textbooks, papers, and a second way of computing them."""

import numpy as np
import pytest

from real2sim.bench.soft import foam, scenes, truth
from real2sim.bench.soft.scene import Run, volume
from real2sim.contract import geom


def foams(task: str) -> object:
    return pytest.param(
        task, marks=pytest.mark.skipif(not foam.recordings(task, "soft"), reason="the foam recordings are not here")
    )


def test_a_squeezed_block_with_the_logarithm() -> None:
    """Without a volume term nothing goes sideways, and the stress is mu (l - 1/l)."""
    stress, wide = truth.squeezed(1000, 0.0, "log", 0.4)
    assert (stress, wide) == pytest.approx((500 * (0.4 - 2.5), 1.0))
    for law in ("log", "snh", "smith", "svk"):  # all of them are Hooke's law when little happens
        assert truth.squeezed(1000, 0.3, law, 0.999)[0] == pytest.approx(-1.0, rel=0.01)


@pytest.mark.parametrize(("poisson", "gives"), [(0.0, 0.31), (0.1, 0.38), (0.3, 0.58)])
def test_the_built_in_law_gives_way(poisson: float, gives: float) -> None:
    assert truth.gives_way(1000, poisson, "snh") == pytest.approx(gives, abs=0.01)
    assert truth.gives_way(1000, poisson, "log") == 1.0


def test_beams_and_strips() -> None:
    # a stiff strip sags like a beam: w L^4 / (8 B); a limp one hangs straight down
    assert truth.hanging_strip(0.2, 0.01, 1e-2)[1] == pytest.approx(0.01 * 0.2**4 / 8e-2, rel=0.01)
    assert truth.hanging_strip(0.2, 5.0, 1e-5)[1] == pytest.approx(0.2, abs=0.012)
    assert truth.beam_sag(1.0, 0.01, 2e11, 0.3, 7800) == pytest.approx(
        3 * 7800 * 9.81 / (2 * 2e11 * 0.01**2), rel=0.001
    )


def test_a_ball_pressed_into_a_thick_layer_is_hertz() -> None:
    deep = truth.pressed_ball(0.01, 0.1, 1e4, 0.3, 10.0)
    assert deep == pytest.approx((3 * 0.1 * (1 - 0.3**2) / (4 * 1e4 * np.sqrt(0.01))) ** (2 / 3), rel=0.01)


@pytest.mark.parametrize("name", ["cube", "beam", "pillow", "plate"])
def test_the_scenes_have_sound_cells(name: str) -> None:
    soft = scenes.make(name).soft
    assert volume(soft.x, soft.cells).min() > 0
    assert soft.mass.sum() > 0


def test_a_cube_that_turns_is_not_wider_for_it() -> None:
    """Between two plates without friction nothing holds it."""
    scene, wide = scenes.make("cube"), 1.09
    degrees, squeezed = np.array([0.0, 10, 20, 30, 40]), 0.6 + 0.002 * np.arange(-2, 3)
    turns = geom.quat_to_mat(geom.rotvec_to_quat(np.radians(degrees)[:, None] * [0, 0, 1]))
    x = np.stack([scene.soft.x * [wide, wide, 1 - s] @ turn.T for s, turn in zip(squeezed, turns, strict=True)])
    seen = scenes.measure(scene, Run(np.arange(5.0), x, np.zeros((5, 2)), np.ones((5, 2)), np.zeros((5, 2))))
    assert [row["wide"] for row in seen["rows"]] == pytest.approx([wide]) and seen["turned_deg"] == pytest.approx(40)


@pytest.mark.parametrize("task", [foams("stretching"), foams("bending"), foams("shearing")])
def test_the_foam_spreads_of_the_paper(task: str) -> None:
    for material in ("soft", "hard"):
        row = foam.TABLE[task, material]
        assert foam.spread(foam.takes(task, material), task, row.frames) == pytest.approx(row.spread, abs=0.01)
