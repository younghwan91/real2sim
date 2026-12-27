"""Corners that are crushed when a cover is laid smooth are let out again; nothing else of the pillow moves."""

import numpy as np
import pytest

from real2sim.softshape import cover, ears
from real2sim.softshape.crossing import crossing
from real2sim.softshape.sewn import Sewn, sewn

LINES = np.linspace(-1, 1, 41), np.linspace(-1, 1, 53)  # on which it is drawn


@pytest.fixture(scope="module")
def smoothed() -> Sewn:
    """A sewn pillow goes through itself in its corners. Laying it smooth cures that and crushes the cloth there."""
    made = cover.uncrossed(sewn((0.5, 0.64), 0.028, (20, 26), gathered=0.08, steps=600), *LINES)
    assert ears.crushed(made) == list(ears.CORNERS) and ears.shares(made).min() < 0.1
    return made


def test_crushed_corners_get_their_cloth_back(smoothed: Sewn) -> None:
    right = smoothed.vertices[:, 0].max()
    wall = np.array([right + 0.005, 0, 0]), np.array([1.0, 0, 0])  # a neighbour, 5 mm beside the pillow
    made = ears.uncrushed(smoothed, [wall], LINES)
    assert ears.crushed(made) == [] and ears.shares(made).min() > 0.7
    assert not len(crossing(made.vertices, made.faces))
    drawn = cover.hung(made, *LINES).shape
    assert not len(crossing(drawn.vertices, drawn.faces)), "nor where it is drawn finer"
    assert made.vertices[:, 0].max() < wall[0][0] + 1e-3 and made.vertices[:, 2].min() > -1e-6
    away = np.min([np.linalg.norm(made.cut - ears._tip(made, c), axis=1) for c in ears.CORNERS], 0) > 0.23
    assert np.abs(made.vertices - smoothed.vertices)[away].max() < 1e-3, "what lies farther away stays"
    assert made.volume() == pytest.approx(smoothed.volume(), rel=0.03)
    assert ears.uncrushed(made, [wall], LINES) is made, "sound corners are left alone"
