"""How sharp an edge is."""

import cv2
import numpy as np
import pytest

from real2sim.contract.look import blur
from real2sim.light.measure import apart, smear

A, B = np.array([20.0, 141.6]), np.array([580.0, 158.4])


def edge(sigma: float) -> np.ndarray:
    """A slanted step between two greys, drawn four times as fine and with some grain."""
    y, x = np.mgrid[:1200, :2400]
    fine = np.where((y - 600 > 0.03 * (x - 1200))[..., None], 0.5, 0.1) * np.ones(3)
    small = cv2.resize(blur(fine, 4 * sigma), (600, 300), interpolation=cv2.INTER_AREA)
    return small * np.random.default_rng(0).normal(1, 0.02, (300, 600, 1))


@pytest.mark.parametrize("sigma", [0.4, 1.8])
def test_the_width_of_a_slanted_edge(sigma):
    assert smear(edge(sigma), A, B) == pytest.approx(sigma, abs=0.05)


def test_no_edge_no_width():
    assert smear(np.full((300, 600, 3), 0.3), A, B) is None


@pytest.mark.parametrize("radius", [30, 33, 38])
def test_how_far_two_outlines_lie_apart(radius):
    y, x = np.mgrid[:100, :100]
    small, big = (np.hypot(x - 50, y - 50) < r for r in (30, radius))
    assert apart(small, big) == pytest.approx(radius - 30, abs=0.6)
    assert apart(small, np.zeros_like(small)) == np.inf
