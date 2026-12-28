"""Belts over a barrel."""

import numpy as np

from real2sim.riders import belt
from real2sim.riders.solid import bone

BARREL = bone([0, -0.5, 0], [0, 0.5, 0], 0.15)


def test_a_string_over_a_barrel_is_the_shortest_way():
    line = belt.taut(BARREL, [[-0.4, 0, 0], [0, 0, 0.3], [0.4, 0, 0]], 0.002, 90)
    reach, radius = 0.4, 0.152
    straight, bent = np.sqrt(reach**2 - radius**2), radius * (np.pi - 2 * np.arccos(radius / reach))
    assert abs(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() - (2 * straight + bent)) < 0.004
    assert BARREL(line).min() > 0.0015


def test_the_band_lies_flat_and_does_not_twist():
    line = belt.taut(BARREL, [[-0.4, -0.05, 0], [0, 0, 0.3], [0.4, 0.05, 0]], 0.002, 90)
    x, faces = belt.band(BARREL, line, 4, 0.002)
    rows = x.reshape(-1, 5, 3)
    width = np.linalg.norm(rows[:, -1] - rows[:, 0], axis=1)
    assert np.allclose(width, belt.WIDTH, atol=0.001) and BARREL(x).min() > 0.0015
    side = (rows[:, -1] - rows[:, 0]) / width[:, None]
    assert (np.einsum("ij,ij->i", side[1:], side[:-1]) > 0.98).all()
    assert faces.max() == len(x) - 1


def test_a_strip_leaves_a_piece_at_its_ring_to_the_reel():
    line = belt.taut(BARREL, [[-0.4, 0, 0], [0, 0, 0.3], [0.4, 0, 0]], 0.002, 90)
    strip = belt.strip(BARREL, line, 0.002, free=0.06)
    whole = belt.strip(BARREL, line, 0.002)
    assert len(whole.x) == 5 * 90 and len(strip.x) < len(whole.x) and np.array_equal(strip.line, line)
    assert np.linalg.norm(strip.x[:5].mean(0) - line[0]) > 0.06
    turned = strip.moved(np.array([[0, -1, 0, 5.0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    assert np.allclose(turned.x[:, 0], 5 - strip.x[:, 1]) and np.allclose(turned.line[:, 1], line[:, 0])
