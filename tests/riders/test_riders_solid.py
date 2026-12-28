"""The kit that makes bodies."""

import numpy as np
import pytest

from real2sim.riders import solid


def volume(x, faces):
    a, b, c, d = (x[faces[:, k]] for k in range(4))
    return sum(np.einsum("ij,ij->i", p, np.cross(q, r)).sum() for p, q, r in ((a, b, c), (a, c, d))) / 6


def test_the_skin_of_a_ball_is_a_ball():
    x, faces = solid.skin(solid.ball([0.1, 0, 0], 0.05), [0, -0.1, -0.1], [0.2, 0.1, 0.1], 0.005)
    assert np.abs(np.linalg.norm(x - [0.1, 0, 0], axis=1) - 0.05).max() < 1e-4
    assert volume(x, faces) == pytest.approx(
        4 / 3 * np.pi * 0.05**3, rel=0.01
    )  # and its corners go round the right way


def test_every_edge_has_two_faces():
    spoon = solid.melt(0.02, solid.ball([0, 0, 0], 0.05), solid.bone([0, 0, 0], [0.09, 0, 0], 0.02))
    shape = solid.carve(0.01, spoon, solid.below([0, 0, -0.03], [0, 0, 1]))
    x, faces = solid.skin(shape, [-0.1] * 3, [0.15, 0.1, 0.1], 0.006)
    edges = np.sort(np.concatenate([faces[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
    assert np.abs(shape(x)).max() < 1e-3


def test_a_solid_that_does_not_fit_its_box_is_refused():
    with pytest.raises(ValueError, match="border"):
        solid.skin(solid.ball([0, 0, 0], 0.1), [-0.05] * 3, [0.05] * 3, 0.01)
