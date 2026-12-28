"""Soft layers as the engine reckons them: every facet that is nearer than the layer is thick pushes."""

import numpy as np
import pytest

from real2sim.riders import layer

DEEP = 0.06


def _floor(cell: float) -> tuple[np.ndarray, np.ndarray]:
    line = np.arange(-0.3, 0.3 + cell / 2, cell)
    a, b = np.meshgrid(line, line, indexing="ij")
    k = np.arange(a.size).reshape(a.shape)
    faces = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
    return np.stack([a.ravel(), b.ravel(), 0 * a.ravel()], 1), faces


def test_one_facet_pushes_like_foam():
    """1 N/m at first, and without end when it is pressed through; away from its side."""
    x, faces = _floor(0.6)
    push = layer.pushes(np.array([[0.02, 0.01, 0.05], [0.0, 0.1, -0.01], [0.0, 0.0, 0.07]]), x, faces, DEEP)
    assert push[0] == pytest.approx([0, 0, 0.01 * 6 / 5])
    assert push[1] == pytest.approx([0, 0, -0.05 * 6])
    assert (push[2] == 0).all()


def test_small_facets_push_all_together():
    """Beside the one below, those around push too, less and slantwise: what is sideways cancels."""
    x, faces = _floor(0.02)
    [push] = layer.pushes(np.array([[0.01, 0.01, 0.03]]), x, faces, DEEP)
    middle = x[faces].mean(1)
    near = np.maximum(np.abs(middle[:, :2] - 0.01) - 0.01, 0)
    d = np.sqrt((near**2).sum(1) + 0.03**2)
    each = np.where(d < DEEP, (DEEP - d) * DEEP / d, 0)
    assert push == pytest.approx([0, 0, (each * 0.03 / d).sum()], abs=1e-9)
    assert push[2] > 5 * (DEEP - 0.03) * DEEP / 0.03


def test_how_much_harder_it_is_felt_does_not_depend_on_the_side():
    x, faces = _floor(0.02)
    assert layer.felt(x, faces, DEEP) == pytest.approx(layer.felt(x, faces[:, ::-1], DEEP))
    assert layer.felt(*_floor(0.6), DEEP) == pytest.approx(1.0)
    assert layer.felt(x, faces, DEEP) > layer.felt(*_floor(0.04), DEEP) > 1.5
