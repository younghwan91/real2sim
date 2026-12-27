import numpy as np
import pytest

from real2sim.softshape.sewn import Cushion, edges, panels, sewn

SIZE = (0.50, 0.65)


@pytest.fixture(scope="module")
def pillow():
    return sewn(SIZE, 0.034, (16, 20))


def test_the_slope_is_that_of_the_energy():
    rng = np.random.default_rng(0)
    shape = panels(SIZE, np.linspace(-1, 1, 8), np.linspace(-1, 1, 10), gathered=0.1)
    x = shape.vertices + rng.normal(0, 0.01, shape.vertices.shape) + [0, 0, 0.02]
    x[:, 2] += 0.05 * shape.flat[:, 0]
    energy, way = Cushion(shape, 0.02), rng.normal(0, 1, x.shape)
    step = 1e-7 * way
    assert (energy(x)[1] * way).sum() == pytest.approx((energy(x + step)[0] - energy(x - step)[0]) / 2e-7, rel=1e-5)


def test_cloth_does_not_stretch_and_lies_on_the_table(pillow):
    stretch = pillow.stretch()[:, 0]
    assert np.quantile(stretch, 0.95) < 0.015
    assert pillow.vertices[:, 2].min() >= 0
    assert 0.85 * 0.034 < pillow.volume() < 0.034  # the cloth presses the filling a little smaller


def test_it_has_four_corners_and_sides_drawn_in(pillow):
    x, t = pillow.vertices, pillow.table(1)
    corners = x[[t[0, 0], t[-1, 0], t[-1, -1], t[0, -1]]]
    middles = x[[t[0, t.shape[1] // 2], t[-1, t.shape[1] // 2]]]
    assert np.abs(corners[:, 0]).min() > np.abs(middles[:, 0]).max() + 0.01
    top = x[:, 2].max()
    assert ((x[pillow.seam, 2] > 0.25 * top) & (x[pillow.seam, 2] < 0.65 * top)).all()


def test_a_gathered_seam_is_shorter_than_the_cloth():
    plain, short = (panels(SIZE, np.linspace(-1, 1, 5), np.linspace(-1, 1, 5), g) for g in (0.0, 0.1))
    (lines, rest), (_, sewn_rest) = edges(plain), edges(short)
    on_seam = np.isin(lines, plain.seam).all(1) & (rest < 0.2)
    ratio = sewn_rest / rest
    assert set(np.round(ratio, 6)) == {0.9, 1.0}
    assert (ratio[on_seam] == pytest.approx(0.9)) and np.isclose(rest[ratio < 0.95].sum(), 2 * sum(SIZE))
