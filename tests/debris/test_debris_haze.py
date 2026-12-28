"""Smoke before a camera against what paper says."""

import numpy as np
import pytest

from real2sim.contract import Camera, Light, Structure, geom
from real2sim.debris import haze
from real2sim.debris.air import Grid

GRID = Grid(np.array([-0.5, -0.5, 0.0]), (25, 25, 25), 0.04)
HERE = np.eye(3), np.zeros(3)


@pytest.fixture(scope="module")
def eye() -> haze.Eye:
    """4 m to the right of the smoke, level with its middle."""
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]], 1), [0.0, -4.0, 0.5]
    camera = Camera(
        size=(256, 192),
        K=np.array([[600.0, 0, 128], [0, 600.0, 96], [0, 0, 1]]),
        T_world_cam=T,
        t=np.array([0.0]),
        metric=True,
        scale_anchor="known_size",
        scale_sigma=0.0,
    )
    return haze.Eye(camera, (0, 0, 256, 192))


def _lamp(place: np.ndarray, towards: np.ndarray, size: float = 0.02) -> Light:
    down = towards - place
    return Light(
        "area",
        [100.0, 50.0, 10.0],
        pos=place.tolist(),
        quat=geom.up_to(-down / np.linalg.norm(down)).tolist(),
        size=[size, size],
    )


def test_a_slab_covers_as_much_as_it_is_thick(eye):
    """1 m of 0.5 g/m3 with 2 m2/g: 1 - exp(-1) in the middle of the picture, nothing beside it."""
    smoke, light = (
        np.full(GRID.cells, 0.5, np.float32),
        np.ones((3, *GRID.cells), np.float32) * np.array([3, 2, 1], np.float32)[:, None, None, None],
    )
    out = haze.seen(eye, GRID, *HERE, smoke, light, 2.0, np.full(eye.fine, np.inf, np.float32))
    middle = out[46:50, 62:66].mean((0, 1))
    assert middle[3] == pytest.approx(1 - np.exp(-1), abs=0.02)
    assert middle[:3] == pytest.approx(np.array([3, 2, 1]) * middle[3], rel=0.03)
    assert out[2, 2].max() == 0


def test_what_stands_before_it_hides_it(eye):
    smoke, light = np.full(GRID.cells, 0.5, np.float32), np.ones((3, *GRID.cells), np.float32)
    line = np.linspace(-0.3, 0.3, 300)
    wall = lambda y: np.stack([np.repeat(line, 300), np.full(90000, y), 0.5 + np.tile(line, 300)], 1)
    before, within = (
        haze.seen(eye, GRID, *HERE, smoke, light, 2.0, eye.depth(wall(y)))[46:50, 62:66, 3].mean() for y in (-0.8, 0.0)
    )
    assert before == 0 and within == pytest.approx(1 - np.exp(-0.5), abs=0.02)


def test_a_small_lamp_far_away_lights_as_its_formula_says():
    """Radiance times its size over the way squared, times what the smoke turns through this angle. In the shadow of a sheet there is nothing."""
    smoke, solid = np.zeros(GRID.cells, np.float32), np.zeros(GRID.cells, bool)
    smoke[12, 12, 12] = 1.0
    middle = GRID.middles()[:, 12, 12, 12]
    place, eye = middle + [0, 0, 3.0], middle + [0, -4.0, 0]
    given = haze.lit(GRID, *HERE, solid, smoke, [_lamp(place, middle)], None, eye, 0.6, 0.0)[:, 12, 12, 12]
    square = (1 - 0.36) / (4 * np.pi * 1.36**1.5)
    assert given == pytest.approx(np.array([100.0, 50.0, 10.0]) * 0.02**2 / 9.0 * square, rel=0.02)
    solid[8:17, 8:17, 18] = True
    dark, dim = (
        haze.lit(GRID, *HERE, solid, smoke, [_lamp(place, middle)], None, eye, 0.6, back)[:, 12, 12, 12]
        for back in (0.0, 0.1)
    )
    assert dark.max() == 0 and dim == pytest.approx(0.1 * given, rel=0.01)


def test_what_unfolds_has_no_holes_when_it_is_open(eye):
    """A sheet that is folded to a hundredth at rest. Its samples have to be dense when it is open, too."""
    line = np.linspace(-0.4, 0.4, 5)
    a, b = np.meshgrid(line, line, indexing="ij")
    k = np.arange(25).reshape(5, 5)
    open_ = np.stack([a.ravel(), 0 * a.ravel(), 0.5 + b.ravel()], 1).astype(np.float32)
    faces = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
    folded = Structure(nodes=open_ * [0.01, 1, 0.01], shells=faces)
    spread = haze.Spread.over(folded, 0.005, np.ones(16, bool), [open_])
    places = sum(spread.shares[:, k : k + 1] * open_[spread.nodes[:, k]] for k in range(4))
    middle = eye.depth(places)[30:66, 40:88]
    assert np.isfinite(middle).all() and middle == pytest.approx(4.0, abs=1e-3)
