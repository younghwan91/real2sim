"""Smoke before a camera against what paper says."""

import math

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
    out = haze.seen(eye, GRID, *HERE, smoke, light, 2.0, np.full((192, 256), np.inf, np.float32))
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


def test_an_outline_covers_the_share_of_a_place_that_it_takes(eye):
    """A sheet before the smoke whose edge crosses the picture aslant: where it cuts a place of the haze, some of the smoke is seen beside it."""
    smoke, light = np.full(GRID.cells, 0.5, np.float32), np.ones((3, *GRID.cells), np.float32)
    line = np.arange(-0.3, 0.3, 0.002)
    x, z = (its.ravel() for its in np.meshgrid(line, line))
    left = x < 0.2 * z
    sheet = np.stack([x, np.full(len(x), -0.8), 0.5 + z], 1)[left]
    free, behind = (
        haze.seen(eye, GRID, *HERE, smoke, light, 2.0, depth)[..., 3]
        for depth in (eye.depth(sheet[:0]), eye.depth(sheet))
    )
    rows, columns = slice(30, 66), slice(50, 78)
    v, u = np.indices((192, 256)) + 0.5
    shown = (u - 128 > -0.2 * (v - 96)).astype(float).reshape(96, 2, 128, 2).mean((1, 3))[rows, columns]
    given = (behind / np.maximum(free, 1e-6))[rows, columns]
    cut = (shown > 0) & (shown < 1)
    assert cut.sum() > 15 and np.abs(given - shown)[cut].mean() < 0.15
    wrong = 2 * (given - shown).sum(1)  # pixels by which the edge lies wrong in each row
    assert np.abs(wrong).max() < 1.01 and wrong.std() < 0.5


def test_an_outline_is_as_soft_as_the_lens_makes_it(eye):
    """An upright edge between two pixels. The lens spreads it by 2 of them: beside it by 4, 97.7 % are there, and as much is missing on the other side."""
    smoke, light = np.full(GRID.cells, 0.5, np.float32), np.ones((3, *GRID.cells), np.float32)
    line = np.arange(-0.3, 0.3, 0.002)
    x, z = (its.ravel() for its in np.meshgrid(line, line))
    sheet = np.stack([x, np.full(len(x), -0.8), 0.5 + z], 1)[x < -1e-4]
    free, behind = (
        haze.seen(eye, GRID, *HERE, smoke, light, 2.0, depth, 2.0)[46:50, :, 3].mean(0)
        for depth in (eye.depth(sheet[:0]), eye.depth(sheet))
    )
    share = behind[60:68] / free[60:68]  # the edge lies between 63 and 64, and each of these is two pixels wide
    ramp = np.array([norm_cdf(x / 2.0) for x in (np.arange(-4, 4) + 0.5) * 2])
    assert share == pytest.approx(ramp, abs=0.05)


def norm_cdf(x: float) -> float:
    return (1 + math.erf(x / math.sqrt(2))) / 2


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


def test_no_light_slips_through_a_thin_wall():
    smoke, solid = np.zeros(GRID.cells, np.float32), np.zeros(GRID.cells, bool)
    smoke[:, :, :12], solid[:, :, 18] = 1.0, True
    lamp = _lamp(np.array([0.1, -0.2, 3.0]), np.zeros(3), 0.5)
    given = haze.lit(GRID, *HERE, solid, smoke, [lamp], None, np.array([0, -4.0, 0.5]), 0.6, 0.0)
    assert given[:, :, :, :12].max() == 0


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
    middle = eye.depth(places)[60:132, 80:176]
    assert np.isfinite(middle).all() and middle == pytest.approx(4.0, abs=1e-3)
