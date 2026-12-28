"""The other half of the hall: a camera from known points, and its picture turned round."""

import numpy as np
import pytest

from real2sim.contract import Camera, Refused, geom
from real2sim.crash.hall import facing, room

T = np.eye(4)
T[:3, 3] = 1.6, 6.0, 0.0
HALL, H = room.read("mga"), room.frame(T)


def camera(eye, target, focal, size, k1, aspect=1.0) -> Camera:
    """`eye` and `target` in the hall's numbers."""
    K = np.array([[focal / aspect, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1.0]])
    look = geom.look_at(geom.transform(H, np.array(eye)), geom.transform(H, np.array(target)))
    return Camera(size=size, K=K, T_world_cam=look, t=np.zeros(1), dist=np.array([k1, 0, 0, 0, 0]))


MAIN = camera((1.6, 6.05, 1.5), (1.4, 0, 0.95), 465, (384, 256), -0.085)
OTHER = camera((2.8, -8.1, 1.7), (2.0, 0, 0.6), 1010, (720, 480), -0.09, 10 / 11)


def points() -> np.ndarray:
    """In the hall's numbers: the plywood's corners, where the seams meet the edge of the glass, and places on the far edge."""
    wall, floor = HALL["wall"], HALL["floor"]
    corners = [(0, y, z) for y in (-wall["width"] / 2, wall["width"] / 2) for z in (wall["bottom"], wall["top"])]
    far = [(x, y, 0) for y in (floor["glass"][1], floor["steel"][1]) for x in (1.0, 2.7, 4.4)]
    return np.array(corners + [(x, floor["glass"][0], 0) for x in floor["seams"]] + far, float)


def test_a_camera_comes_back_from_the_points_it_shows():
    given = points()
    pixels, _ = OTHER.project(geom.transform(H, given))
    pixels += np.random.default_rng(1).normal(0, 0.4, pixels.shape)
    given[-6:, 0] = np.nan  # they lie on a line, nobody knows where
    found, miss = facing.from_points(OTHER.size, pixels, given, H, 10 / 11)
    assert miss < 1
    np.testing.assert_allclose(found.T()[:3, 3], OTHER.T()[:3, 3], atol=0.25)
    np.testing.assert_allclose(found.K[0, 0] / found.K[1, 1], 1.1)
    asked = geom.transform(H, np.array([[1.5, 2.2, 0.0], [3, 1.1, 0], [0, 0, 0.8], [2, 4.8, 2.6]]))
    np.testing.assert_allclose(found.project(asked)[0], OTHER.project(asked)[0], atol=3)


def test_points_that_do_not_belong_together_are_refused():
    pixels, _ = OTHER.project(geom.transform(H, points()))
    with pytest.raises(Refused, match="no_camera"):
        facing.from_points(OTHER.size, pixels[::-1].copy(), points(), H, 10 / 11)


def drawn(camera: Camera, side: int) -> np.ndarray:
    """A symmetric hall by formula, for a camera that looks at the half of this sign: a pattern on the floor, one on the curtain, and
    the box with its lamps."""
    floor, box = HALL["floor"], HALL["box"]
    front = (1, side * box["y"][0], {0: tuple(box["x"]), 2: (0, box["height"])})
    x, y, z, plane = np.moveaxis(facing.places(camera, H, [(2, 0.0, {}), (1, side * 6.07, {}), front]), -1, 0)
    ground = 0.4 + 0.2 * np.sin(2 * x) * np.cos(1.5 * np.abs(y)) - 0.3 * (np.abs(y) < floor["glass"][1])
    curtain = 0.1 + 0.05 * np.sin(3 * x) * np.cos(2 * z)
    return np.select([plane == 1, plane == 2, plane == 3], [ground, curtain, 2 + x], 0)[..., None].repeat(3, -1)


def test_the_other_half_turned_round_is_what_the_main_camera_would_see():
    made = facing.turned(MAIN, OTHER, drawn(OTHER, 1), HALL, H)
    true, known = drawn(MAIN, -1), np.isfinite(made).all(-1)
    assert known.mean() > 0.5
    off = np.abs(made - true)[known].max(-1)
    assert np.median(off) < 0.01 and np.quantile(off, 0.95) < 0.05
