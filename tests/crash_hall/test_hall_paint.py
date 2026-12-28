"""What a pane mirrors, and what a car keeps from the floor."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Camera, Impact, Obstacle, Part, Quantity, Structure, geom
from real2sim.crash.hall import cover, paint, room, shade

WALL = Obstacle("wall", np.eye(4).tolist(), [0.5, 2.0, 1.4], 0.6)
AT = np.eye(4)
AT[:3, 3] = -0.2, 5.0, 0.0


def told() -> Impact:
    return Impact(Quantity(10.0, "m/s", 0.05, 0, 40, "measured", "a test"), AT, WALL, end_s=0.1,
                  touch_s=Quantity(0.02, "s", 0.001, 0, 1, "measured", "a test"))  # fmt: skip


def pane(lean: float, bend: float = 0.0) -> Structure:
    """One sheet of glass 2 m long and 1 m high that leans by `lean` and is bent by `bend` along its height; its faces turn either way."""
    u, v = np.meshgrid(np.linspace(-2, 0, 21), np.linspace(-0.5, 0.5, 21), indexing="ij")
    angle = lean + bend * v
    up = np.stack([np.zeros_like(u), np.sin(angle), np.cos(angle)], -1)
    nodes = np.cumsum(np.where(v[..., None] > -0.5, up * 0.05, 0), axis=1) + np.stack(
        [u, 0 * u, np.full_like(u, 0.6)], -1
    )
    k = np.arange(441).reshape(21, 21)
    shells = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
    shells[::3] = shells[::3, ::-1]
    return Structure(nodes.reshape(-1, 3).astype(np.float32), np.arange(441) + 1, shells.astype(np.int32),
                     np.zeros(400, np.int32), np.empty((0, 8), np.int32), np.empty(0, np.int32),
                     [Part(1, "pane", "glass", True, 0.004, 2500.0, None, 20.0)])  # fmt: skip


def camera(dist: float = -0.1) -> Camera:
    K = np.array([[380.0, 0, 200], [0, 380, 130], [0, 0, 1]])
    look = geom.look_at(np.array([-1, 0, 1.2]), np.array([-1.1, 5, 1.0]))
    return Camera(size=(400, 260), K=K, T_world_cam=look, t=np.arange(5) / 100, dist=np.array([dist, 0, 0, 0, 0]))


def test_a_leaning_pane_mirrors_what_hangs_above():
    lean, eye, car = 0.35, camera(), pane(0.35)
    found = paint.mirror(eye, car, told(), cover.Hull.of(car), 0.02)
    normal = np.array([0, -np.cos(lean), np.sin(lean)])
    look = found.place - eye.T()[:3, 3]
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    np.testing.assert_allclose(found.way, look - 2 * (look @ normal)[:, None] * normal, atol=1e-5)
    pixel, _ = geom.project(found.place, eye.K, eye.T(), eye.dist)
    np.testing.assert_allclose(pixel, np.stack(found.at[::-1], -1) + 0.5, atol=0.02)  # through the bent lens
    head_on = np.argmax(-(look @ normal))
    assert found.share[head_on] == pytest.approx(2 * 0.04 / 1.04, rel=0.05)


def test_only_what_is_on_the_roof_needs_room_above_it():
    """A side of a car, 1.4 m high at the roof and 0.8 m at the bonnet, with something 0.2 m high on its roof."""
    corners = [([-3, 0, 0.2], [3, 0, 0], [0, 0, 0.6]), ([-3, 0, 0.8], [2, 0, 0], [0, 0, 0.6])]
    nodes = np.concatenate([[np.add(a, np.multiply(u, b) + np.multiply(v, c)) for u in np.linspace(0, 1, 13) for v in np.linspace(0, 1, 5)]
                            for a, b, c in corners])  # fmt: skip
    k = np.arange(65).reshape(13, 5)
    shells = np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]], -1).reshape(-1, 4)
    car = Structure(nodes.astype(np.float32), np.arange(130) + 1, np.concatenate([shells, shells + 65]).astype(np.int32),
                    np.zeros(96, np.int32), np.empty((0, 8), np.int32), np.empty(0, np.int32), [Part(1, "side", "paint", True, 0.001, 7890.0, None, 20.0)])  # fmt: skip
    eye = replace(camera(0.0), K=np.array([[250.0, 0, 200], [0, 250, 130], [0, 0, 1]]))
    outline = cover.Outline.at(eye, car, told(), cover.Hull.of(car), 0.02, 0.2)
    bare = cover.Outline.at(eye, car, told(), cover.Hull.of(car), 0.02, 0.0)
    top = lambda mask: np.where(mask.any(0), mask.argmax(0), 0)
    higher = (top(bare.car) - top(outline.car)) / outline.metre
    columns = np.flatnonzero(bare.car.any(0))
    front, back = columns[-20:-8], columns[30:60]
    assert np.abs(higher[front]).max() == 0 and np.abs(higher[back] - 0.2).max() < 0.03


def test_an_open_window_does_not_show_the_hall():
    car = pane(0.0)
    middle = car.nodes[car.shells].mean(1)
    window = (np.abs(middle[:, 0] + 1) < 0.4) & (np.abs(middle[:, 2] - 1.1) < 0.2)
    open_ = replace(car, shells=car.shells[~window], shell_part=car.shell_part[~window])
    whole, seen = (
        cover.Outline.at(camera(0.0), one, told(), cover.Hull.of(one), 0.02, 0.0).car for one in (car, open_)
    )
    np.testing.assert_array_equal(seen, whole)


def test_normals_between_the_nodes_follow_the_bend():
    car, eye = pane(0.3, bend=0.4), camera()
    found = paint.mirror(eye, car, told(), cover.Hull.of(car), 0.02)
    look = found.place - eye.T()[:3, 3]
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    half = found.way - look
    lean = np.degrees(np.arctan2(half[:, 2], -half[:, 1]))
    height = found.place[:, 2]
    middle = np.abs(height - np.median(height)) < 0.3
    line = np.polyfit(height[middle], lean[middle], 1)
    assert np.abs(lean[middle] - np.polyval(line, height[middle])).max() < 0.3
    assert line[0] == pytest.approx(np.degrees(0.4) / np.cos(0.3), rel=0.12)


def test_a_box_shades_the_floor_under_it_and_not_far_away():
    lamp = room.Pane("lamp", np.array([-1.0, -1, 4]), np.array([2.0, 0, 0]), np.array([0, 2.0, 0]), np.ones((4, 4, 3)))
    assert lamp.front[2] == pytest.approx(-1)
    corners = np.array(np.meshgrid([-0.5, 0.5], [-0.5, 0.5], [0.3, 1.0])).reshape(3, -1).T
    from scipy.spatial import ConvexHull

    faces = ConvexHull(corners).simplices
    places = np.array([[0, 0, 0], [0.6, 0, 0], [3.0, 0, 0], [0, 3, 0]], float)
    shaded, free = shade.arriving([lamp], places, np.tile([0.0, 0, 1], (4, 1)), corners, faces)
    share = shaded / free
    assert share[0] == 0 and 0 < share[1] < 1
    np.testing.assert_allclose(share[2:], 1)
    # A lamp of 2 x 2 m at 4 m: light by the solid angle and both cosines
    assert free[0] == pytest.approx(4 / 16, rel=0.08)


def test_a_coarser_shape_keeps_its_size():
    x, y = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60), indexing="ij")
    vertices = np.stack([x, y, 0 * x], -1).reshape(-1, 3)
    k = np.arange(3600).reshape(60, 60)
    faces = np.concatenate(
        [np.stack([k[:-1, :-1], k[1:, :-1], k[1:, 1:]], -1), np.stack([k[:-1, :-1], k[1:, 1:], k[:-1, 1:]], -1)]
    ).reshape(-1, 3)
    few, coarse = shade.coarse(vertices, faces)
    assert len(few) < 250 and np.ptp(few[:, 0]) > 0.9
    corners = few[coarse]
    area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum() / 2
    assert area == pytest.approx(1, abs=0.15)


def test_the_outline_moves_back_with_the_car():
    car, eye, impact = pane(0.0), camera(0.0), told()
    hull = cover.Hull.of(car)
    now = cover.Outline.at(eye, car, impact, hull, 0.02, above_m=0.1)
    then = cover.Outline.at(eye, car, impact, hull, 0.0, above_m=0.1)
    moved = now.before(0.2)
    assert (moved != then.car).mean() < 0.01
    bare = cover.Outline.at(eye, car, impact, hull, 0.02, above_m=0.0)
    rows = lambda mask: np.flatnonzero(mask.any(1)).min()
    assert rows(bare.car) - rows(now.car) == pytest.approx(0.1 * now.metre, abs=2)
    assert replace(now, tail_end=0).tail().sum() < now.tail().sum() < now.car.sum()
