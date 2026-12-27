"""Lamps, paints and gloss found together, from a start that is wrong in all of them."""

import numpy as np
import pytest
from room import DISTANCE, PAINTS, SIZE, TARGET, WALL_LIGHT, Room, table_points

from real2sim.contract import CameraProfile, Light, Refused, geom
from real2sim.contract.look import Layers
from real2sim.light import rays, solve
from real2sim.light.fit import _place

WOOD, GLOSS, SHEEN = np.array([0.4, 0.2, 0.08]), 1.3, 0.7
CAMERA = CameraProfile(colors=geom.P3_TO_SRGB)  # the red and the blue block get a channel below 0


def face_points(room: Room, picture: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points on the sides of the blocks that a camera in front of them sees, their normals and whose they are."""
    points, normals, owner = [], [], []
    for number, body in enumerate(room.things[picture]):
        for normal, offset in zip(body.normals, body.offsets):
            if normal[1] > 0.1 or normal[2] < -0.1:
                continue
            on_plane = body.middle + (offset - normal @ body.middle) * normal
            helper = np.cross(normal, [0.3, 0.5, 0.8])
            along = helper / np.linalg.norm(helper) * min(SIZE) / 3
            points += [on_plane + 1e-4 * normal + step * along for step in (0, 1, -1)]
            normals += [normal] * 3
            owner += [number] * 3
    return np.array(points), np.array(normals), np.array(owner)


def under_the_lying(room: Room, count: int, rng: np.random.Generator) -> np.ndarray:
    """(P, 3) places on the table that only the picture with the standing blocks shows."""
    points = np.column_stack(
        [rng.uniform(-0.2, 0.2, 9 * count), rng.uniform(0.385, 0.415, 9 * count), np.zeros(9 * count)]
    )
    under = [((points + [0, 0, 1e-3]) @ b.normals.T <= b.offsets).all(1) for b in (*room.things[1], *room.things[0])]
    return points[np.any(under[:3], 0) & ~np.any(under[3:], 0)][:count]


@pytest.fixture(scope="module")
def solved():
    room, rng = Room(), np.random.default_rng(1)
    pictures = [*room.pictures, room.scenery]  # standing, lying, nobody there
    places = np.array([_place(x, TARGET) for x in room.lamps])
    wrong = places + np.radians([[7, -5, 2, 1], [-6, 5, -1, 1]])
    lights = [Light("world", [1.0] * 3), *(rays.lamp(p, TARGET, DISTANCE) for p in wrong)]
    base = PAINTS * [1.4, 0.8, 1.1]

    def cells(view, points, normals, owner, paint, base, gloss) -> solve.Cells:
        real, light, mirrored = np.zeros((len(points), 3)), np.zeros((len(points), 4, 3)), np.zeros((len(points), 4, 3))
        mirrored[:, -1] = 0.08 * WALL_LIGHT * (0.5 + points[:, 1:2])
        for number in np.unique(view):
            here, bodies = view == number, pictures[number]
            at = points[here], normals[here]
            sky = rays.from_sky(*at, bodies, 64)[:, None] * np.ones(3)
            wall = rays.from_lamp(*at, room.wall, bodies, 64)[:, None] * WALL_LIGHT
            lamps = [rays.from_lamp(*at, x, bodies, 64)[:, None] * np.ones(3) for x in lights[1:]]
            light[here] = np.stack([sky, *lamps, wall], 1) * base[here, None]
            real[here] = paint[here] * room.light(*at, bodies, 64)
        real = CAMERA.to_linear(CAMERA.to_display(real + gloss * mirrored[:, -1]))  # as much of it as a file keeps
        return solve.Cells(view, points, normals, owner, real, light, mirrored)

    table = np.concatenate([table_points(220, room.pictures, rng), under_the_lying(room, 40, rng)])
    grain, nobody = WOOD * rng.uniform(0.8, 1.2, (len(table), 1)), np.full(len(table), rays.SUPPORT)
    up, one = np.tile([0.0, 0.0, 1.0], (len(table), 1)), np.ones((len(table), 3))
    tables = [cells(np.where(np.arange(len(table)) < 220, *views), table, up, nobody, grain, one, GLOSS)
              for views in ((0, 0), (1, 2))]  # fmt: skip
    points, normals, owner = (np.concatenate(x) for x in zip(face_points(room, 0), face_points(room, 1)))
    view = np.repeat([0, 1], [len(face_points(room, n)[0]) for n in (0, 1)])
    faces = cells(view, points, normals, owner, PAINTS[owner], base[owner], SHEEN)
    start = solve.Look(wrong, np.array([[0.2] * 3, [25.0] * 3, [20.0] * 3, [1.0] * 3]), np.ones((3, 3)), 1.0, 1.0)
    problem = solve._Problem(tables, faces, pictures, lights, base, start, TARGET, DISTANCE, CAMERA)
    found, errors = solve.solve(tables, faces, pictures, lights, base, start, TARGET, DISTANCE, CAMERA)
    return room, places, base, found, errors, solve.relit(lights, found, TARGET, DISTANCE), problem


def test_the_pictures_are_explained(solved):
    errors = solved[4]
    assert max(errors["ratio_error"]) < 0.02 and max(errors["face_error_levels"]) < 2


def test_the_lamps_are_where_they_were_and_as_strong(solved):
    room, places, _, found, _, lights, _ = solved
    np.testing.assert_allclose(np.degrees(found.places[:, :2]), np.degrees(places[:, :2]), atol=3)
    point, up = TARGET[None], np.array([[0.0, 0.0, 1.0]])
    for true, light in zip(room.lamps, lights[1:]):
        powers = [rays.from_lamp(point, up, x, [], 200)[0] * np.mean(x.radiance) for x in (true, light)]
        assert powers[1] == pytest.approx(powers[0], rel=0.1)


def test_paint_and_gloss_are_told_apart(solved):
    _, _, base, found, _, _, _ = solved
    np.testing.assert_allclose(base * found.paint, PAINTS, rtol=0.1, atol=0.01)
    assert found.gloss == pytest.approx(GLOSS, rel=0.15)


def test_the_slopes_are_those_of_the_errors(solved):
    """For everything but the places of the lamps, whose slopes are differences anyway."""
    problem = solved[-1]
    x, _, _ = problem.start(move=False)
    slopes = problem.slopes(x)
    for column in range(0, len(x), 3):
        step = np.zeros(len(x))
        step[column] = 1e-4 * max(1, abs(x[column]))
        measured = (problem.errors(x + step) - problem.errors(x - step)) / (2 * step[column])
        away = np.abs(measured - slopes[:, column])
        assert np.percentile(away, 98) < 0.02 * np.abs(measured).max() + 1e-6


def test_a_thing_without_a_flat_side_is_refused():
    """Its normal turns from pixel to pixel, so no cell shows one light on one paint."""
    size, grey = (64, 64), np.full((64, 64, 3), 0.5)
    turn = 0.1 * np.arange(64) * np.ones(size)
    bent = np.stack([np.sin(turn), np.zeros(size), np.cos(turn)], -1)
    on = np.arange(64)[:, None] * np.ones(64) < 32
    seen = rays.Seen(
        ["strip"], np.where(on, 0, rays.SUPPORT), np.where(on[..., None], bent, [0, 0, 1.0]), np.zeros((*size, 3))
    )
    drawn = [Layers(color=grey, alpha=np.ones(size), lit=grey, open=grey, gloss0=grey, gloss1=grey)]
    view = solve.View(grey, seen, {}, drawn, drawn, np.ones(size, bool))
    with pytest.raises(Refused, match="no_flat_side"):
        solve.table_and_faces([view] * 3, np.array([0]))
