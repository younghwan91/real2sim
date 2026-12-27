"""The lamps found from the shadows on the table alone."""

import numpy as np
import pytest
from room import DISTANCE, EYE, TARGET, Room, table_points

from real2sim.contract import Refused
from real2sim.light import rays
from real2sim.light.search import search


def _angle(a, b) -> float:
    ways = [np.asarray(x.pos) - TARGET for x in (a, b)]
    return float(np.degrees(np.arccos(ways[0] @ ways[1] / np.prod([np.linalg.norm(w) for w in ways]))))


@pytest.fixture(scope="module")
def found():
    room, rng = Room(), np.random.default_rng(0)
    points = table_points(400, room.pictures, rng)
    up = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    wood = np.array([0.4, 0.2, 0.08]) * rng.uniform(0.7, 1.3, (len(points), 1))
    mirrored = np.full((len(points), 3), 0.04)
    real = [
        (wood * room.light(points, up, b) + mirrored) * rng.normal(1, 0.01, (len(points), 3)) for b in room.pictures
    ]
    lights, notes = search(points, *real, mirrored, EYE, room.things, room.scenery, [room.wall], TARGET, DISTANCE)
    return room, lights, notes


def test_both_lamps_are_found_where_they_stand(found):
    room, lights, _ = found
    lamps = [x for x in lights if x.kind == "area"]
    for truth in room.lamps:
        nearest = min(lamps, key=lambda x: _angle(x, truth))
        assert _angle(nearest, truth) < 4


def test_what_the_lamps_do_explains_the_picture(found):
    _, _, notes = found
    assert max(notes["ratio_error"]) < 0.03


def test_the_solid_of_a_wall_does_not_keep_the_light_of_the_wall_in(found):
    room, _, _ = found
    points = np.array([[0.0, 0.5, 0.0], [0.3, 0.3, 0.0]])
    light = rays.from_lamp(points, np.tile([0.0, 0.0, 1.0], (2, 1)), room.wall, room.scenery, 64)
    assert (light > 0.05).all()


def test_two_pictures_of_the_same_scene_tell_no_lamp():
    room, rng = Room(), np.random.default_rng(0)
    points = table_points(400, room.pictures, rng)
    light = room.light(points, np.tile([0.0, 0.0, 1.0], (len(points), 1)), room.pictures[0], 12)
    real = [light * rng.normal(1, 0.01, (len(points), 3)) for _ in range(2)]
    things = [room.things[0]] * 2
    with pytest.raises(Refused, match="nothing_moved"):
        search(points, *real, 0 * light, EYE, things, room.scenery, [room.wall], TARGET, DISTANCE)
