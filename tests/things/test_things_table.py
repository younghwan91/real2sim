"""Where the table ends, in drawn clips: 0.15 m before a wall. And what the plate makes of it behind a cup that stands before that line."""

import dataclasses

import numpy as np
import pytest

from real2sim.contract import geom, mesh
from real2sim.plate.background import background
from real2sim.plate.table import table_of, top_of
from real2sim.things.table import far_end, top

GAP = 0.15  # m


@pytest.fixture(scope="module")
def rolled(synth):
    """A ball rolls into a cup. The cup goes on a little and stands before the end of the table all the time."""
    return synth("roll_into", size=(640, 360), views=(), sun=(298, 18))


def _end(truth) -> np.ndarray:
    """(2, 2) px, where the true end of the table leaves the picture at the left and at the right."""
    camera, assets = truth.load("camera"), truth.load("assets")
    wall = mesh.read_obj(assets.visual_path("wall")).vertices
    left, right = (min((v for v in wall if v[0] * side > 0), key=lambda v: v[1])[:2] for side in (-1, 1))
    along = (right - left) / np.linalg.norm(right - left)
    foot = np.array([left, right]) + GAP * np.array([along[1], -along[0]])
    pixel = camera.project(np.c_[np.linspace(foot[0], foot[1], 9)[3:6], np.zeros(3)])[0]
    line = np.polyfit(*pixel.T, 1)
    return np.array([[x, np.polyval(line, x)] for x in (0, camera.size[0])])


def _without_the_wall(truth, still):
    """The camera, and the assets as somebody has them who knows nothing of a wall."""
    clip, masks, camera, assets, poses = (truth.load(name) for name in ("clip", "masks", "camera", "assets", "poses"))
    places = np.array([poses.pos[i][still[0]] for i in poses.pos])
    support = top(clip, masks, camera, [still], places)
    items = [a for a in assets.items if a.role != "background"]
    return camera, dataclasses.replace(assets, items=items, support=support), poses


def test_the_table_ends_where_one_sees_it_end(rolled):
    camera, assets, _ = _without_the_wall(rolled, (71, 72))
    corners = np.array(assets.support)
    seen = camera.project(np.c_[corners[:2], np.zeros(2)])[0]
    line = np.polyfit(*seen.T, 1)
    assert [np.polyval(line, x) for x in (0, 640)] == pytest.approx(_end(rolled)[:, 1], abs=0.5)
    after = np.roll(corners, -1, 0) - corners
    assert (np.cross(np.c_[after, np.zeros(4)], np.c_[np.roll(after, -1, 0), np.zeros(4)])[:, 2] > 0).all()


def test_all_that_is_seen_of_the_table_lies_on_it_and_all_of_it_in_front_of_the_camera(rolled):
    """The drawing lays the photograph on the table from the camera. A corner behind that turns the photograph inside out, and no lamp fits it."""
    camera, assets, _ = _without_the_wall(rolled, (71, 72))
    assert camera.project(np.c_[np.array(assets.support), np.zeros(4)])[1].min() > 0.05
    y, x = np.mgrid[:360, :640] + 0.5
    assert top_of(camera, assets)[y - np.interp(x, *_end(rolled).T) > 1].all()


def test_from_plank_to_plank_no_table_ends(rolled):
    """The lower part of the picture shows nothing but wood, and the things on it."""
    light = geom.srgb_to_linear(rolled.load("clip").read(71, 72)[0] / 255)[120:].astype(np.float32)
    assert far_end(light, np.zeros(light.shape[:2], bool), 240.0) is None


def test_behind_a_cup_the_wall_ends_and_the_table_begins(rolled):
    """With all of the picture taken for table, the light of the wall was carried on into it: 29 levels off within 12 px of its end, up to 109 in one
    place, and 12 on average. Now it is 6, 41 and 7."""
    camera, assets, poses = _without_the_wall(rolled, (71, 72))
    table = table_of(camera, assets, poses)
    y, x = np.mgrid[:360, :640] + 0.5
    down = y - np.interp(x, *_end(rolled).T)
    assert not table[down < -1].any() and table[(down > 1) & (down < 5)].mean() > 0.95
    clip, true = rolled.load("clip"), rolled.load("appearance")
    made = background(clip.read(), rolled.load("masks"), 60, 25, table)
    off = 255 * np.abs(true.camera.encode(made.light) - true.camera.to_display(true.plate)).mean(-1)
    hole = made.count == 0
    assert off[hole].mean() < 8 and off[hole & (np.abs(down) < 12)].mean() < 7 and off[hole].max() < 50
