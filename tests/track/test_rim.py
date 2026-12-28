"""The outline of a closed mesh against what geometry says of a ball, and against a picture drawn triangle by triangle."""

import cv2
import numpy as np
import pytest
from drawn_weight import BALL, camera, weight

from real2sim.contract import geom, mesh
from real2sim.register.fit import box
from real2sim.track.rim import Block, Form, form_of, rim, through

EYE = camera(1)
POSE = np.array([-0.05, 0.95, 0.25]), geom.rotvec_to_quat(np.radians([4.0, -5.0, 20.0]))


@pytest.fixture(scope="module")
def form() -> Form:
    return form_of(weight())


def test_a_ball_shows_the_circle_of_rays_that_touch_it():
    seen = rim(form_of(mesh.sphere(BALL, 6000)), EYE, *POSE)
    rays = (
        np.c_[(seen.lines.pixel - EYE.K[:2, 2]) / EYE.K[[0, 1], [0, 1]], np.ones(len(seen.lines))] @ EYE.T(0)[:3, :3].T
    )
    to = POSE[0] - EYE.T(0)[:3, 3]
    beside = np.linalg.norm(np.cross(rays, to), axis=1) / np.linalg.norm(rays, axis=1)  # m from the ball's middle
    off = (beside - BALL) * EYE.K[0, 0] / np.linalg.norm(to)
    assert len(seen.lines) > 80 and np.abs(off).max() < 0.05
    assert (np.sum((seen.lines.pixel - EYE.project(POSE[0][None])[0]) * seen.lines.normal, 1) > 0).all()


def test_the_outline_of_a_ball_bends_like_a_circle():
    lines = rim(form_of(mesh.sphere(BALL, 6000)), EYE, *POSE).lines
    radius = np.linalg.norm(lines.pixel - EYE.project(POSE[0][None])[0], axis=1).mean()
    assert np.median(lines.bend) == pytest.approx(1 / radius, rel=0.05) and (lines.bend > 0).all()


def test_the_outline_of_a_box_bends_at_its_corners_alone():
    lines = Block(box([0.08, 0.06, 0.05], 0.01)).lines(EYE, POSE[0], geom.rotvec_to_quat([0, 0, 0.5]))
    corner = np.isinf(lines.bend)
    assert corner.any() and not corner[lines.crease].any() and (lines.bend[~corner] == 0).all()


def test_layers_and_holes_are_those_of_the_drawn_triangles(form):
    seen = rim(form, EYE, *POSE)
    world = form.vertices @ geom.quat_to_mat(POSE[1]).T + POSE[0]
    pixel, drawn = EYE.project(world)[0] * 8, np.zeros((EYE.size[1] * 8, EYE.size[0] * 8), np.uint8)
    for face in form.faces:
        cv2.fillConvexPoly(drawn, np.round(pixel[face] - 0.5).astype(np.int32), 1)
    truth = drawn[4::8, 4::8] > 0
    covers = seen.covers(EYE.size)
    assert (covers != truth).sum() < 0.01 * truth.sum()
    hole = np.floor(EYE.project((POSE[0] + geom.quat_to_mat(POSE[1]) @ [0, 0, 0.1])[None])[0][0]).astype(int)
    assert not covers[hole[1], hole[0]]
    # The outline goes along both sides of the hole and never through the thing, though ball and ring run into each other.
    inner, outer = (np.floor(seen.lines.pixel + s * 2.5 * seen.lines.normal).astype(int) for s in (-1, 1))
    assert truth[inner[:, 1], inner[:, 0]].mean() > 0.98
    assert truth[outer[:, 1], outer[:, 0]].mean() < 0.03  # in the corners between ball and ring, 2.5 px is far


def test_the_near_rim_of_a_lid_shows_inside_the_outline():
    radius, high = 0.04, 0.09
    can = form_of(mesh.cylinder(radius, high), sharp=True)
    pos, quat = np.array([0.02, 0.6, high / 2]), geom.rotvec_to_quat([0, 0, 0.3])
    lines = can.lines(EYE, pos, quat)
    lid = lines[lines.crease]
    assert len(lid) > 20 and len(lines) - len(lid) == len(rim(can, EYE, pos, quat).lines)
    assert np.hypot(*lid.local[:, :2].T) == pytest.approx(radius, rel=2e-3) and lid.local[:, 2] == pytest.approx(
        high / 2
    )
    to_camera = EYE.T(0)[:3, 3] - (lid.local @ geom.quat_to_mat(quat).T + pos)
    side = lid.local[:, :2] @ geom.quat_to_mat(quat)[:2, :2].T
    assert ((side * to_camera[:, :2]).sum(1) > 0).all(), "of the far half the outline is all there is"
    assert np.linalg.norm(np.diff(lid.pixel, axis=0), axis=1).max() < 2.5, "one place after the other"
    assert (lid.room < 40).all()


def test_what_is_outside_the_picture_has_no_outline(form):
    half = rim(form, EYE, POSE[0] + [0, 0, 0.12], POSE[1])
    assert len(half.lines) and half.lines.pixel[:, 1].min() > 2
    assert not len(rim(form, EYE, POSE[0] * [1, -1, 1], POSE[1]).lines)  # behind the camera


def test_a_pixel_shows_the_place_it_was_drawn_from(form):
    R, eye = geom.quat_to_mat(POSE[1]), EYE.T(0)[:3, 3]
    middle = form.vertices[form.faces].mean(1)
    toward = (eye - POSE[0]) @ R - middle
    facing = np.flatnonzero((toward * form.normals).sum(1) > 0.3 * np.linalg.norm(toward, axis=1))[::97]
    world = middle[facing] @ R.T + POSE[0]
    found = through(form, EYE, *POSE, EYE.project(world)[0])
    far = lambda x: np.linalg.norm(x - eye, axis=1)
    hidden = far(found @ R.T + POSE[0]) < far(world) - 1e-6  # something nearer is shown there
    assert (~hidden).sum() > 30 and np.abs(found - middle[facing])[~hidden].max() < 1e-6
    assert np.isnan(through(form, EYE, *POSE, np.array([[5.0, 200.0]]))).all()
