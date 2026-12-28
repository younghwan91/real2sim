"""Where nobody has measured a wall, the picture of the room behind the table stands where one sees the table end."""

from __future__ import annotations

import numpy as np
import pytest

from real2sim.contract import Camera, mesh
from real2sim.dashboard import backdrop
from real2sim.synth.truth import Truth

THINGS = np.array([[0.05, 0.40, 0.02], [-0.10, 0.45, 0.03]])
END = np.array([[-1.0, 0.86], [1.0, 0.94]])  # m, two places on the end of the table


@pytest.fixture
def camera(truth_slide_bounce: Truth) -> Camera:
    return truth_slide_bounce.load("camera")


def _room(camera: Camera, end: np.ndarray | None) -> np.ndarray:
    """A table of planks that ends there, and a grey wall behind it."""
    width, height = camera.size
    x, y = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = backdrop._rays(camera, np.stack([x, y], -1).reshape(-1, 2))
    eye = camera.T()[:3, 3]
    down = np.minimum(rays[:, 2], -1e-6)
    places = eye[:2] - rays[:, :2] * (eye[2] / down)[:, None]
    planks = 0.9 + 0.2 * (np.floor(places[:, 1] / 0.09) % 2)
    picture = planks[:, None] * [0.35, 0.20, 0.09] * (1 + 0.1 * places[:, :1] / 0.5).clip(0.5, 1.5)
    if end is not None:
        along = end[1] - end[0]
        behind = along[0] * (places - end[0])[:, 1] - along[1] * (places - end[0])[:, 0] > 0
        picture[behind | (rays[:, 2] > -1e-6)] = [0.38, 0.37, 0.36]
    return picture.reshape(height, width, 3)


def test_it_stands_where_the_table_ends(camera: Camera) -> None:
    stands = backdrop.upright(_room(camera, END), camera, THINGS, [])
    foot = stands.vertices[:2, :2]
    along = (foot[1] - foot[0]) / np.linalg.norm(foot[1] - foot[0])
    off = np.abs((END[:, 0] - foot[0, 0]) * along[1] - (END[:, 1] - foot[0, 1]) * along[0])
    assert off.max() < 0.02, "m beside the end of the table"
    corners = np.array([[x, y] for x in (0, camera.size[0]) for y in (0, camera.size[1])], float)
    pixels, _ = camera.project(stands.vertices)
    assert (pixels.min(0) < corners.min(0) + [1, 1]).all() and pixels[:, 0].max() > camera.size[0], (
        "it fills the picture"
    )


def test_a_wall_that_somebody_measured_stays_alone(camera: Camera) -> None:
    wall = mesh.Mesh(np.array([[*end, z] for z in (0.0, 1.0) for end in END]), np.array([[0, 1, 3], [0, 3, 2]]))
    assert backdrop.upright(_room(camera, END), camera, THINGS, [wall]) is None
    farther = mesh.Mesh(wall.vertices + [0, 0.4, 0], wall.faces)
    assert backdrop.upright(_room(camera, END), camera, THINGS, [farther]) is not None, "the table ends before it"


def test_planks_are_no_end(camera: Camera) -> None:
    stands = backdrop.upright(_room(camera, None), camera, THINGS, [])
    assert stands.vertices[:, 1].mean() > THINGS[:, 1].mean() + 0.9 * backdrop.FARTHEST
