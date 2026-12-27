import numpy as np
from softshape_mock import camera

from real2sim.contract import mesh
from real2sim.softshape import raster


def test_a_ball_covers_what_it_must_and_lies_where_it_is():
    eye, middle, radius = camera(), np.array([0.05, 0.9, 0.12]), 0.12
    ball = mesh.sphere(radius, 3000).moved(middle)
    seen = raster.look(ball.vertices, ball.faces, eye)
    v, u = np.indices(seen.face.shape) + 0.5
    ray = np.stack([(u - 640) / 1070, (v - 360) / 1070, np.ones_like(u)], -1) @ eye.T()[:3, :3].T
    away = eye.T()[:3, 3] - middle
    b, a = ray @ away, (ray**2).sum(-1)
    inside = b**2 - a * (away @ away - radius**2)
    true = np.where(inside > 0, (-b - np.sqrt(np.maximum(inside, 0))) / a, np.inf)
    on = seen.face >= 0
    assert (on != np.isfinite(true)).sum() < 0.01 * on.sum()
    both = on & np.isfinite(true)
    assert np.median(np.abs(seen.depth[both] - true[both])) < 2e-4
    pixel, _ = eye.project(seen.places(ball.vertices, ball.faces)[on])
    assert np.abs(pixel - np.stack([u, v], -1)[on]).max() < 0.02


def test_two_sizes_in_turn_do_not_mix():
    ball, eye = mesh.sphere(0.1, 400).moved((0, 0.9, 0.1)), camera()
    first = raster.look(ball.vertices, ball.faces, eye).face
    raster.look(ball.vertices, ball.faces, eye, 0.5)
    assert np.array_equal(first, raster.look(ball.vertices, ball.faces, eye).face)
