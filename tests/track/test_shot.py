"""One frame at a time against the synthetic truth, in a small picture with blur, rolling shutter and noise. It has about 1 px
per mm, so the limits are three times as wide as in the clips we care about."""

from itertools import pairwise

import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.track import film
from real2sim.track.chain import Belief, Motion, certain, expect, moved
from real2sim.track.series import Start, fit
from real2sim.track.shot import Shutter, order, separation
from real2sim.track.solve import scene_of

TRUE = Shutter(0.015, 0.030)


@pytest.fixture(scope="module")
def scene(truth_domino):
    return scene_of(*(truth_domino.load(k) for k in ("clip", "masks", "camera", "assets")))


@pytest.fixture(scope="module")
def truth(truth_domino, scene):
    poses = truth_domino.load("poses")
    return {i: (poses.pos[i], poses.quat[i]) for i in scene.forms}


def _off(scene, pose, true) -> tuple[float, float, float]:
    """mm across the ray, mm along it, degrees; a box looks the same after some half turns."""
    ray = true[0] - scene.camera.T(0)[:3, 3]
    ray, d = ray / np.linalg.norm(ray), pose[0] - true[0]
    return 1e3 * np.linalg.norm(d - d @ ray * ray), 1e3 * abs(d @ ray), np.degrees(geom.quat_angle(pose[1], true[1]))


def test_levers_say_how_lines_move(scene, truth):
    form, pose = scene.forms["pink"], (truth["pink"][0][0], truth["pink"][1][0])
    still = Motion()
    seen = film.sight(form, scene.camera, *still.at(pose, np.zeros(1)))
    lever, pixel = film.levers(seen, scene.camera, pose[0][None])
    lines = np.flatnonzero(seen.outline[0] | seen.crease[0])
    ray = (pixel - scene.camera.K[:2, 2]) / np.diag(scene.camera.K)[:2]
    for k in range(6):
        delta = np.zeros(6)
        delta[k] = 1e-5
        after = film.sight(form, scene.camera, *still.at(moved(pose, delta), np.zeros(1)))
        for e in lines:
            line = after.plane[0, e]
            shift = -(ray[e] @ line[:2] + line[2]) / 1e-5
            np.testing.assert_allclose(lever[e, :, k], shift, atol=0.02 * max(1.0, np.abs(lever[e, :, k]).max()))


def test_order_puts_the_nearer_block_first(scene, truth):
    poses = {i: (p[0], q[0]) for i, (p, q) in truth.items()}
    eye = scene.camera.T(0)[:3, 3]
    front = order(scene.forms, poses, scene.camera)
    for a, b in pairwise(front):
        gap, axis, point = separation(scene.forms[a], poses[a], scene.forms[b], poses[b])
        hides_wrongly = gap > 0 and (eye - point) @ axis > 0 and _overlap(scene, poses, a, b)
        assert not hides_wrongly, (a, b)


def _overlap(scene, poses, a, b) -> bool:
    boxes = []
    for i in (a, b):
        pixel = scene.camera.project(scene.forms[i].corners @ geom.quat_to_mat(poses[i][1]).T + poses[i][0])[0]
        boxes.append((pixel.min(0), pixel.max(0)))
    return bool((boxes[0][0] < boxes[1][1]).all() and (boxes[1][0] < boxes[0][1]).all())


def test_a_standing_row_is_found_from_a_rough_start(scene, truth):
    rng = np.random.default_rng(1)
    info = np.diag(1 / np.repeat([0.002, 0.035, 1e-4, 1e-3], 3) ** 2)
    start = {i: moved((p[0], q[0]), rng.normal(0, np.repeat([7e-4, 0.01], 3))) for i, (p, q) in truth.items()}
    beliefs = {i: Belief(pose, Motion(), info) for i, pose in start.items()}
    begin = Start(start, {i: Motion() for i in start}, beliefs, ((0.0, 2, 6),), resting=True)
    found = fit(scene, 2, begin, TRUE, 1, np.arange(0, 6, 2))
    off = np.array([_off(scene, found.look[i].pose, (p[0], q[0])) for i, (p, q) in truth.items()])
    assert off[:, 0].max() < 0.4 and off[:, 1].max() < 0.7 and off[:, 2].max() < 1.2, off.round(2)


def test_falling_blocks_are_found_between_their_neighbours(scene, truth):
    f = 33
    start, beliefs = {}, {}
    for i, (p, q) in truth.items():
        if not np.isfinite(p[f - 2 : f + 3]).all():
            continue
        near = {k: certain((p[k], q[k]), 1e-3, 0.02) for k in (f - 2, f - 1, f + 1, f + 2)}
        for one in near.values():
            one.info[6:] = one.info[:, 6:] = 0  # nobody measured the speed
        beliefs[i] = expect(near, f, scene.dt)
        start[i] = beliefs[i].pose
    found = fit(scene, f, Start(start, {i: b.motion for i, b in beliefs.items()}, beliefs), TRUE, 1)
    before, after = (np.array([_off(scene, some[i], (truth[i][0][f], truth[i][1][f])) for i in start])
                     for some in (start, {i: one.pose for i, one in found.look.items()}))  # fmt: skip
    assert np.median(after[:, 0]) < 0.8 and np.median(after[:, 2]) < 1.5, (before.round(2), after.round(2))
    assert after[:, 0].max() < 1.5 and after[:, 2].max() < 4.0, (before.round(2), after.round(2))
