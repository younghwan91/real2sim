"""`geometry.start` against exact point maps of a drawn scene, and with a stand-in in the place of a model and its GPU:
the scene's own truth, spoilt the way a model spoils it."""

from __future__ import annotations

import itertools
import sys
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np
import pytest
from geometry_exact import UP, WALL, answers, exact, rays

from real2sim.contract import Refused, call, geom
from real2sim.geometry import modules, pi4, scale, start

SIZE = (1280, 720)


@pytest.mark.parametrize("scene", ["truth_domino", "truth_slide_bounce", "truth_stack_push"])
def test_exact_points_give_the_camera_back(scene, request):
    truth = request.getfixturevalue(scene).load("camera")
    wall = truth.T()[1, 3] + 0.8
    points = exact(truth, [((0, 0, 1.0), 0.0), ((0, 1.0, 0), wall)])
    f = start.focal(points, truth.size)
    level = max((p for p in start.planes(points) if p.up[1] < -start.UPWARD), key=lambda p: p.on.sum())
    made = start.camera(level, f, truth.size, truth.t)
    assert made.problems() == []
    # the truth has its principal point up to 0.8 % of the width beside the middle, which nobody can know
    assert made.K[0, 0] == pytest.approx(truth.K[0, 0], rel=0.01)
    assert made.T()[2, 3] == pytest.approx(truth.T()[2, 3], rel=1e-3)
    turn = geom.quat_angle(geom.mat_to_quat(made.T()[:3, :3]), geom.mat_to_quat(truth.T()[:3, :3]))
    assert np.degrees(turn) < 0.05


def seen_through(camera, points, thing) -> np.ndarray:
    """(h, w) bool: the pixels of a standing or floating box, (middle, edge lengths)."""
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) / 2 * thing[1] + thing[0]
    h, w = points.confidence.shape
    pixel = camera.project(corners)[0] * [w / camera.size[0], h / camera.size[1]]
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pixel).astype(np.int32)), 1)
    return mask > 0


def with_thing(camera, points, thing) -> np.ndarray:
    """Puts the front of a box into the point map and returns its mask."""
    mask = seen_through(camera, points, thing)
    front = exact(camera, [((0, 1.0, 0), thing[0][1] - thing[1][1] / 2)], mask.shape[::-1])
    points.xyz[mask] = front.xyz[mask]
    return mask


def test_the_table_wins_though_the_wall_is_larger(truth_slide_bounce):
    camera = truth_slide_bounce.load("camera")
    points = exact(camera, [(UP, 0.0), (WALL, camera.T()[1, 3] + 0.8)])
    found = start.planes(points)
    assert found[0].up[1] > -start.UPWARD  # the wall fills more of this picture
    plane, on = start.support(found, points, {})
    assert plane.height == pytest.approx(camera.T()[2, 3], rel=1e-3) and on == []


def test_the_named_things_choose_between_two_tables(truth_domino):
    camera = truth_domino.load("camera")
    height = camera.T()[2, 3]
    points = exact(camera, [(UP, 0.0), (WALL, 1.2)])
    # a lower floor in front of the table, seen in the lower part of the picture
    floor = exact(camera, [(UP, -0.4)])
    front = np.zeros(points.confidence.shape, bool)
    front[85:] = True
    points.xyz[front] = floor.xyz[front]
    box = with_thing(camera, points, (np.array([0, 0.5, 0.03]), np.array([0.05, 0.04, 0.06])))
    ball = with_thing(camera, points, (np.array([0.1, 0.5, 0.15]), np.array([0.04, 0.04, 0.04])))
    found = start.planes(points)
    plane, on = start.support(found, points, {"box": box, "ball": ball})
    assert plane.height == pytest.approx(height, rel=5e-3)
    assert on == ["box"]  # the ball is in the air
    with pytest.raises(Refused, match="two_supports"):
        start.support(found, points, {"ball": ball})


def test_a_wall_alone_is_refused_and_a_ramp_is_no_support(truth_domino):
    camera = truth_domino.load("camera")
    points = exact(camera, [(WALL, 0.9)])
    with pytest.raises(Refused, match="no_support"):
        start.support(start.planes(points), points, {})
    lean = np.radians(40)
    ramp = (0, -np.sin(lean), np.cos(lean))
    points = exact(camera, [(UP, 0.0), (WALL, 1.2)])
    board = np.zeros(points.confidence.shape, bool)
    board[50:90, 100:160] = True
    points.xyz[board] = exact(camera, [(ramp, 0.42 * ramp[1])]).xyz[board]
    cube = np.zeros_like(board)
    cube[51:58, 120:135] = True  # some 5 cm up the ramp
    points.xyz[cube] *= 0.99
    plane, on = start.support(start.planes(points, cube), points, {"cube": cube})
    assert plane.height == pytest.approx(camera.T()[2, 3], rel=5e-3) and on == []


# --- metres ----------------------------------------------------------------------------------------


def with_ball(camera, points, middle, radius) -> np.ndarray:
    """Puts a ball into the point map and returns its mask on the working grid."""

    def hit(pixel):
        ray = rays(camera, pixel)
        c = geom.transform(geom.invert(camera.T()), np.asarray(middle, float))
        a, b = (ray**2).sum(-1), ray @ c
        inside = b**2 - a * (c @ c - radius**2)
        return ray * ((b - np.sqrt(np.maximum(inside, 0))) / a)[..., None], inside > 0

    front, on = hit(points.pixels(camera.size))
    points.xyz[on] = front[on]
    x, y = np.meshgrid(np.arange(camera.size[0]) + 0.5, np.arange(camera.size[1]) + 0.5)
    return hit(np.stack([x, y], -1))[1]


def test_a_ball_and_a_length_make_metres(truth_slide_bounce):
    """The model's lengths are off by a factor of 3; one known length brings them back."""
    truth = truth_slide_bounce.load("camera")
    fine = SIZE[0] / truth.size[0]
    small = replace(truth, size=SIZE, K=truth.K * [[fine], [fine], [1]])
    points = exact(small, [(UP, 0.0), (WALL, 1.6)], (512, 288))
    middle, radius = np.array([0.05, 0.75, 0.12]), 0.035
    mask = with_ball(small, points, middle, radius)
    far = replace(small, T_world_cam=small.T().copy())
    far.T_world_cam[2, 3] *= 3
    xyz = cv2.resize((3 * points.xyz @ far.T()[:3, :3].T + far.T()[:3, 3]).astype(np.float32), SIZE)
    assert scale.ball(far, mask, xyz, 2 * radius) == pytest.approx(1 / 3, rel=0.01)
    assert scale.round_thing(far, mask, xyz, 2 * radius) == pytest.approx(1 / 3, rel=0.02)
    ends = small.project(np.array([[-0.1, 0.7, 0], [0.12, 0.9, 0]]))[0]
    assert scale.on_support(far, ends, np.hypot(0.22, 0.2)) == pytest.approx(1 / 3, rel=1e-6)


@pytest.mark.parametrize("kind", ["sphere", "round"])
def test_a_thing_that_goes_on_outside_of_the_picture_tells_no_length(truth_slide_bounce, kind):
    """A weight hangs into the picture from above: where it is widest nobody sees."""
    truth = truth_slide_bounce.load("camera")
    fine = SIZE[0] / truth.size[0]
    camera = replace(truth, size=SIZE, K=truth.K * [[fine], [fine], [1]])
    points = exact(camera, [(UP, 0.0), (WALL, 1.6)], (512, 288))
    above = geom.transform(camera.T(), 0.9 * rays(camera, np.array([[SIZE[0] / 2, 0.0]])))[0]
    seen = {"weight": with_ball(camera, points, above, 0.035)}
    assert seen["weight"][0].any() and not seen["weight"][-1].any()
    things = [{"id": "weight", "kind": kind, "size_m": [0.07]}]
    with pytest.raises(Refused, match="cut_off: weight"):
        scale.in_metres(camera, points.xyz, seen, [], things, [])
    ends = camera.project(np.array([[-0.1, 0.7, 0], [0.12, 0.9, 0]]))[0].tolist()
    told = [{"px": ends, "m": float(np.hypot(0.22, 0.2))}]
    assert scale.in_metres(camera, points.xyz, seen, [], things, told)[2] == [pytest.approx(1, rel=1e-3)]


# --- the module ------------------------------------------------------------------------------------


@pytest.fixture
def no_model(monkeypatch, truth_domino):
    """The stand-in instead of the model. It speaks about frame 0 of `truth_domino`."""
    said = itertools.cycle(answers(truth_domino))

    def look(model, picture, folder) -> start.Points:
        points = next(said)
        h, w = points.confidence.shape
        assert picture.shape[1] / picture.shape[0] == pytest.approx(w / h, rel=0.01)
        return points

    monkeypatch.setattr(pi4, "load", lambda: None)
    monkeypatch.setattr(pi4, "look", look)


def test_start_says_how_far_it_may_be_off(truth_domino, no_model, tmp_path):
    truth, assets = truth_domino.load("camera"), truth_domino.load("assets")
    blocks = [i for i in truth_domino.load("masks").ids("dynamic")]
    objects = [{"id": i, "kind": "box", "size_m": assets.get(i).collision[0].size, "size_sigma": 0.02} for i in blocks]
    job = call(modules.first_by_pi4, {"clip": truth_domino.dir("clip"), "masks": truth_domino.dir("masks")}, tmp_path,
               {"objects": objects})  # fmt: skip
    camera = modules.first_by_pi4.outputs["camera"].load(job.outputs["camera"])
    assert camera.metric and camera.scale_anchor == "known_size" and camera.residual_px is None
    assert sorted(job.notes["on_support"]) == sorted(blocks)  # and not the stick, which lies on the disc
    assert "CC BY-NC" in job.notes["terms"]

    beside = np.load(camera.points)
    off = np.array([
        np.log(camera.K[0, 0] / truth.K[0, 0]),
        np.arcsin(-camera.T()[2, 2]) - np.arcsin(-truth.T()[2, 2]),
        np.arctan2(-camera.T()[2, 0], -camera.T()[2, 1]) - np.arctan2(-truth.T()[2, 0], -truth.T()[2, 1]),
        np.log(camera.T()[2, 3] / truth.T()[2, 3]),
    ])  # fmt: skip
    assert (np.abs(off) < 2 * beside["sigma"]).all(), (off, beside["sigma"])

    # the points are in the camera's axes and in its lengths: the table comes out at z = 0
    x, y = np.meshgrid((np.arange(64) + 0.5) * 6, (np.arange(36) + 0.5) * 6)
    masks = truth_domino.load("masks")
    free = ~np.any([masks.mask(i)[0] for i in masks.ids()], 0)[y.astype(int), x.astype(int)]
    front = free & (y > 160)
    assert np.abs(geom.transform(camera.T(), beside["xyz"][front])[:, 2]).max() < 0.01


def test_sizes_that_cannot_be_right_are_refused(truth_domino, no_model, tmp_path):
    assets, inputs = truth_domino.load("assets"), {k: truth_domino.dir(k) for k in ("clip", "masks")}
    size = np.array(assets.get("green").collision[0].size)
    in_millimetres = [{"id": "green", "kind": "box", "size_m": (1000 * size).tolist()}]
    with pytest.raises(Refused, match="no_scale"):
        call(modules.first_by_pi4, inputs, tmp_path, {"objects": in_millimetres})


def test_two_lengths_that_contradict_each_other_are_refused(truth_domino, no_model, tmp_path):
    camera = truth_domino.load("camera")
    ends = camera.project(np.array([[-0.1, 0.35, 0], [0.1, 0.35, 0]]))[0].tolist()
    right, wrong = ({"px": ends, "m": m, "sigma": 0.02} for m in (0.2, 0.4))
    call(modules.first_by_pi4, {"clip": truth_domino.dir("clip")}, tmp_path / "one", {"known": [right]})
    with pytest.raises(Refused, match="sizes_disagree"):
        call(modules.first_by_pi4, {"clip": truth_domino.dir("clip")}, tmp_path / "two", {"known": [right, wrong]})


def test_memor_is_asked_by_default_and_a_known_lens_beats_it(truth_domino, monkeypatch, tmp_path):
    """A stand-in for Memor that gets every depth right and takes the lens for a tenth too long."""
    truth = truth_domino.load("camera")

    def look(model, pictures) -> list:
        h, w = pictures[0].shape[:2]
        x, y = (truth.size[0] - w) / 2, (truth.size[1] - h) / 2
        cut = replace(truth, size=(w, h), K=truth.K - [[0, 0, x], [0, 0, y], [0, 0, 0]])
        points = exact(cut, [(UP, 0.0), (WALL, truth.T()[1, 3] + 0.8)], (128, 72))
        K = cut.K * [[1.1, 1, 1], [1, 1.1, 1], [1, 1, 1]]
        said = start.through(points, (w, h), K)
        return [SimpleNamespace(xyz=said.xyz, confidence=said.confidence, K=K, T=np.eye(4))]

    fake = ModuleType("real2sim.strong.memor.model")
    fake.load, fake.look = lambda: None, look
    memor = ModuleType("real2sim.strong.memor")
    memor.model = fake
    for name, value in (
        ("real2sim.strong", ModuleType("real2sim.strong")),
        (memor.__name__, memor),
        (fake.__name__, fake),
    ):
        monkeypatch.setitem(sys.modules, name, value)
    pitch = np.degrees(np.arcsin(-truth.T()[2, 2]))
    kind = modules.first.outputs["camera"]
    job = call(modules.first, {"clip": truth_domino.dir("clip")}, tmp_path)
    guessed = kind.load(job.outputs["camera"])
    assert guessed.K[0, 0] == pytest.approx(1.1 * truth.K[0, 0]) and job.notes["pitch_deg"][0] < pitch - 1.5
    told = {"focal_px": [float(truth.K[0, 0]), 10.0]}
    job = call(modules.first, {"clip": truth_domino.dir("clip")}, tmp_path, told)
    assert kind.load(job.outputs["camera"]).K[0, 0] == pytest.approx(truth.K[0, 0])
    assert job.notes["pitch_deg"][0] == pytest.approx(
        pitch, abs=0.5
    )  # the middle of the picture is not quite the lens's


def test_without_a_size_the_lengths_are_no_metres(truth_domino, no_model, tmp_path):
    job = call(modules.first_by_pi4, {"clip": truth_domino.dir("clip")}, tmp_path)
    camera = modules.first_by_pi4.outputs["camera"].load(job.outputs["camera"])
    assert not camera.metric and camera.scale_anchor == "none"
