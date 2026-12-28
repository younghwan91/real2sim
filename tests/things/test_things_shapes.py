"""`things.shapes` against drawn clips: sizes, places and the camera from the frames in which everything lies still."""

import dataclasses

import numpy as np
import pytest

from real2sim.contract import Assets, Camera, Poses, Refused, call, geom, mesh
from real2sim.things.modules import shapes, track

BOX = {"id": "box", "kind": "box", "size_m": [0.050, 0.042, 0.029], "size_sigma": 0.02}  # true: 50.1, 41.8 and 28.9 mm
BALL = {"id": "ball", "kind": "sphere"}
PUSHED = [
    {"id": "bracket", "kind": "mesh"},
    {"id": "can", "kind": "cylinder", "on": "bracket"},
    {"id": "pusher", "kind": "mesh"},
]


def _found(truth, folder, objects, models=False, **params):
    inputs = {name: truth.dir(name) for name in ("clip", "masks")} | ({"models": truth.dir("assets")} if models else {})
    job = call(shapes, inputs, folder, {"objects": objects} | params)
    made = (kind.load(job.outputs[name]) for name, kind in (("camera", Camera), ("assets", Assets), ("poses", Poses)))
    return *made, job


def _beside(truth, i: str, f: int, camera: Camera, assets: Assets, poses: Poses) -> float:
    """px, how far the middle of thing i in frame f is from where the true camera sees it."""
    middle = lambda made, at: (
        mesh.read_obj(made.visual_path(i)).vertices.mean(0) @ geom.quat_to_mat(at.quat[i][f]).T + at.pos[i][f]
    )
    one, other = (
        truth.load("camera").project(middle(truth.load("assets"), truth.load("poses"))[None])[0],
        camera.project(middle(assets, poses)[None])[0],
    )
    return float(np.linalg.norm(one - other))


def test_one_known_size_tells_the_others_and_the_camera(truth_slide_bounce, tmp_path):
    """Nobody has named the lens, and nothing lies still before the end."""
    camera, assets, poses, job = _found(truth_slide_bounce, tmp_path, [BOX, BALL], rest=[37, 42])
    true = truth_slide_bounce.load("camera")
    focal, sigma = job.notes["focal_px"]
    assert abs(focal - true.K[0, 0]) < 2 * sigma and sigma < 0.35 * focal
    radius, unsure = assets.get("ball").collision[0].size[0], job.notes["ball_size_m"][0][1] / 2
    assert abs(radius - truth_slide_bounce.load("assets").get("ball").collision[0].size[0]) < 2 * unsure + 0.0005
    assert max(_beside(truth_slide_bounce, i, 39, camera, assets, poses) for i in ("box", "ball")) < 1
    seen = np.isfinite(poses.pos["ball"][:, 0])
    assert not seen[:37].any() and seen[37:].all() and assets.metric and camera.metric


def test_a_can_stands_on_a_bracket_that_somebody_gives(truth_stack_push, tmp_path):
    """The only size that is known is that of the bracket's model; the pusher lies nowhere."""
    camera, assets, poses, _ = _found(truth_stack_push, tmp_path, PUSHED, models=True, still=[0, 9])
    radius, length = assets.get("can").collision[0].size
    assert radius == pytest.approx(0.0108, rel=0.06) and length == pytest.approx(0.0269, rel=0.06)
    true = truth_stack_push.load("poses")
    plate = true.pos["can"][4, 2] - 0.0269 / 2  # m, how high the bracket's plate is
    assert poses.pos["can"][4, 2] - length / 2 == pytest.approx(plate, abs=5e-4)
    assert max(_beside(truth_stack_push, i, 4, camera, assets, poses) for i in ("bracket", "can")) < 1
    assert np.isfinite(poses.pos["pusher"][:, 0]).sum() == 1, "a driver moves in the still frames"


def test_a_fall_tells_how_large_everything_is(truth_slide_bounce, tmp_path):
    """The box is said to be 10 % larger than it is, and hardly believed. Gravity pulls the ball down by as many metres as ever."""
    told = [BOX | {"size_m": [0.0551, 0.0460, 0.0318], "size_sigma": 0.15}, BALL]
    camera, assets, poses, first = _found(truth_slide_bounce, tmp_path / "first", told, rest=[37, 42])
    given = {"camera": camera, "assets": assets, "poses": poses}
    given = {name: artifact.save(tmp_path / name) for name, artifact in given.items()}
    inputs = {name: truth_slide_bounce.dir(name) for name in ("clip", "masks")}
    way = call(track, inputs | given, tmp_path / "way").outputs["poses"]
    second = call(shapes, inputs | {"seen": way}, tmp_path / "second", {"objects": told, "rest": [37, 42]})
    size = lambda job: job.notes["box_size_m"][0][0]
    assert size(first) > 1.09 * 0.0501 and size(second) == pytest.approx(0.0501, rel=0.05)
    assert second.notes["scale_sigma"] < 0.6 * first.notes["scale_sigma"]


@pytest.mark.parametrize(
    ("code", "objects", "params"),
    [
        ("never_at_rest", [BOX, BALL], {}),
        ("no_such_frames", [BOX, BALL], {"rest": [37, 60]}),
        ("no_kind", [BOX, {"id": "ball", "kind": "egg"}], {"rest": [37, 42]}),
        ("no_kind", [BOX], {"rest": [37, 42]}),  # nobody says what the ball is
        ("no_model", [BOX, {"id": "ball", "kind": "mesh"}], {"rest": [37, 42]}),
        ("bad_size", [BOX | {"size_m": [0.05, 0.04]}, BALL], {"rest": [37, 42]}),
        ("no_scale", [{"id": "box", "kind": "box"}, BALL], {"rest": [37, 42]}),
        ("no_scale: box comes from outside", [{"id": "box", "kind": "box"}, BALL], {"rest": [37, 42], "driver": "box"}),
        ("outline_off", [{"id": "box", "kind": "sphere", "size_m": [0.05]}, BALL], {"rest": [37, 42]}),
    ],
)
def test_refusals(truth_slide_bounce, tmp_path, code, objects, params):
    masks, driver = truth_slide_bounce.load("masks"), params.pop("driver", None)
    masks.objects = [dataclasses.replace(o, role="driver") if o.id == driver else o for o in masks.objects]
    inputs = {"clip": truth_slide_bounce.dir("clip"), "masks": masks.save(tmp_path / "masks")}
    with pytest.raises(Refused, match=code):
        call(shapes, inputs, tmp_path / "out", {"objects": objects} | params)


def test_a_moving_camera_is_refused(truth_slide_bounce, tmp_path):
    clip = truth_slide_bounce.load("clip")
    dataclasses.replace(clip, static_camera=False).save(tmp_path / "clip")
    inputs = {"clip": tmp_path / "clip", "masks": truth_slide_bounce.dir("masks")}
    with pytest.raises(Refused, match="moving_camera"):
        call(shapes, inputs, tmp_path / "out", {"objects": [BOX, BALL], "rest": [37, 42]})
