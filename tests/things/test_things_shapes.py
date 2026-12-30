"""`things.shapes` against drawn clips: sizes, places and the camera from the frames in which everything lies still."""

import dataclasses

import numpy as np
import pytest

from real2sim.contract import Assets, Camera, Poses, Refused, call, geom, mesh
from real2sim.things.bundle import Sighting, fit
from real2sim.things.first import Thing, Told
from real2sim.things.kinds import body_of
from real2sim.things.modules import shapes
from real2sim.track.outline import Film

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


def test_a_sheet_of_paper_tells_the_lens(truth_slide_bounce, tmp_path):
    """Its four corners on the table, clicked to the pixel. The size of nothing else is known."""
    true, (wide, deep) = truth_slide_bounce.load("camera"), (0.297, 0.210)
    corners = np.array([[-wide, -deep, 0], [wide, -deep, 0], [wide, deep, 0], [-wide, deep, 0]]) / 2 + [0, 0.62, 0]
    known = {"px": true.project(corners)[0].round().tolist(), "m": [wide, deep], "sigma": 0.01}
    things = [{k: v for k, v in BOX.items() if k != "size_m"}, BALL]
    camera, assets, _, job = _found(truth_slide_bounce, tmp_path, things, rest=[37, 42], known=known)
    assert camera.K[0, 0] == pytest.approx(true.K[0, 0], rel=0.03) and job.notes["focal_px"][1] < 0.06 * true.K[0, 0]
    assert np.degrees(np.arccos(camera.T()[:3, 2] @ true.T()[:3, 2])) < 0.5
    radius = truth_slide_bounce.load("assets").get("ball").collision[0].size[0]
    assert assets.get("ball").collision[0].size[0] == pytest.approx(radius, rel=0.04)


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


def test_a_ball_of_known_size_need_never_lie_still(synth, tmp_path):
    """It comes in after the first frame, and when the clip ends it still rolls."""
    truth = synth("roll_into", size=(384, 216), frames=24, views=())
    ball = {"id": "ball", "kind": "sphere", "size_m": [0.038], "size_sigma": 0.02}
    others = [{"id": "cup", "kind": "cup", "size_m": [0.062, 0.044, 0.067]}, {"id": "book", "kind": "box"}]
    _, assets, poses, _ = _found(truth, tmp_path / "told", [ball, *others], still=[0, 1])
    assert assets.get("ball").collision[0].size[0] == pytest.approx(0.019, rel=0.02)
    assert not np.isfinite(poses.pos["ball"]).any() and np.isfinite(poses.pos["cup"][0]).all()
    with pytest.raises(Refused, match="never_at_rest: ball .*how large it is"):
        _found(truth, tmp_path / "untold", [{"id": "ball", "kind": "sphere"}, *others], still=[0, 1])


def test_a_fall_tells_how_large_everything_is(truth_slide_bounce):
    """All of the scene is taken to be 10 % larger than it is, and hardly believed. In the picture nothing changes, but gravity pulls the ball
    down by as many metres as ever: here between two bounces."""
    names = ("clip", "masks", "camera", "assets", "poses", "rollout")
    clip, masks, camera, assets, poses, rollout = (truth_slide_bounce.load(name) for name in names)
    film = Film(clip, masks, camera, poses.readout_s, last=len(clip) - 1, soft=False)
    wrong, up, focal = 1.1, camera.T()[2], camera.K[0, 0]
    bodies = {i: body_of(assets, i) for i in ("box", "ball")}
    bodies = {i: dataclasses.replace(body, size=body.size * wrong) for i, body in bodies.items()}
    tilt = [np.arcsin(-up[2]), np.arctan2(-up[0], -up[1])]
    eye = np.array([np.log(focal), *camera.K[:2, 2], *tilt, np.log(up[3] * wrong)])
    told = Told(eye, np.array([0.05, 5, 5, np.inf, 0.05, np.inf]))
    at = lambda i, f: (poses.pos[i][f] * wrong, poses.quat[i][f])
    (before, after), _ = rollout.at("ball", clip.t[8] + np.array([-1e-3, 1e-3]))
    speed = np.r_[(after - before) * wrong / 2e-3, 0, 0, 0]
    still = [Sighting(i, 40, at(i, 40), 0.0) for i in bodies]
    fall = Sighting("ball", 8, at("ball", 8), None, speed, (9, 10, 11, 12))
    for sightings, scale in ((still, wrong), ([*still, fall], 1.0)):
        made = fit(film, [Thing(i, body, 0.15) for i, body in bodies.items()], told, eye, bodies, sightings)
        assert wrong * made.bodies["box"].size[0] / bodies["box"].size[0] == pytest.approx(scale, abs=0.04)


@pytest.mark.parametrize(
    ("code", "objects", "params"),
    [
        ("never_at_rest", [BOX, BALL], {}),
        ("no_such_frames", [BOX, BALL], {"rest": [37, 60]}),
        ("no_kind", [BOX, {"id": "ball", "kind": "egg"}], {"rest": [37, 42]}),
        ("no_kind", [BOX], {"rest": [37, 42]}),  # nobody says what the ball is
        ("no_model", [BOX, {"id": "ball", "kind": "mesh"}], {"rest": [37, 42]}),
        ("bad_size", [BOX | {"size_m": [0.05, 0.04]}, BALL], {"rest": [37, 42]}),
        ("bad_size", [BOX, BALL], {"rest": [37, 42], "known": {"px": [[1, 2], [3, 4], [5, 6]], "m": 0.3}}),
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
