"""The outline of things beside their masks, in a drawn clip whose poses are known: a box slides, a ball falls and bounces."""

import dataclasses

import cv2
import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.register.fit import Lines, Picture
from real2sim.track.outline import SOFTEN, Film, Pose, Seen, fit, halfway, look, step
from real2sim.track.rim import look_of

FALL = np.r_[0, 0, -geom.GRAVITY, 0, 0, 0]
BESIDE = np.array([0.003, 0, 0.002])  # m, how far from the truth the search begins
PLACE = np.eye(6)[:, :3]  # all that the outline of a ball can tell


@pytest.fixture(scope="module")
def film(truth_slide_bounce) -> Film:
    clip, masks, camera, poses = (truth_slide_bounce.load(name) for name in ("clip", "masks", "camera", "poses"))
    return Film(clip, masks, camera, poses.readout_s, last=len(clip) - 1, soft=False)


def _state(film: Film, truth, i: str, f: int) -> tuple[Pose, np.ndarray]:
    """The true pose and speed of thing i in frame f."""
    poses, rollout, t = truth.load("poses"), truth.load("rollout"), film.clip.t[f] + np.array([-1e-3, 1e-3])
    pos, quat = rollout.at(i, t)
    speed = np.r_[pos[1] - pos[0], geom.quat_to_rotvec(geom.quat_mul(quat[1], geom.quat_conj(quat[0])))] / 2e-3
    return (poses.pos[i][f], poses.quat[i][f]), speed


def _found(film: Film, truth, i: str, f: int, **more) -> Seen:
    """Thing i in frame f, from beside its true place and with its true speed."""
    (pos, quat), speed = _state(film, truth, i, f)
    return fit(film, i, look_of(truth.load("assets"), i), f, (pos + BESIDE, quat), speed, **{"by": "both"} | more)


def _off(film: Film, truth, i: str, f: int, seen: Seen) -> tuple[np.ndarray, float]:
    """px, to the right and down, and by which share too far away."""
    pixel, depth = film.camera.project(np.stack([seen.pose[0], truth.load("poses").pos[i][f]]))
    return pixel[0] - pixel[1], depth[0] / depth[1] - 1


@pytest.mark.parametrize("frame", [1, 2, 3, 4])
def test_a_ball_that_falls_is_found_where_it_is(film, truth_slide_bounce, frame):
    pixel, far = _off(
        film,
        truth_slide_bounce,
        "ball",
        frame,
        _found(film, truth_slide_bounce, "ball", frame, change=FALL, free=PLACE),
    )
    assert np.abs(pixel).max() < 0.2 and abs(far) < 0.025


@pytest.mark.parametrize(("frame", "narrower"), [(3, 0.25), (4, 0.43), (5, 0.66)])
def test_a_round_thing_leaves_a_smear_that_is_narrower_than_itself(film, truth_slide_bounce, frame, narrower):
    """By L²/32R px on each side, L the length of the smear and R the radius. In the last two frames the smear is longer than the radius. Who
    does not know how long the shutter was open sees the sides of the ball too far in, and takes it for a smaller one or one further away."""
    unknown = dataclasses.replace(film, clip=dataclasses.replace(film.clip, exposure_s=None))
    known, blind = (_sides(one, truth_slide_bounce, frame) for one in (film, unknown))
    assert abs(known) < 0.25 and known - blind > narrower / 3


def _sides(film: Film, truth, f: int) -> float:
    """px, by how much the light shows the sides of the falling ball further out than they are drawn at its true pose."""
    (pose, speed), shape = _state(film, truth, "ball", f), look_of(truth.load("assets"), "ball")
    seen = look(film, "ball", shape, f, pose, speed, 2.5, change=FALL)
    return float(np.nanmean(seen.found.offset[np.abs(seen.lines.normal[:, 1]) < 0.35]))


def test_what_falls_goes_faster_while_the_picture_is_read(film, truth_slide_bounce):
    """The ball is near the upper border, which is read long before the frame's time."""
    seen = (_found(film, truth_slide_bounce, "ball", 1, change=change, free=PLACE) for change in (FALL, None))
    with_it, without = (_off(film, truth_slide_bounce, "ball", 1, one)[0][1] for one in seen)
    assert abs(with_it) < 0.15 and without > with_it + 0.25


@pytest.mark.parametrize("frame", [2, 3, 4])
def test_a_mask_may_hold_the_whole_streak_of_what_is_bright(film, truth_slide_bounce, frame):
    """Then it is longer than the ball by as much as the ball falls while the shutter is open, up to half of its size."""
    ball, speed = _state(film, truth_slide_bounce, "ball", frame)
    ends = film.camera.project(ball[0] + np.outer([-0.5, 0.5], speed[:3]) * film.clip.exposure_s)[0]
    streak = np.ones((2 * round(abs(ends[1, 1] - ends[0, 1]) / 2) + 1, 1), np.uint8)
    masks = truth_slide_bounce.load("masks")
    bits = masks.bits["ball"].copy()
    bits[frame] = np.packbits(cv2.dilate(film.mask("ball", frame).astype(np.uint8), streak), axis=-1)
    long = dataclasses.replace(film, masks=dataclasses.replace(masks, bits=masks.bits | {"ball": bits}))
    assert long.mask("ball", frame).sum() > 1.2 * film.mask("ball", frame).sum()
    seen = _found(long, truth_slide_bounce, "ball", frame, change=FALL, free=PLACE)
    pixel, far = _off(film, truth_slide_bounce, "ball", frame, seen)
    assert np.abs(pixel).max() < 1.2 and abs(far) < 0.03


def test_a_step_is_found_though_the_light_fades_towards_it():
    """The left side is that of a ball, which gets darker towards its rim, the right one a shadow, which gets lighter away from it."""
    x = np.tile((np.arange(800) + 0.5) / 8, (400, 1))
    light = np.where(x < 50.25, 0.9 - 0.06 * (x - 44), 0.2 + 0.03 * (x - 50.25))
    drawn = cv2.resize(cv2.GaussianBlur(light, (0, 0), 4), (100, 50), interpolation=cv2.INTER_AREA)
    picture = Picture(np.repeat(drawn[..., None], 3, 2).astype(np.float32), (100, 50), blur=SOFTEN)
    along = np.arange(10, 40, 2.0)
    lines = Lines(**{name: np.zeros(len(along)) for name in Lines.__dataclass_fields__} | {
        "pixel": np.stack([np.full(len(along), 51.0), along], -1), "normal": np.tile([1.0, 0], (len(along), 1)),
        "edge": np.zeros(len(along), int)})  # fmt: skip
    for reach in (3.0, 2.0):
        offset, doubt = step(picture, lines, np.zeros(len(along)), reach)
        lines.pixel[:, 0] += offset
    assert lines.pixel[:, 0] == pytest.approx(50.25, abs=0.03) and doubt.max() < 0.31
    assert (halfway(picture, lines, 2.0).offset < -0.5).all()


def test_the_mask_tells_an_edge_in_the_shade(film, truth_slide_bounce):
    """Under a ball that lies there its own shadow is as dark as it is."""
    last = len(film.clip) - 2
    seen = (_found(film, truth_slide_bounce, "ball", last, by=by, free=PLACE) for by in ("both", "picture"))
    beside, light = (_off(film, truth_slide_bounce, "ball", last, one)[1] for one in seen)
    assert abs(beside) < 0.08 and light > 0.2


@pytest.mark.parametrize("frame", range(7))
def test_an_edge_is_an_outline_even_if_a_crease_lies_beside_it(film, truth_slide_bounce, frame):
    """The box passes the middle of the picture, where its sides are seen from their edge, and its upright edges and corners are smeared."""
    pixel, far = _off(film, truth_slide_bounce, "box", frame, _found(film, truth_slide_bounce, "box", frame))
    assert np.abs(pixel).max() < 0.35 and abs(far) < 0.02


def test_a_thing_that_seems_to_stand_too_far_to_one_side_is_brought_back(film, truth_slide_bounce):
    """Two of its edges are far off then and all others right, but these two are not mistaken."""
    poses = truth_slide_bounce.load("poses")
    begin = poses.pos["box"][40] + [0.012, 0, 0], poses.quat["box"][40]
    shape = look_of(truth_slide_bounce.load("assets"), "box")
    seen = fit(film, "box", shape, 40, begin, np.zeros(6), by="both", reach=(6.0, 2.5))
    assert np.abs(_off(film, truth_slide_bounce, "box", 40, seen)[0]).max() < 0.3


def test_beside_a_mask_a_small_thing_keeps_its_whole_outline(film, truth_slide_bounce):
    """From 12 px away the light alone could take its upper edge for the lower one."""
    poses, shape = truth_slide_bounce.load("poses"), look_of(truth_slide_bounce.load("assets"), "box")
    pose = poses.pos["box"][40], poses.quat["box"][40]
    kept = lambda reach, by: (~look(film, "box", shape, 40, pose, np.zeros(6), reach, by=by).lines.crease).sum()
    assert kept(12.0, "mask") == kept(12.0, "both") == kept(2.5, "both") > kept(12.0, "picture")
