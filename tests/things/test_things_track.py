"""`things.track` against drawn clips, with the true camera and shapes: every thing in every frame, from the frames in which it lies still."""

import dataclasses

import numpy as np
import pytest

from real2sim.contract import Poses, Refused, call, geom
from real2sim.register.start import WAYS
from real2sim.things.follow import visible
from real2sim.things.modules import track

SAME = [np.array(turn, float) for turn in np.eye(4)]  # turns after which a box looks the same


def _tracked(truth, folder, still: tuple[int, int], keep=lambda i: True) -> Poses:
    """From the true poses in the frames `still` = [first, stop)."""
    true = truth.load("poses")
    rows = (true.frames >= still[0]) & (true.frames < still[1])
    known = {i: rows & np.isfinite(true.pos[i][:, 0]) & keep(i) for i in true.pos}
    tables = {
        "pos": {i: np.where(on[:, None], true.pos[i], np.nan) for i, on in known.items()},
        "quat": {i: np.where(on[:, None], true.quat[i], np.nan) for i, on in known.items()},
        "info": {i: true.info[i] * on[:, None, None] for i, on in known.items()},
        "state": {i: np.where(on, 0, 3) for i, on in known.items()},
    }
    dataclasses.replace(true, **tables).save(folder / "still")
    inputs = {name: truth.dir(name) for name in ("clip", "masks", "camera", "assets")} | {"poses": folder / "still"}
    return Poses.load(call(track, inputs, folder / "out").outputs["poses"])


def _off(truth, made: Poses, i: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """In each frame that shows thing i: px in the picture, degrees between boxes, and m over their sigmas (3,)."""
    true, camera = truth.load("poses"), truth.load("camera")
    ok = np.isfinite(true.pos[i][:, 0]) & np.isfinite(made.pos[i][:, 0])
    pixels = camera.project(made.pos[i][ok])[0] - camera.project(true.pos[i][ok])[0]
    turns = [
        min(geom.quat_angle(geom.quat_mul(a, same), b) for same in SAME)
        for a, b in zip(made.quat[i][ok], true.quat[i][ok])
    ]
    return (
        np.linalg.norm(pixels, axis=1),
        np.degrees(turns),
        (made.pos[i][ok] - true.pos[i][ok]) / made.sigma(i)[ok, :3],
    )


def test_a_box_slides_to_rest_and_a_ball_bounces(truth_slide_bounce, tmp_path):
    made = _tracked(
        truth_slide_bounce, tmp_path, (37, 42), keep=lambda i: i == "box"
    )  # nobody knows where the ball ever lay
    pixels, turns, sigmas = _off(truth_slide_bounce, made, "box")
    assert len(pixels) == 42 and np.median(pixels) < 0.4 and pixels.max() < 1.2 and np.median(turns) < 4
    assert np.sqrt((sigmas**2).mean()) < 1.5
    pixels, _, sigmas = _off(truth_slide_bounce, made, "ball")
    assert len(pixels) == 42 and np.median(pixels) < 0.8 and np.quantile(pixels, 0.9) < 2
    assert np.sqrt((sigmas**2).mean()) < 1.5


def test_a_box_that_falls_on_its_edge_is_never_mistaken_for_another_side(synth, tmp_path):
    """It turns by up to 40 degrees from frame to frame, and in its smear one side looks like another."""
    truth = synth("edge_drop", size=(640, 360), frames=24, views=())
    made = _tracked(truth, tmp_path, (9, 24))
    pixels, turns, sigmas = _off(truth, made, "box")
    assert len(pixels) == 24 and turns.max() < 30 and np.median(turns) < 3
    assert np.sort(pixels)[-2] < 1.5, "in all frames but the one in which it hits the table and goes two ways"
    assert np.sqrt((sigmas**2).mean()) < 1.5
    assert (made.pos["brick"] == made.pos["brick"][0]).all(), "what is static is where it was found"


def test_what_is_not_seen_has_no_pose_and_says_why(truth_slide_bounce, tmp_path):
    """The ball's mask is gone for five frames, in the middle of the picture."""
    masks = truth_slide_bounce.load("masks")
    bits = masks.bits["ball"].copy()
    bits[20:25] = 0
    dataclasses.replace(masks, bits=masks.bits | {"ball": bits}).save(tmp_path / "masks")
    truth = type(
        "Told",
        (),
        {
            "dir": lambda _, name: tmp_path / name if name == "masks" else truth_slide_bounce.dir(name),
            "load": lambda _, name: truth_slide_bounce.load(name),
        },
    )()
    made = _tracked(truth, tmp_path, (37, 42))
    assert np.isnan(made.pos["ball"][20:25]).all() and (made.state["ball"][20:25] == 1).all()  # hidden
    assert np.isfinite(made.pos["ball"][25:, 0]).all() and (made.state["ball"][25:] == 0).all()


def test_nobody_knows_how_a_box_is_turned_that_never_lies_still(truth_slide_bounce, tmp_path):
    with pytest.raises(Refused, match="never_at_rest"):
        _tracked(truth_slide_bounce, tmp_path, (37, 42), keep=lambda i: i == "ball")


def test_what_covers_a_corner_may_hide_more_than_it_shows():
    """A disc lies on the upper left corner of a plate. The plate may go on under it, up and to the left; the disc itself is seen whole."""
    y, x = np.mgrid[:200, :200] + 0.5
    disc = np.hypot(x - 50, y - 60) < 25
    plate = (abs(x - 100) < 50) & (abs(y - 100) < 40) & ~disc
    up_left, down_right = (WAYS @ np.array([-1, -1]) * way > 1.1 for way in (1, -1))
    closed = visible(plate, [disc]).closed
    assert closed[up_left].all() and not closed[down_right].any()
    assert not visible(disc, [plate]).closed[up_left].any()


def test_what_leaves_the_picture_may_go_on_beyond_its_border():
    y, x = np.mgrid[:200, :200] + 0.5
    stick = (x < 80) & (abs(y - 100 - 0.2 * x) < 6)
    closed = visible(stick, []).closed
    assert closed[WAYS[:, 0] < -0.01].all() and not closed[WAYS[:, 0] > 0.5].any()
