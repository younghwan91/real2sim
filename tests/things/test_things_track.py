"""`things.track` against drawn clips, with the true camera and shapes: every thing in every frame, from the frames in which it lies still."""

import dataclasses
import os
from types import SimpleNamespace

import numpy as np
import pytest

from real2sim.contract import Assets, Clip, Poses, Refused, call, geom, media
from real2sim.register.start import WAYS
from real2sim.things import poses
from real2sim.things.first import far_from_table
from real2sim.things.follow import SUNK, Place, visible, without_scraps
from real2sim.things.kinds import Body
from real2sim.things.modules import track
from real2sim.track.outline import Film
from real2sim.track.shot import Shutter

SAME = [np.array(turn, float) for turn in np.eye(4)]  # turns after which a box looks the same


def _tracked(truth, folder, still: tuple[int, int], keep=lambda i: True, only: str | None = None) -> Poses:
    """From the true poses in the frames `still` = [first, stop). `only`: the one thing that is looked for."""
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
    assets = truth.load("assets")
    assets.items = [a for a in assets.items if only in (None, a.id)]
    inputs = {name: truth.dir(name) for name in ("clip", "masks", "camera")}
    inputs |= {"assets": assets.save(folder / "assets"), "poses": folder / "still"}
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
    made = _tracked(truth, tmp_path, (37, 42), only="ball")
    assert np.isnan(made.pos["ball"][20:25]).all() and (made.state["ball"][20:25] == 1).all()  # hidden
    assert np.isfinite(made.pos["ball"][25:, 0]).all() and (made.state["ball"][25:] == 0).all()


def test_some_pixels_where_a_thing_is_not_yet_are_no_thing(synth):
    """A segmenter that goes back in time holds on to a gleam where the ball will come from, for most of the clip: 160 px, and the ball has 1500."""
    masks = synth("roll_into", size=(640, 360), views=(), sun=(298, 18)).load("masks")
    whole = masks.mask("ball")
    there = whole.copy()
    there[:50] = False
    there[:50, 100:110, 0:16] = True
    cleaned = without_scraps(dataclasses.replace(masks, bits=masks.bits | {"ball": np.packbits(there, axis=-1)}))
    assert not cleaned.mask("ball")[:50].any() and (cleaned.mask("ball")[50:] == whole[50:]).all()
    assert (cleaned.mask("cup") == masks.mask("cup")).all()


def test_nobody_knows_how_a_box_is_turned_that_never_lies_still(truth_slide_bounce, tmp_path):
    with pytest.raises(Refused, match="never_at_rest"):
        _tracked(truth_slide_bounce, tmp_path, (37, 42), keep=lambda i: i == "ball")


def test_what_rolls_is_held_on_the_table(synth, tmp_path):
    """The ball is said to be 2 % larger than it is. It seems to be that much further away then, and to roll 5 mm deep in the table."""
    truth, folder = synth("roll_into", size=(384, 216), frames=24, views=()), tmp_path / "meshes"
    folder.mkdir()
    size = 1.02 * 2 * truth.load("assets").get("ball").collision[0].size[0]
    ball = Body("sphere", np.array([size])).asset("ball", "dynamic", "ball", folder)[0]
    told = SimpleNamespace(
        dir=truth.dir, load=lambda name: Assets([ball], folder, metric=True) if name == "assets" else truth.load(name)
    )
    made = _tracked(told, tmp_path, (22, 24), only="ball")
    assert made.pos["ball"][4:22, 2] == pytest.approx(size / 2, abs=0.0015)
    assert np.quantile(_off(truth, made, "ball")[0], 0.9) < 1, "px in the picture"


@pytest.mark.parametrize("grain", [None, 1, 5])
def test_what_comes_out_of_a_pipe_is_never_inside_the_table(synth, tmp_path, grain):
    """The pipe has no mask of its own and cuts the outline until frame 8. Two real tennis balls seemed to be up to 65 mm deep in the table then.

    Whether these frames are lost or held on the table hangs on a hair: one grey level in a twentieth of the numbers (`grain`), as another encoder may
    leave them, decides it. Either is right, as long as no place counts as measured that is not true."""
    truth = synth("roll_into", size=(640, 360), views=(), sun=(298, 18))
    clip, masks = truth.load("clip"), truth.load("masks")
    film, ball = clip.read().copy(), masks.mask("ball").copy()
    film[:, 150:240, :110], ball[:, :, :110] = 20, False
    if grain is not None:
        rng = np.random.default_rng(grain)
        off = (rng.random(film.shape) < 0.05) * rng.choice([-1, 1], film.shape)
        film = np.clip(film + off, 0, 255).astype(np.uint8)
    media.write_video(tmp_path / "film.mp4", film, 30)
    dataclasses.replace(clip, video=tmp_path / "film.mp4").save(tmp_path / "clip")
    dataclasses.replace(masks, bits=masks.bits | {"ball": np.packbits(ball, axis=-1)}).save(tmp_path / "masks")
    told = SimpleNamespace(
        dir=lambda name: tmp_path / name if name in ("clip", "masks") else truth.dir(name), load=truth.load
    )
    made, true = _tracked(told, tmp_path, (70, 72), only="ball"), truth.load("poses")
    off, state = made.pos["ball"] - true.pos["ball"], made.state["ball"]
    assert np.nanmin(off[:, 2]) > -0.008
    assert np.isfinite(off[10:, 0]).all() and np.isin(state[6:10], (0, 3)).all()  # tracked or lost
    measured = np.flatnonzero(state[:10] == 0)
    assert np.isfinite(off[measured]).all() and (abs(off[measured]) < 3 * made.sigma("ball")[measured, :3]).all()
    assert np.isnan(off[:10][state[:10] == 3]).all()


def test_what_seems_to_be_inside_the_table_is_lost(synth, tmp_path, monkeypatch):
    """However well its edges fit there. Lengths are shares of the distance to the table: a little too deep is a size or a camera that is a little
    wrong, and deeper than that is something that nobody has told us of."""
    truth = synth("roll_into", size=(384, 216), frames=24, views=())
    true, camera = truth.load("poses"), truth.load("camera")
    unknown = dataclasses.replace(true, pos={"ball": np.full_like(true.pos["ball"], np.nan)})
    deep = SUNK * far_from_table(camera) * np.where(np.isin(np.arange(24), (6, 7, 8)), 1.5, 0.5)

    def seen(follower, _):
        firm = np.eye(12) * 1e6
        sunk = true.pos["ball"] - np.outer(deep, [0, 0, 1])
        pose = lambda f: (sunk[f], true.quat["ball"][f])
        shown = [f for f in range(24) if follower.outline(f) is not None]
        return {f: Place(pose(f), np.zeros(6), firm, firm[:6, :6], 0.1, 1.0) for f in shown}, set()

    monkeypatch.setattr(poses, "followed", seen)
    np.save(tmp_path / "pictures.npy", truth.load("clip").read())
    given = truth.load("clip"), truth.load("masks"), camera, truth.load("assets"), unknown
    rows, _ = poses._one((*given, Shutter(true.exposure_s, true.readout_s), tmp_path / "pictures.npy"), "ball")
    assert [f for f in range(4, 22) if rows[f][3] == poses.LOST] == [6, 7, 8]
    assert all((rows[f][0] is None) == (f in (6, 7, 8)) for f in range(4, 22))


def test_pictures_that_somebody_has_read_are_not_read_again(truth_slide_bounce, monkeypatch):
    """The processes share them, whatever a long clip weighs."""
    clip, masks, camera = (truth_slide_bounce.load(name) for name in ("clip", "masks", "camera"))
    pictures = clip.read()
    monkeypatch.setattr(Clip, "read", lambda *_: pytest.fail("read again"))
    film = Film(clip, masks, camera, 0.03, len(clip) - 1, soft=False, pictures=pictures)
    assert (film.crop(5, 10, 10, 30, 20)[0] == pictures[5, 10:20, 10:30]).all()


def test_no_more_processes_than_the_step_has_cores(monkeypatch):
    """A rented container shows all cores of the machine around it, and each process holds the whole clip."""
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(64))
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert poses._cores() == 4
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: range(2))
    assert poses._cores() == 2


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
