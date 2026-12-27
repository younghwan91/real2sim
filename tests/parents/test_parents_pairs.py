"""The pairs cut from the page of Narcissus: exactly the pixels of the video on both sides, and nothing that tells them apart."""

from __future__ import annotations

import json

import numpy as np
import pytest

from real2sim.contract import Clip, Frames, media
from real2sim.evaluate.video import same_moments
from real2sim.parents.pairs import CUTS, Cut, cut, fine_detail, in_step, note

FRAMES, LATE = 40, 3


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    """A made-up video of the page: a square that moves on noise, the simulated side `LATE` frames behind, under a bar."""
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.integers(0, 16, FRAMES + LATE))
    pictures = []
    for k in range(FRAMES):
        picture = np.zeros((120, 2 * 160, 3), np.uint8)
        for side, moment in ((0, k + LATE), (1, k)):
            pane = rng.integers(90, 110, (100, 160, 3), dtype=np.uint8)
            x = int(path[moment]) % 130
            pane[30:60, x : x + 30] = (220, 40, 40) if side else (200, 60, 30)
            picture[20:, 160 * side : 160 * (side + 1)] = pane
        pictures.append(picture)
    folder = tmp_path_factory.mktemp("page")
    media.write_video(folder / "both.mp4", np.stack(pictures), 25)
    made_up = {"scene": "s", "shows": "a square", "view": "front", "source": "both.mp4"}
    places = {"real": (0, 20), "simulated": (160, 20), "size": (160, 100), "box": (0, 0, 160, 100)}
    cuts = [
        Cut("whole", **made_up, **places, moments=(0, 10, 20, 39)),
        Cut("piece", **made_up, **places, moments=(12, 15, 20, 29), frames=(10, 30)),
    ]
    cut(folder / "both.mp4", cuts, folder / "pairs")
    for it in cuts:
        note(it, folder / "both.mp4", folder / "pairs" / it.name)
    return folder


@pytest.mark.parametrize(("name", "first", "stop"), [("whole", 0, FRAMES), ("piece", 10, 30)])
def test_both_sides_are_the_pixels_of_the_video(page, name, first, stop):
    video = media.read_video(page / "both.mp4", None, first, stop)
    clip, frames = Clip.load(page / "pairs" / name / "clip"), Frames.load(page / "pairs" / name / "frames")
    assert len(clip) == len(frames.t) == stop - first
    np.testing.assert_array_equal(clip.read(), video[:, 20:, :160])
    np.testing.assert_array_equal(frames.read(), video[:, 20:, 160:])
    np.testing.assert_array_equal(same_moments(clip, frames), np.arange(stop - first))


def test_a_pair_says_what_it_is(page):
    about = json.loads((page / "pairs/piece/pair.json").read_text())
    assert about["moments"] == [2, 5, 10, 19]  # frames of the piece, not of the video
    assert (about["source"]["codec"], about["source"]["frames"], about["frames"]) == ("h264", FRAMES, 20)
    assert 0 < about["source"]["bits_per_pixel"] < 24


def test_the_later_side_is_found(page):
    about = json.loads((page / "pairs/whole/pair.json").read_text())
    assert about["in_step"]["lag_frames"] == LATE
    assert about["in_step"]["rank_correlation"] > 0.6  # the noise shuffles the ranks of small steps
    assert in_step(np.ones(30), np.ones(30)) == (0, 0.0)  # nothing moves


def test_one_jolt_does_not_decide_the_lag():
    motion = np.random.default_rng(2).uniform(0, 1, 200)
    real, simulated = motion.copy(), motion.copy()
    real[150], simulated[138] = 50, 50  # the plush animal falls 12 frames earlier in the simulation, the arm is in step
    assert in_step(real, simulated)[0] == 0


def test_a_blown_up_picture_has_less_detail():
    sharp = np.random.default_rng(1).uniform(0, 255, (64, 64)).astype(np.float32)
    blown_up = np.kron(sharp[::2, ::2], np.ones((2, 2), np.float32))
    assert fine_detail(blown_up) < 0.7 * fine_detail(sharp)


def test_the_ten_pairs():
    assert len(CUTS) == len({it.name for it in CUTS}) == 10
    assert len({it.scene for it in CUTS}) == 8
    shown = set()
    for it in CUTS:
        x, y, width, height = it.box
        assert width <= 640 and height <= 480 and x + width <= it.size[0] and y + height <= it.size[1]
        assert not any(value % 2 for value in (*it.box, *it.size, *it.real, *it.simulated))
        first, stop = it.frames
        assert list(it.moments) == sorted(set(it.moments)) and first <= it.moments[0]
        assert stop is None or it.moments[-1] < stop
        pictures = {(it.source, it.real, k) for k in it.moments}
        assert len(pictures) == 4 and not pictures & shown  # a picture that comes back gives its side away
        shown |= pictures
