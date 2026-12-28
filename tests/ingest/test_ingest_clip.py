import dataclasses

import cv2
import numpy as np
import pytest

from real2sim.contract import Clip, Refused, call, media
from real2sim.ingest import checks
from real2sim.ingest.modules import clip as ingest


def run(clip, tmp_path, **params):
    clip.save(tmp_path / "in")
    job = call(ingest, {"clip": tmp_path / "in"}, tmp_path / "out", params)
    return Clip.load(tmp_path / "out" / "clip"), job.notes


@pytest.fixture
def still(truth_domino):
    return truth_domino.load("clip")


def test_a_part_is_exactly_the_frames_of_the_whole(still, tmp_path):
    whole, _ = run(still, tmp_path / "whole")
    part, _ = run(still, tmp_path / "part", duration_s=0.7)  # 30 frames per second
    assert len(part) == 21
    assert (part.size, part.first_frame, part.view) == (whole.size, 0, whole.view)
    np.testing.assert_array_equal(part.t, whole.t[:21])
    np.testing.assert_array_equal(part.read(), whole.read()[:21])


def test_a_part_that_starts_later_has_its_own_zero(still, tmp_path):
    part, _ = run(still, tmp_path, start_s=0.5, duration_s=0.5)
    assert (part.first_frame, len(part), part.t[0]) == (15, 15, 0)
    np.testing.assert_array_equal(part.read(0, 1), still.read(15, 16))


@pytest.mark.parametrize(
    ("fps", "seconds", "frames"), [(30, 2.7, 81), (29.97, 1, 30), (25, 1.01, 25), (59.94, 0.5, 30)]
)
def test_a_duration_gives_the_frames_a_player_shows(fps, seconds, frames):
    assert checks.segment(np.arange(300) / fps, 0, seconds) == (0, frames)


def test_more_than_the_video_has_is_refused(still, tmp_path):
    whole, _ = run(still, tmp_path / "all", duration_s=2)
    assert len(whole) == len(still) == 60
    with pytest.raises(Refused, match="clip_too_short"):
        run(still, tmp_path / "more", duration_s=2.1)


def test_a_still_camera_is_measured(still, tmp_path):
    out, notes = run(still, tmp_path, exposure_s=0.015)
    assert out.static_camera is True
    assert out.exposure_s == 0.015
    assert notes["camera_moves_px"] < 0.35


def test_uneven_times_are_kept(still, tmp_path):
    times = still.t.copy()
    times[30:] += 0.02
    out, notes = run(dataclasses.replace(still, t=times), tmp_path)
    np.testing.assert_allclose(out.t, times)
    assert not notes["even_clock"]


def test_a_film_that_plays_slower_than_life_gets_its_true_clock(still, tmp_path):
    """Taken with 1000 pictures a second and stored as 30; `duration_s` is then in the time in which things happened."""
    out, notes = run(still, tmp_path, rate_hz=1000.0, start_s=0.01, duration_s=0.02)
    assert (out.first_frame, len(out)) == (10, 20) and notes["even_clock"]
    np.testing.assert_allclose(out.t, np.arange(20) / 1000)


def test_rounded_times_become_even():
    exact = np.arange(100) / 30
    times, even = checks.steady_times(np.round(exact, 3))
    assert even
    np.testing.assert_allclose(times, exact, atol=1e-3)
    np.testing.assert_allclose(np.diff(times), np.diff(times)[0], rtol=1e-9)


@pytest.mark.parametrize(
    ("video", "size"), [((3840, 2160), (1280, 720)), ((1080, 1920), (720, 1280)), ((384, 216), (384, 216))]
)
def test_working_size(video, size):
    assert checks.working_size(*video, 720) == size
    assert checks.working_size(*video, 720, enlarge=True) == (size if min(video) > 720 else (1280, 720))


def test_a_small_film_is_brought_to_the_grid_of_a_large_one(still, tmp_path):
    """So a place in px that somebody read off the large film means the same in a small one of the same view."""
    wide, high = still.size
    assert run(still, tmp_path / "small", height=2 * high)[0].size == still.size
    out, _ = run(still, tmp_path / "enlarged", height=2 * high, enlarge=True)
    assert out.size == (2 * wide, 2 * high) and out.read(0, 1).shape == (1, 2 * high, 2 * wide, 3)


def film(frames, tmp_path):
    media.write_video(tmp_path / "film.mp4", frames, 30)
    return Clip(tmp_path / "film.mp4", frames.shape[2:0:-1], np.arange(len(frames)) / 30)


def test_a_moving_camera_is_refused(still, tmp_path):
    frames = still.read()
    moved = np.stack([np.roll(frame, i // 15, axis=1) for i, frame in enumerate(frames)])  # 1 px every half second
    with pytest.raises(Refused, match="moving_camera"):
        run(film(moved, tmp_path), tmp_path)


def test_a_patterned_thing_that_crosses_a_plain_table_is_no_camera_that_moves(truth_stack_push, tmp_path):
    """The bracket is nearly all that has edges in two directions: once it goes, nobody can tell that the camera stands."""
    out, notes = run(truth_stack_push.load("clip"), tmp_path)
    assert out.static_camera is None and np.isnan(notes["camera_moves_px"])


def test_a_still_camera_before_a_scene_in_which_nearly_everything_moves(tmp_path):
    """All that has texture is a cushion that is pushed, but for the edge of the table. A box says where that is."""
    grain = cv2.GaussianBlur(np.random.default_rng(0).normal(0, 60, (180, 340, 1)).astype(np.float32), (0, 0), 1.5)
    picture = np.full((216, 384, 3), 150, np.float32)
    picture[190:, 12:360] = 70  # the table, two of its corners in view
    frames = []
    for n in range(30):
        frame = picture.copy()
        frame[4:184, 6 + n // 10 : 346 + n // 10] += 4 * grain[..., None]
        frames.append(frame.clip(0, 255).astype(np.uint8))
    clip = film(np.stack(frames), tmp_path)
    with pytest.raises(Refused, match="moving_camera"):
        run(clip, tmp_path / "all")
    corners = [[4, 186, 40, 212], [340, 186, 376, 212]]
    out, notes = run(clip, tmp_path / "held", still_in=corners)
    assert out.static_camera is True and notes["camera_moves_px"] < 0.1
    slid = film(np.stack([np.roll(frame, n // 20, axis=1) for n, frame in enumerate(frames)]), tmp_path)
    with pytest.raises(Refused, match="moving_camera"):
        run(slid, tmp_path / "slid", still_in=corners)
    with pytest.raises(Refused, match="nothing_to_hold"):
        run(clip, tmp_path / "plain", still_in=[[100, 186, 200, 212]])  # one straight edge
    with pytest.raises(ValueError, match="do not all lie in the picture"):
        run(clip, tmp_path / "beside", still_in=[[300, 186, 400, 212]])


def test_a_later_step_may_find_out_whether_the_camera_stands(still, tmp_path):
    """A car fills the film, and nobody may look into it for a corner of the hall."""
    frames = np.stack([np.roll(frame, 3 * k, axis=1) for k, frame in enumerate(still.read(0, 10))])
    with pytest.raises(Refused, match="moving_camera"):
        run(film(frames, tmp_path), tmp_path / "bare")
    out, notes = run(film(frames, tmp_path), tmp_path / "later", still_by="the step that knows the car")
    assert out.static_camera is None and notes["camera_checked_by"] == "the step that knows the car"
    assert "camera_moves_px" not in notes


def test_somebody_may_say_why_the_camera_stands(still, tmp_path):
    """What shakes by a pixel is a holder that lets go. A camera in a hand cannot be explained away."""
    frames, why = still.read(0, 20), "the holder shakes when it lets go"
    shaken = film(np.stack([np.roll(f, k > 10, 1) for k, f in enumerate(frames)]), tmp_path)
    with pytest.raises(Refused, match="moving_camera"):
        run(shaken, tmp_path / "bare")
    out, notes = run(shaken, tmp_path / "told", still_because=why)
    assert out.static_camera and notes["camera_stands_because"] == why and 0.5 < notes["camera_moves_px"] < 1.5
    assert "camera_stands_because" not in run(still, tmp_path / "still", still_because=why)[1], (
        "there it had nothing to explain"
    )
    carried = film(np.stack([np.roll(f, 6 * (k > 10), 1) for k, f in enumerate(frames)]), tmp_path)
    with pytest.raises(Refused, match="moving_camera"):
        run(carried, tmp_path / "carried", still_because=why)


def test_repeated_frames_are_refused(still, tmp_path):
    frames = still.read()[30:]  # the blocks fall here
    with pytest.raises(Refused, match="repeated_frames"):
        run(film(frames[np.arange(len(frames)) // 2 * 2], tmp_path), tmp_path)


def test_the_hold_out_mark_stays(still, tmp_path):
    out, _ = run(dataclasses.replace(still, holdout=True), tmp_path, duration_s=1)
    assert out.holdout
