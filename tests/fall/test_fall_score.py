"""A film that is drawn from a run made by hand, scored against what other runs said about it."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from real2sim.fall import score, told

FPS, READOUT, LENS = 30.0, 0.0305, (1070.0, 640.0, 360.0)


def drawn(outline):
    picture = Image.new("1", (1280, 720))
    ImageDraw.Draw(picture).polygon([(x - 0.5, y - 0.5) for x, y in outline], fill=1)
    return np.array(picture)


@pytest.fixture
def film(two_pillows, camera, by_hand):
    """Masks of both things in the frames 89 to 129, the undisturbed fall, and what is true of the run."""
    roll, moved, did = by_hand(two_pillows)
    numbers = told.tell(two_pillows, roll, moved, did, camera, READOUT, [95])["numbers"]
    frames, last, shown, free = np.arange(89, 130), float(roll.t[-1]), {}, {}
    for i, size in (("ball", np.array([0.067])), ("block", np.array([0.0146, 0.0245, 0.075]))):
        at = lambda t, i=i: roll.at(i, np.minimum(t, last))
        shown[i] = np.stack([drawn(told.outline(camera, size, at, f / FPS, READOUT)) for f in frames])
        p = two_pillows.pos0[i]
        z = lambda t, p=p: p[2] - 9.81 * (t - two_pillows.t0) ** 2 / 2
        rows = {}
        for f in range(89, 98):
            when = f / FPS
            for _ in range(4):
                uv = camera.project(np.array([[p[0], p[1], z(when)]]))[0][0]
                when = f / FPS + (uv[1] / 720 - 0.5) * READOUT
            rows[str(f)] = uv.tolist()
        free[i] = rows
    return frames, shown, free, numbers


def test_a_ball_is_found_behind_a_pillow(film):
    _, shown, _, numbers = film
    whole, middle = shown["ball"][-1], np.array([numbers["ball:rest_px_x"], numbers["ball:rest_px_y"]])
    np.testing.assert_allclose(score.ball(whole, 52.0, LENS), middle, atol=0.6)
    hidden = whole.copy()
    hidden[int(middle[1] + 10) :] = False  # the pillow hides 40 % of it
    np.testing.assert_allclose(score.ball(hidden, 52.0, LENS), middle, atol=1.5)


@pytest.mark.parametrize("thing", ["ball", "block"])
def test_the_masks_say_what_the_run_did(film, thing):
    frames, shown, free, numbers = film
    radius = 52.0 if thing == "ball" else None
    got = score.events(frames, score.track(shown[thing], radius, LENS), free[thing], FPS)
    true = {k: numbers[f"{thing}:{k}"] for k in score.WORDS}
    assert got["touch_frame"] == pytest.approx(true["touch_frame"], abs=0.5)
    assert got["deepest_frame"] == pytest.approx(true["deepest_frame"], abs=0.6)
    assert got["rebound_frame"] == pytest.approx(true["rebound_frame"], abs=0.6)
    assert got["rest_frame"] == pytest.approx(true["rest_frame"], abs=1.5)
    for k in ("deepest_px_y", "rebound_px_y", "rest_px_x", "rest_px_y"):
        assert got[k] == pytest.approx(true[k], abs=7), k
    assert (got["rests"], got["rebounds"]) == (1, 1)


def test_the_film_is_held_against_the_drawn_runs():
    runs = [{"did": None}, *({"did": {"ball:rest_px_x": float(x)}} for x in range(400, 440))]
    bands = {"median": 419.5, "68": [406.2, 432.8], "95": [401.0, 438.0]}
    said = {"runs": runs, "answers": {"ball": {"rest_px_x": {"all": bands}, "rests": {"all": {"share": 0.9}}}}}
    got = score.compare(said, {"ball": {"rest_px_x": 436.0, "rests": 0.0}})
    assert got["ball:rest_px_x"] == {"film": 436.0, "median": 419.5, "in_68": False, "in_95": True, "lower": 0.9}
    assert got["ball:rests"] == {"film": 0.0, "agree": 0.1}
