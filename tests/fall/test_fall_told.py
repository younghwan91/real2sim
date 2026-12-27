"""What is read from a run. The engine is not in here: a run is made by hand, so that everything about it is known."""

import json

import numpy as np
import pytest

from real2sim.contract import geom
from real2sim.fall import told

FPS, T0, READOUT = 30.0, 2.9, 0.0305


def frame_of(camera, t, row):
    return (t - (row / 720 - 0.5) * READOUT) * FPS


def test_what_falls_is_read_off_as_a_film_shows_it(two_pillows, camera, by_hand):
    roll, moved, did = by_hand(two_pillows)
    got = told.tell(two_pillows, roll, moved, did, camera, READOUT, [95, 239])
    n = got["numbers"]
    touch = T0 + np.sqrt(2 * (0.4 - 0.0335 - 0.15) / geom.GRAVITY)
    row = camera.project(np.array([[-0.25, 0.7, 0.1835]]))[0][0, 1]
    assert n["ball:touch_frame"] == pytest.approx(frame_of(camera, touch, row), abs=0.1)
    assert n["ball:touch_px_y"] == pytest.approx(row, abs=3)
    assert n["ball:touch_speed"] == pytest.approx(np.sqrt(2 * geom.GRAVITY * 0.2165), abs=0.05)
    assert n["ball:fell_m"] == pytest.approx(0.4 - 0.0335 - 0.15, abs=0.006)  # from rest
    assert n["ball:deepest_m"] == pytest.approx(0.04, abs=0.006)
    assert n["ball:deepest_frame"] - n["ball:touch_frame"] == pytest.approx(0.03 * FPS, abs=0.15)
    assert n["ball:rebound_m"] == pytest.approx(0.12, abs=0.003)  # from the bottom of the dent
    assert n["ball:rebound_over_touch_m"] == pytest.approx(0.08, abs=0.006)
    assert (n["ball:hops"], n["ball:rebounds"], n["ball:rests"]) == (2, 1, 1)
    assert n["ball:rest_z"] == pytest.approx(0.1715)
    assert [n[f"ball:{k}"] for k in ("on_left", "on_right", "in_the_gap", "fallen_off")] == [1, 0, 0, 0]
    assert [n[f"block:{k}"] for k in ("on_left", "on_right", "in_the_gap", "fallen_off")] == [0, 1, 0, 0]
    # its long side was upright and it has fallen over by 90 degrees about y: now the side that looked along x looks up
    assert [n[f"block:{k}"] for k in ("lies_flat", "lies_on_its_edge", "stands")] == [1, 0, 0]
    assert n["block:rest_lean_deg"] == pytest.approx(0, abs=0.1)
    assert set(told.NUMBERS) >= {k.partition(":")[2] for k in n}  # every number says what it is
    json.dumps(told.plain(got), allow_nan=False)


def test_the_pillows_line_against_the_wall_goes_down_and_one_slides(two_pillows, camera, by_hand):
    roll, moved, did = by_hand(two_pillows)
    n = told.tell(two_pillows, roll, moved, did, camera, READOUT, [87, 93])
    n, crests = n["numbers"], n["crests"]
    # its back edge ends it against the wall, and at the sides the edges that come nearer, where a centimetre is more
    back, front = (camera.project(np.array([[-0.26, y, 0.15], [-0.26, y, 0.14]]))[0][:, 1] for y in (1.0, 0.4))
    assert back[1] - back[0] < n["left:crest_down_px"] < front[1] - front[0]
    middle = int(np.abs(told.columns(camera) - camera.project(np.array([[-0.26, 1.0, 0.15]]))[0][0, 0]).argmin())
    before, now = (crests["left"][f][middle] for f in ("87", "93"))
    down = np.exp(-(((93 / FPS - roll.contacts[0]["t"]) / 0.1) ** 2))
    assert before == pytest.approx(back[0], abs=0.2)
    assert now - before == pytest.approx(down * (back[1] - back[0]), abs=0.2)
    assert n["left:crest_down_frame"] == pytest.approx(n["ball:touch_frame"], abs=0.7)
    assert n["left:crest_down_at_the_end_px"] < 0.2
    assert n["right:shift_x_m"] == pytest.approx(0.02)
    assert n["left:largest_shift_m"] == 0


def test_steep_ends_of_a_pillow_say_nothing_about_its_height():
    x = np.arange(128) * 10.0
    round_ = 450 + 0.0012 * (x - 640) ** 2  # steeper than 0.5 beyond 208 px from the middle
    aside = 450 + 0.0012 * (x - 646) ** 2  # it only slides by 6 px
    down = told.lowered(np.array([round_, aside, round_ + 3]))
    assert np.isfinite(down[0]).sum() == 41
    assert down[1].max() < 3.1  # and not the 9 px of its ends
    assert down[2].max() == pytest.approx(3)
    aside[70] += 40  # one fold in one column
    assert told.lowered(np.array([round_, aside]))[1].max() < 3.1


def test_a_thing_that_leaves_the_pillows_has_no_last_place(two_pillows, camera, by_hand):
    roll, moved, did = by_hand(two_pillows)
    gone = {
        "carried_by": {"ball": [], "block": ["right"]},
        "left": {"ball": True, "block": False},
        "last_touch_s": {"ball": 3.75},
    }
    n = told.tell(two_pillows, roll, moved, did | gone, camera, READOUT, [95])["numbers"]
    assert (n["ball:fallen_off"], n["ball:on_left"], n["ball:rests"]) == (1, 0, 0)
    assert n["ball:leaves_frame"] == pytest.approx(3.75 * FPS, abs=0.5)
    assert np.isnan([n["ball:rest_px_x"], n["ball:rest_frame"], n["ball:moves_y"]]).all()
    assert n["ball:rebound_m"] == pytest.approx(0.12, abs=0.003)  # what came before is told
    assert np.isnan(n["block:leaves_frame"])


def test_a_run_that_ends_in_the_air_is_no_fall_off_the_pillows(two_pillows, camera, by_hand):
    roll, moved, did = by_hand(two_pillows)
    n = told.tell(two_pillows, roll, moved, did | {"carried_by": {"ball": [], "block": []}}, camera, READOUT, [95])[
        "numbers"
    ]
    assert (n["ball:fallen_off"], n["ball:rests"]) == (0, 0)
    assert np.isnan(n["ball:leaves_frame"])
    assert n["ball:rebound_m"] == pytest.approx(0.12, abs=0.003)
    assert n["left:crest_moves_before_px"] > 5  # this pillow is dented before the ball is there, and that is told


def test_an_outline_stands_where_the_thing_is_when_its_rows_are_exposed(camera):
    still = lambda t: (np.tile([0.1, 0.7, 0.3], (len(t), 1)), np.tile([1.0, 0, 0, 0], (len(t), 1)))
    ring = np.array(told.outline(camera, np.array([0.067]), still, 3.0, READOUT))
    middle = camera.project(np.array([[0.1, 0.7, 0.3]]))[0][0]
    far = np.linalg.norm(np.array([0.1, 0.7, 0.3]) - camera.T()[:3, 3])
    np.testing.assert_allclose(np.linalg.norm(ring - middle, axis=1), 1070 * 0.0335 / far, rtol=0.06)
    falls = lambda t: (
        np.stack([0 * t + 0.1, 0 * t + 0.7, 0.3 - 2.0 * (t - 3.0)], 1),
        np.tile([1.0, 0, 0, 0], (len(t), 1)),
    )
    size = np.array([0.0146, 0.0245, 0.075])
    shape = np.array(told.outline(camera, size, falls, 3.0, READOUT))
    low = shape[shape[:, 1].argmax()]
    when = 3.0 + (low[1] / 720 - 0.5) * READOUT
    corners = np.array(
        [[0.1 + a, 0.7 + b, 0.3 - 2.0 * (when - 3.0) - 0.0375] for a in (-0.0073, 0.0073) for b in (-0.01225, 0.01225)]
    )
    assert np.linalg.norm(camera.project(corners)[0] - low, axis=1).min() < 0.3
    assert len(shape) <= 8


def test_the_spread_is_told_for_all_runs_and_for_each_set():
    sets, rng = ["best", *["layer"] * 30, *["even"] * 10], np.random.default_rng(1)
    dent = [0.04, *rng.normal(0.05, 0.01, 30), *rng.normal(0.03, 0.002, 10)]
    runs = [{"ball:deepest_m": x, "ball:stands": float(x > 0.04), "ball:rest_frame": np.nan} for x in dent]
    runs[3] = {}  # it gave up
    table = told.spread(runs, sets)
    assert table["ball:deepest_m"]["best"] == 0.04
    assert table["ball:deepest_m"]["even"]["median"] == pytest.approx(0.03, abs=0.002)
    there = np.delete(dent[1:31], 2)
    np.testing.assert_allclose(table["ball:deepest_m"]["layer"]["68"], np.quantile(there, [0.16, 0.84]), atol=1e-4)
    np.testing.assert_allclose(table["ball:deepest_m"]["layer"]["95"], np.quantile(there, [0.025, 0.975]), atol=1e-4)
    assert table["ball:deepest_m"]["all"]["runs"] == 39
    assert 0.7 < table["ball:stands"]["layer"]["share"] < 1
    assert table["ball:rest_frame"] == {"best": None, "all": {"runs": 0}, "layer": {"runs": 0}, "even": {"runs": 0}}


def test_the_spread_is_shared_out_to_what_caused_it():
    rng, found = np.random.default_rng(0), []
    for _ in range(20):
        a, b, c = rng.normal(size=(40, 2)), rng.normal(size=(40, 1)), rng.normal(size=(40, 4))
        y = 3 * a[:, 0] + 2 * b[:, 0] + rng.normal(size=40)  # 9 : 4 : 0, and 1 that nobody explains
        y[5] = np.nan
        found.append(told.shares(y, {"layer": a, "litres": b, "start": c}))
    mean = {k: np.mean([f[k] for f in found]) for k in found[0]}
    assert mean["layer"] == pytest.approx(9 / 14, abs=0.06)
    assert mean["litres"] == pytest.approx(4 / 14, abs=0.06)
    assert abs(mean["start"]) < 0.04
    assert mean["left"] == pytest.approx(1 / 14, abs=0.04)
    assert told.shares(np.ones(40), {"a": np.ones((40, 1))}) is None
