"""The first plate against the truth of the synthetic domino."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import Refused, call, geom
from real2sim.plate.background import LUMA, background, union
from real2sim.plate.modules import build


def levels(light: np.ndarray) -> np.ndarray:
    return np.clip(geom.linear_to_srgb(light), 0, 1) * 255


@pytest.fixture(scope="module")
def made(truth_domino, tmp_path_factory):
    inputs = {name: truth_domino.dir(name) for name in ("clip", "masks", "poses")}
    out = tmp_path_factory.mktemp("plate")
    job = call(build, inputs, out)
    return build.outputs["appearance"].load(out / "appearance"), job.notes


def test_shows_the_scene_without_things(made, truth_domino):
    look, _ = made
    truth = truth_domino.load("appearance")
    apart = (look.camera.to_display(look.plate) - truth.camera.to_display(truth.plate)) * 255
    apart = apart[look.plate_count >= 5]
    brightness = np.abs(apart @ LUMA)
    assert np.median(brightness) < 1 and np.quantile(brightness, 0.95) < 3
    assert np.median(np.abs(apart)) < 1


def test_count_is_of_frames_that_show_the_pixel(made, truth_domino):
    look, notes = made
    masks = truth_domino.load("masks")
    shown = (~union(masks, "dynamic", "driver")).sum(0)
    assert (look.plate_count <= shown).all()
    assert (look.plate_count[shown == 0] == 0).all()
    assert notes["never_seen"] == pytest.approx((look.plate_count == 0).mean(), abs=1e-3)
    assert notes["largest_hardly_seen"][0]["pixels"] > 100


def test_the_plate_is_in_the_numbers_of_the_scene(made, truth_domino):
    look, _ = made
    assert look.camera.colors == geom.P3_TO_SRGB
    recorded = background(truth_domino.load("clip").read(), truth_domino.load("masks")).light
    assert np.abs(look.camera.to_display(look.plate) * 255 - levels(recorded)).max() < 0.1


def test_refuses_colors_it_does_not_know(truth_domino, tmp_path):
    inputs = {name: truth_domino.dir(name) for name in ("clip", "masks", "poses")}
    with pytest.raises(Refused, match="unknown_colors"):
        call(build, inputs, tmp_path, {"colors": "rec2020"})


def test_timing_comes_from_the_poses(made):
    look, notes = made
    assert (look.camera.shutter_s, look.camera.readout_s) == (0.015, 0.030)
    assert notes["timing_from"] == {"shutter_s": "poses", "readout_s": "poses"}


def test_refuses_without_a_shutter(truth_domino, tmp_path):
    clip = replace(truth_domino.load("clip"), exposure_s=None).save(tmp_path / "clip")
    with pytest.raises(Refused, match="no_shutter"):
        call(build, {"clip": clip, "masks": truth_domino.dir("masks")}, tmp_path / "out")


def test_a_steady_shift_of_exposure_leaves_no_trace(truth_domino_simple):
    clip, masks = truth_domino_simple.load("clip"), truth_domino_simple.load("masks")
    film = clip.read()
    steady = background(film, masks)
    brighter = np.linspace(1.0, 1.1, len(film))
    shifted = np.stack(
        [levels(geom.srgb_to_linear(f / 255) * g).round().astype(np.uint8) for f, g in zip(film, brighter)]
    )
    drifted = background(shifted, masks)
    assert drifted.gain[-1] / drifted.gain[0] == pytest.approx(1.1, abs=0.004)
    assert np.quantile(np.abs(levels(drifted.light) - levels(steady.light))[steady.count >= 5], 0.95) < 1.5
