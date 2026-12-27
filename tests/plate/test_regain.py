"""The colours of a second take."""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from real2sim.contract import Appearance, Light, Material, Refused, call, geom, media
from real2sim.plate.modules import regain

GAINS = np.array([0.97, 1.02, 1.05])
START = 8  # frames in which nothing has moved yet


@pytest.fixture(scope="module")
def second(truth_domino_take2, tmp_path_factory):
    """The start of the second take through a camera with other gains. Hardly compressed: at the usual quality the codec
    alone shifts the colour of a flat wall by up to 1 %."""
    folder = tmp_path_factory.mktemp("take2")
    pictures = sorted(truth_domino_take2.load("frames").images.glob("*.png"))[:START]
    light = np.stack([geom.srgb_to_linear(np.asarray(Image.open(p)) / 255) for p in pictures]) * GAINS
    film = np.round(np.clip(geom.linear_to_srgb(light), 0, 1) * 255).astype(np.uint8)
    media.write_video(folder / "take2.mp4", film, 30.0, crf=4)
    clip, masks = truth_domino_take2.load("clip"), truth_domino_take2.load("masks")
    replace(clip, video=folder / "take2.mp4", t=clip.t[:START]).save(folder / "clip")
    bits = {name: b[:START] for name, b in masks.bits.items()}
    replace(masks, frames=masks.frames[:START], bits=bits).save(folder / "masks")
    return {"clip": folder / "clip", "masks": folder / "masks"}


@pytest.fixture(scope="module")
def look(truth_domino, tmp_path_factory):
    folder = tmp_path_factory.mktemp("look")
    known = truth_domino.load("appearance")
    camera = replace(known.camera, gain=[1.1, 1.0, 0.9], psf_px=0.4, focus_m=0.42, aperture_m=0.004)
    materials = {"support": Material(roughness=0.45), "stick/wood": Material(base_color=[0.4, 0.3, 0.2])}
    lamps = [Light("area", [1.0, 2.0, 3.0]), Light("world", [0.1, 0.1, 0.1])]
    return replace(known, camera=camera, materials=materials, lights=lamps).save(folder / "appearance")


def test_gives_back_the_gains_and_changes_nothing_else(second, look, tmp_path):
    job = call(regain, {**second, "appearance": look}, tmp_path)
    old, new = Appearance.load(look), Appearance.load(tmp_path / "appearance")
    assert np.array(job.notes["gains"]) == pytest.approx(GAINS, rel=0.005)
    factor = np.array(new.camera.gain) / old.camera.gain
    assert factor == pytest.approx(GAINS, rel=0.005)
    assert np.allclose(new.plate, old.plate * factor, rtol=1e-6, atol=0) and new.plate.dtype == old.plate.dtype
    assert replace(new.camera, gain=old.camera.gain) == old.camera
    for f in fields(Appearance):
        if f.name not in ("camera", "plate"):
            a, b = getattr(old, f.name), getattr(new, f.name)
            if isinstance(a, Path):
                a, b = ({p.name: p.read_bytes() for p in folder.iterdir()} for folder in (a, b))
            assert np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b, f.name


def test_reads_only_the_frames_it_is_told(second, look, truth_domino_take2, tmp_path):
    whole = {name: truth_domino_take2.dir(name) for name in ("clip", "masks")}
    with pytest.raises(Refused, match="things_move"):
        call(regain, {**whole, "appearance": look}, tmp_path / "all")
    call(regain, {**whole, "appearance": look}, tmp_path / "start", {"frames": [0, START]})
    with pytest.raises(Refused, match="no_such_frames"):
        call(regain, {**second, "appearance": look}, tmp_path / "short", {"frames": [0, START + 1]})


def test_refuses_without_a_plate(second, truth_domino, tmp_path):
    bare = replace(truth_domino.load("appearance"), plate=None, plate_count=None).save(tmp_path / "bare")
    with pytest.raises(Refused, match="no_plate"):
        call(regain, {**second, "appearance": bare}, tmp_path / "out")
