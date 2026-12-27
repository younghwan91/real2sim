"""Blur and noise against known values."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import CameraProfile, geom, look
from real2sim.plate.background import rest_windows
from real2sim.plate.edges import measure
from real2sim.plate.grain import grain
from real2sim.plate.lens import blur_of, edges_at_rest, profile
from real2sim.synth.generate import LOOK

SMALL = (384, 216)


def sigma(noise: list[float]) -> np.ndarray:
    """The spread of the noise in the dark, on the table and on the wall."""
    return np.sqrt(np.array([0.005, 0.1, 0.4]) * noise[0] + noise[1])


@pytest.mark.parametrize("psf", [0.6, 1.0, 1.5])
def test_blur_of_edges_at_rest(synth, psf):
    truth = synth("domino", size=SMALL, frames=10, views=(), camera=replace(LOOK, psf_px=psf))
    masks = truth.load("masks")
    found = edges_at_rest(truth.load("clip").read(), masks, rest_windows(masks))
    assert blur_of([edge for _, _, edge in found]) == pytest.approx(psf, abs=0.1)


def test_an_edge_across_the_pixels():
    y, x = np.mgrid[:80, :80] + 0.5
    side = (x - 40) * np.cos(0.4) + (y - 40) * np.sin(0.4)
    light = np.where((side < 0)[..., None], [0.4, 0.3, 0.2], [0.03, 0.05, 0.1])
    fine = np.repeat(np.repeat(light, 1, 0), 1, 1)
    picture = np.clip(geom.linear_to_srgb(look.blur(fine, 1.3)), 0, 1) * 255
    along = np.array([-np.sin(0.4), np.cos(0.4)])
    edge = measure(picture, 40 - 20 * along + 0.7, 40 + 20 * along + 0.7)
    assert edge.error < 0.03 and edge.sigma == pytest.approx(1.3, abs=0.1)


def test_noise_that_flickers(truth_domino):
    masks = truth_domino.load("masks")
    made, _ = profile(truth_domino.load("clip").read(), masks, rest_windows(masks))
    truth = truth_domino.load("appearance").camera
    assert not made.noise_frozen
    assert sigma(made.noise) == pytest.approx(sigma(truth.noise), rel=0.1)
    assert made.noise_corr_px == 0


def test_noise_that_the_codec_holds_still():
    y, x = np.mgrid[:240, :320] / 320
    light = np.stack([0.02 + 0.5 * x, 0.03 + 0.4 * y, 0.05 + 0.2 * x * y], -1).astype(np.float32)
    known = CameraProfile(noise=[1.5e-4, 1e-6], noise_corr_px=0.8)
    picture = np.round(known.to_display(light + look.noise(light, known, 3)) * 255).astype(np.uint8)
    everywhere = np.ones(light.shape[:2], bool)
    found = grain(np.stack([picture] * 8), everywhere, range(8), {4: everywhere})
    assert found.frozen and found.held == 1
    assert sigma(found.noise) == pytest.approx(sigma(known.noise), rel=0.1)
    assert found.corr_px == pytest.approx(0.8, abs=0.1)
