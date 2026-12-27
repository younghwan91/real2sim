"""The plate is found again from pictures with shadows and mirror images in them."""

import numpy as np
import pytest

from real2sim.contract import Appearance, CameraProfile
from real2sim.contract.look import Layers, behind, blur
from real2sim.light import clean

SIZE = (72, 96)  # height, width


def smooth(seed: int, low: float, high: float) -> np.ndarray:
    field = blur(np.random.default_rng(seed).random((*SIZE, 3)), 4.0)
    return low + (high - low) * (field - field.min()) / np.ptp(field)


def scene(strength: float, seed: int = 0, psf: float = 0.6) -> tuple[Appearance, Layers]:
    """A plate, and layers whose mirror light is `strength` times the plate where nothing stands in the way."""
    look = Appearance(
        {},
        [],
        CameraProfile(psf_px=psf, vignette=[-0.1, 0, 0]),
        smooth(seed, 0.02, 0.5).astype(np.float32),
        np.ones(SIZE),
    )
    before = look.plate * strength * smooth(seed + 1, 0.8, 1.2)
    layers = Layers(color=np.zeros((*SIZE, 3)), alpha=np.zeros(SIZE), lit=smooth(seed + 2, 0.3, 1.0), open=np.ones((*SIZE, 3)),
                    gloss0=before, gloss1=before * smooth(seed + 3, 0.3, 1.6))  # fmt: skip
    return look, layers


@pytest.mark.parametrize("strength", [0.0, 0.2, 1.0, 3.0])
def test_undone_is_the_inverse_of_behind(strength):
    """At 3 the mirror light is stronger than the plate everywhere, at 1 in about half of the pixels."""
    look, layers = scene(strength)
    plate, left = clean.undone(behind(layers, look), layers, look.camera)
    assert np.isfinite(plate).all() and left.min() > clean.DARK
    np.testing.assert_allclose(plate, look.plate, rtol=2e-3)


def test_what_a_thing_hides_from_a_mirror_is_not_guessed():
    """A dark mirror whose light is all but gone says nothing about itself."""
    look, layers = scene(3.0, psf=0.0)
    layers.gloss1[:, 40:] = 0.02 * layers.gloss0[:, 40:]
    plate, left = clean.undone(behind(layers, look), layers, look.camera)
    assert np.isnan(plate[:, 40:]).all() and (left[:, 40:] < clean.DARK).all()
    np.testing.assert_allclose(plate[:, :40], look.plate[:, :40], rtol=2e-3)


def test_a_hole_keeps_the_grain_of_the_old_plate_at_the_brightness_around():
    y, x = np.mgrid[:200, :400]
    table = (0.2 + 0.1 * x / 400 + 0.05 * np.sin((x + 0.4 * y) * 0.5))[..., None] * [1.0, 0.7, 0.4]
    known = np.ones(table.shape[:2], bool)
    known[70:130, 150:220] = False
    found = clean._filled(np.where(known[..., None], table, 0).astype(np.float32), 0.8 * table, known)
    np.testing.assert_allclose(found, table, rtol=0.03)
