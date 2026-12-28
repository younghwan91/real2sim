"""The whole step `crash.hall.build` on a made-up film: a car runs into a wall under lamps that hang elsewhere than the table says."""

import hall_toys as toys
import numpy as np
import pytest

from real2sim.contract import Appearance, Clip, call, media
from real2sim.crash.hall import room
from real2sim.crash.hall.modules import build

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    folder, true = tmp_path_factory.mktemp("hall"), toys.Film()
    media.write_video(folder / "film.mp4", iter(true.film()), 30.0, crf=1)
    Clip(folder / "film.mp4", toys.SIZE, true.camera.t).save(folder / "clip")
    true.camera.save(folder / "camera"), true.car.save(folder / "structure"), true.impact.save(folder / "impact")
    inputs = {name: folder / name for name in ("clip", "camera", "structure", "impact")}
    job = call(build, inputs, folder / "out", {"black": 0.0145})
    return true, Appearance.load(folder / "out" / "appearance"), job.notes


def test_the_camera_comes_back(made):
    true, look, _ = made
    np.testing.assert_allclose(look.camera.limit, toys.CAMERA.limit, atol=0.02)
    np.testing.assert_allclose(look.camera.colors, toys.CAMERA.colors, atol=0.03)
    assert look.camera.shutter_s == pytest.approx(toys.CAMERA.shutter_s, rel=0.15)
    assert look.camera.psf_px == pytest.approx(toys.CAMERA.psf_px, abs=0.35)  # its edges run through stains
    np.testing.assert_allclose(np.array(look.camera.gain_t)[:, 1], true.flicker, atol=0.005)  # a level is 0.02 there


def test_the_lamps_are_where_the_car_mirrors_them(made):
    """From one leaning side of a car only the way to a lamp is known, not how far it is."""
    _, look, note = made
    for side, best in (("right", "miss_in_glass_deg"), ("left", "miss_directly_deg")):
        assert note["lamps"][side]["near_a_lamp"] > 0.9 and note["lamps"][side][best] < 0.1
    assert note["lamps"]["strength"] == pytest.approx(toys.STRENGTH, rel=0.05)
    assert len(look.lights) == len(room.read("mga")["banks"]) + 1  # and the dark of the hall


def test_the_strips_on_the_floor_are_found(made):
    """Those before the car, 2 cm beside where the table has them; it hides the others."""
    true, _, note = made
    for name in ("glass", "steel"):
        assert note["strips"][name][1] == pytest.approx(true.table["floor"][name][1], abs=0.005)


def test_the_hall_is_seen_without_the_car(made):
    true, look, _ = made
    seen, surface = look.plate_count > 0, true.places[1]
    off = np.abs(np.minimum(look.plate, toys.CAMERA.limit) - np.minimum(true.bare, toys.CAMERA.limit)).max(-1)
    assert seen.mean() > 0.7 and np.isfinite(look.plate).all()
    for kind, most in ((toys.FLOOR, 0.03), (toys.WALL, 0.03), (0, 0.01)):
        assert np.median(off[seen & (surface == kind)]) < most
    assert (off[seen] < 0.1).mean() > 0.9
