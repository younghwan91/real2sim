"""`light.fit` on a clip whose lamps, paints and plate are known. Needs the image `render`; elsewhere it skips itself.

Two things are taken off before anything is compared. The colours of a found look are numbers of the scene, those of the true one of an sRGB
file (`CameraProfile.colors`). And no picture tells bright light on pale paint from dim light on strong paint: `search.LEVEL` says how
bright the table is. So one factor stands between all light and all paint of the two looks. It is read off the table alone, and lamps, paint
and photograph are all compared with that same one.
"""

from __future__ import annotations

from pathlib import Path

import film as truth
import numpy as np
import pytest

from real2sim.contract import Appearance, Assets, Camera, Poses, call, geom, media
from real2sim.contract.look import behind, lens
from real2sim.light import paint, rays
from real2sim.light.modules import light_fit
from real2sim.plate.modules import build
from real2sim.render import layers
from real2sim.render.cycles import BLENDER

pytestmark = pytest.mark.skipif(not Path(BLENDER).exists(), reason="Blender is only in the image `render`")


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """What `light.fit` makes of the look that `plate.build` hands over: a plate and a camera, no materials, no lamps."""
    folder = tmp_path_factory.mktemp("light")
    given = truth.film(folder / "given")
    call(build, {k: given[k] for k in ("clip", "masks", "poses", "camera", "assets")}, folder / "plate", {"last": 10})
    inputs = {k: v for k, v in given.items() if k != "look"} | {"appearance": folder / "plate/appearance"}
    bare = Appearance.load(inputs["appearance"])
    assert not bare.materials and not bare.lights
    job = call(light_fit, inputs, folder / "fit", {"still": [truth.STANDING, truth.LYING], "clean": 5})
    print(job.notes)
    return Made(given, folder / "fit", job.notes)


class Made:
    def __init__(self, given: dict[str, Path], fit: Path, notes: dict) -> None:
        self.true, self.found = Appearance.load(given["look"]), Appearance.load(fit / "appearance")
        self.assets, self.camera = Assets.load(given["assets"]), Camera.load(given["camera"])
        self.poses, self.notes = Poses.load(given["poses"]), notes
        self.drawn = {
            name: [layers(self.assets, self.camera, look, self.poses, float(self.camera.t[f])) for f in (4, 20)]
            for name, look in (("true", self.true), ("found", self.found))
        }
        seen = [rays.look(self.camera, truth.SIZE, rays.placed(self.assets, self.poses, float(self.camera.t[f])),
                          [a.id for a in self.assets.items]) for f in (4, 20)]  # fmt: skip
        self.table = np.logical_and.reduce([(s.owner == rays.SUPPORT) & s.inside(3) for s in seen])
        true, found = (np.median(np.asarray(self.drawn[n][0].open)[self.table].mean(-1)) for n in ("true", "found"))
        # Found light times this should be the true light, and found paint over this the true paint
        self.dimmer = float(true / found)
        print(f"light on the open table {true:.3f}, found {found:.3f}")


def test_the_table_changes_as_it_did(made):
    """Standing over lying, on every place of the table that is free in both."""
    ratios = [
        behind(made.drawn[name][0], look) / np.maximum(behind(made.drawn[name][1], look), 1e-3)
        for name, look in (("true", made.true), ("found", made.found))
    ]
    error = np.abs(ratios[0] - ratios[1])[made.table]
    print("ratio off by", error.mean(0).round(4), "95 %:", np.percentile(error, 95, axis=0).round(4))
    assert error.mean() < 0.03


def test_the_table_mirrors_as_much(made):
    mirrored = [
        (made.drawn[n][0].gloss0 * lens(x.camera, made.table.shape))[made.table].mean(0)
        for n, x in (("true", made.true), ("found", made.found))
    ]
    print("mirror light of the table", mirrored[0].round(4), "found", mirrored[1].round(4))
    np.testing.assert_allclose(mirrored[1], mirrored[0], rtol=0.10)


def test_the_table_is_about_as_bright_as_was_assumed(made):
    """The one factor may be far from 1, but a fit that drifts away is noticed."""
    print(f"true light over found light, on the open table: {made.dimmer:.3f}")
    assert 0.67 < made.dimmer < 1.5


def lamps(made) -> list[tuple]:
    """[(lamp, the nearest one that was found, degrees between them)]"""
    found, out = [x for x in made.found.lights if x.kind == "area"], []
    for light in (x for x in made.true.lights if x.kind == "area"):
        ways = [np.asarray(x.pos) - truth.TARGET for x in (light, *found)]
        angles = [np.degrees(np.arccos(w @ ways[0] / np.linalg.norm(w) / np.linalg.norm(ways[0]))) for w in ways[1:]]
        out.append((light, found[int(np.argmin(angles))], min(angles)))
    return out


def test_the_lamps_stand_where_they_stood(made):
    off = [round(float(angle), 1) for *_, angle in lamps(made)]
    print("lamps off by", off, "degrees")
    assert max(off) < 4


@pytest.mark.parametrize("which", range(len(truth.LAMPS)))
def test_a_lamp_is_as_strong_as_it_was(made, which):
    def power(light) -> float:
        points = np.array([[0.0, 0.4, 0.0]])
        return float(rays.from_lamp(points, np.array([[0.0, 0, 1]]), light, [], 200)[0] * np.mean(light.radiance))

    light, nearest, _ = lamps(made)[which]
    true, found = power(light), power(nearest) * made.dimmer
    print(f"light of the lamp on the table {true:.3f}, found {found:.3f}: {100 * (found / true - 1):+.1f} %")
    assert found == pytest.approx(true, rel=0.10)


def test_the_plate_is_free_of_shadows_and_reflections(made):
    levels = [x.camera.to_display(x.plate) * 255 for x in (made.true, made.found)]
    error = np.abs(levels[0] - levels[1]).max(-1)
    print("plate off by", np.median(error).round(2), "levels, 95 %:", np.percentile(error, 95).round(2),
          "| the two halves:", made.notes["plate_halves_differ_levels"])  # fmt: skip
    assert np.median(error) < 1.5 and np.percentile(error, 95) < 6


def test_the_paint_is_on_the_blocks(made):
    """Fine lines included, on what one of the two pictures showed squarely."""
    for name in truth.PAINTS:
        images = [media.read_image(x.textures / x.materials[name].base_color_texture) for x in (made.true, made.found)]
        true, found = (x.camera.recorded(geom.srgb_to_linear(i / 255)) for x, i in zip((made.true, made.found), images))
        skin = paint.skin(truth.mesh.box(truth.BLOCK, 0.001), len(found))
        small = paint.skin(truth.mesh.box(truth.BLOCK, 0.001), len(true))
        side = 2  # +y looks away from the camera, -y (3) towards it
        front = [(s.side == side + 1) & s.flat for s in (small, skin)]
        a, b = np.median(true[front[0]], 0), np.median(found[front[1]], 0) / made.dimmer
        print(name, "paint of the front", a.round(4), "found", b.round(4))
        np.testing.assert_allclose(b, a, atol=0.02, rtol=0.12)


def test_the_photograph_loses_its_light(made):
    light = {part: np.array(x) * made.dimmer for part, x in made.notes["photographs"]["rod"].items()}
    print("light in the photograph", truth.IN_THE_PHOTOGRAPH, "found", light)
    for part in truth.PARTS:
        assert (made.found.textures / made.found.materials[f"rod/{part}"].base_color_texture).exists()
        np.testing.assert_allclose(light[f"rod/{part}"], truth.IN_THE_PHOTOGRAPH, rtol=0.12)


def test_the_look_names_the_meshes_it_was_painted_on(made):
    assert made.found.painted_on == {name: made.assets.mesh_sha256(name) for name in (*truth.PAINTS, "rod")}


def test_nothing_mirrors_more_than_the_plate_shows(made):
    assert max(made.notes["mirrors_more_than_the_plate_shows"].values()) <= 0.02
