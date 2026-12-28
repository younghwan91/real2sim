"""`layers` against pictures whose content is known. Needs the image `render`; elsewhere these tests skip themselves."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from render_truth import Table, block, coverage, load_meshes, rests, shift, slides, turns

from real2sim.contract import CameraProfile, Light, Material, Refused, geom, media
from real2sim.contract.look import finish, mix
from real2sim.contract.mesh import box
from real2sim.render import layers
from real2sim.render.cycles import BLENDER
from real2sim.render.denoise import clean
from real2sim.render.layers import Moment, _poses, _scene, studio

pytestmark = pytest.mark.skipif(not Path(BLENDER).exists(), reason="Blender is only in the image `render`")

STANDS = rests((0.02, 0.42, 0.06))
WHITE = Material([1.0, 1.0, 1.0], roughness=1.0, ior=1.0)


def test_outline_of_the_synthetic_blocks(truth_domino) -> None:
    """At rest and in the fall, with 15 ms exposure and 30 ms readout."""
    assets, camera, look, rollout = (truth_domino.load(n) for n in ("assets", "camera", "appearance", "rollout"))
    meshes = load_meshes(assets, ("dynamic", "driver"))
    for frame, times in ((0, 1), (18, 24), (22, 24)):
        t = float(camera.t[frame])
        now = layers(assets, camera, look, rollout, t, samples=256)
        true = coverage(camera, meshes, rollout, t, look.camera, times)
        off = shift(now.alpha, true)
        worst, typical = np.nanmax(np.abs(off)), np.nanmedian(np.abs(off))
        print(
            f"frame {frame}: outline off by {typical:.3f} px (median), {worst:.3f} px (worst); area {now.alpha.sum() / true.sum():.4f}"
        )
        assert worst < 0.3


def test_no_row_of_a_crop_is_lost(tmp_path) -> None:
    """Blender keeps the borders of a crop in 32 bits, and in 180 rows those before these four fell short of a whole pixel."""
    table = Table(tmp_path, {"box": (block(), STANDS)})
    layers(*table.given(), 0.0, samples=1)
    poses = _poses(_scene(*table.given()), table.motion, 0.0, table.profile)
    for row in (55, 59, 63, 67):
        for crop in ((100, row, 120, row + 30), (100, row - 30, 120, row)):
            assert studio().draw({"things": 1}, crop, 0, Moment(poses))["things/Combined"].shape[:2] == (30, 20)


def test_length_of_the_blur(tmp_path) -> None:
    """A box that slides sideways smears its edges by speed x exposure."""
    speed, exposure, half = 1.5, 0.015, 0.05
    table = Table(tmp_path, {"box": (block((2 * half, 0.03, 0.12)), slides((0.0, 0.45, 0.06), (speed, 0, 0)))},
                  profile=CameraProfile(shutter_s=exposure))  # fmt: skip
    now = layers(*table.given(), 0.0, samples=256)
    for z in (0.03, 0.06, 0.09):
        places = [[x, 0.435, z] for x in (-half - speed * exposure / 2, -half + speed * exposure / 2, 0.0)]
        a, b, middle = table.camera.project(np.array(places))[0]
        row = int(a[1])
        ramp = now.alpha[row - 2 : row + 3, : int(middle[0])].mean(0)
        length = 6 * (ramp * (1 - ramp)).sum()  # of an edge that rises evenly
        print(f"row {row}: blur {length:.2f} px, speed x exposure {b[0] - a[0]:.2f} px")
        assert length == pytest.approx(b[0] - a[0], rel=0.05)


@pytest.mark.parametrize("move", [slides((0.0, 0.42, 0.075), (2.0, 0, 0)), turns((0.0, 0.42, 0.09), (0, 18.0, 0))])
def test_bend_of_a_fast_thing(tmp_path, move) -> None:
    """Each row shows the thing at its own `row_time`: the middle of the thing in every row, and its outline."""
    profile = CameraProfile(shutter_s=0.004, readout_s=0.03)
    table = Table(tmp_path, {"box": (block((0.02, 0.02, 0.14)), move)}, profile=profile)
    now = layers(*table.given(), 0.0, samples=256)
    true = coverage(table.camera, {"box": block((0.02, 0.02, 0.14))}, table.motion, 0.0, profile, times=16)
    frozen = coverage(table.camera, {"box": block((0.02, 0.02, 0.14))}, table.motion, 0.0, CameraProfile(), times=1)
    x = np.arange(table.size[0]) + 0.5
    rows = np.flatnonzero(true.sum(1) > 5)

    def middle(alpha: np.ndarray) -> np.ndarray:
        return (alpha[rows] * x).sum(1) / np.maximum(alpha[rows].sum(1), 1e-9)

    bend = middle(true) - middle(frozen)
    off = middle(now.alpha) - middle(true)
    print(f"bend {np.ptp(bend):.1f} px over {len(rows)} rows, off by {np.abs(off).max():.3f} px at most")
    assert np.ptp(bend) > 10
    assert np.abs(off).max() < 0.5


def test_blur_is_the_mean_of_exact_moments(tmp_path) -> None:
    """Colour, shadow and mirror image of a fast box equal the mean of sharp pictures at the times of each row."""
    profile = CameraProfile(shutter_s=0.01, readout_s=0.02)
    lamp = Light(
        "area", [6.0, 6.0, 6.0], [-0.5, 0.0, 0.7], list(geom.mat_to_quat(_facing([-0.5, 0.0, 0.7]))), [0.3, 0.3]
    )
    table = Table(tmp_path, {"box": (block((0.03, 0.02, 0.08)), slides((0.0, 0.42, 0.045), (1.5, 0, 0)))},
                  size=(192, 108), profile=profile, lights=[Light("world", [0.3] * 3), lamp],
                  materials={"support": Material([0.4, 0.3, 0.2], roughness=0.3, ior=1.5),
                             "box": Material([0.7, 0.2, 0.1], roughness=0.4, ior=1.5)})  # fmt: skip
    assets, camera, look, motion = table.given()
    now = layers(assets, camera, look, motion, 0.0, samples=1024)
    sharp = dataclasses.replace(look, camera=CameraProfile())
    count, height = 48, table.size[1]
    window = profile.shutter_s + profile.readout_s
    offsets = ((np.arange(count) + 0.5) / count - 0.5) * window
    middle = geom.row_time(0.0, np.arange(height) + 0.5, height, profile.readout_s)
    open_ = np.abs(offsets[:, None] - middle[None]) <= profile.shutter_s / 2  # (count, H)
    total = dict.fromkeys(("color", "alpha", "lit", "gloss1"), 0.0)
    for offset, weight in zip(offsets, open_ / open_.sum(0)):
        one = layers(assets, camera, sharp, motion, float(offset), samples=64)
        for name in total:
            value = np.asarray(getattr(one, name))
            total[name] = total[name] + value * weight.reshape(-1, *[1] * (value.ndim - 1))
    for name, true in total.items():
        mine = np.asarray(getattr(now, name))
        rms = np.sqrt(np.mean((mine - true) ** 2)) / np.max(true)
        bias = (mine.mean() - true.mean()) / true.mean()
        print(f"{name}: rms {rms:.4f} of the largest value, mean off by {bias:+.4f}")
        assert rms < 0.015
        assert abs(bias) < 0.01


@pytest.mark.parametrize("height", [0.0, 0.01])
def test_white_stays_white(tmp_path, height) -> None:
    """White matte things on a white table under an even white sky: every place gives off exactly the light of the sky,
    also where a thing touches the table and in the pixels that show a little of both."""
    table = Table(tmp_path, {"box": (box((0.03, 0.03, 0.1), 0.003), rests((0.02, 0.42, 0.05 + height)))},
                  materials={"support": WHITE, "box": WHITE}, plate=1.0,
                  profile=CameraProfile(psf_px=0.8))  # fmt: skip
    now = layers(*table.given(), 0.0, samples=256)
    full = now.alpha > 0.999
    off = finish(now, table.look, 0) - 1
    worst = np.unravel_index(np.abs(off).max(-1).argmax(), full.shape)
    print(f"box {now.color[full].mean():.4f}, table {now.open.mean():.4f}, with the box {now.lit.mean():.4f};",
          f"picture off by {np.abs(off).mean():.4f} on average, {off[worst].min():.4f} at row, column {worst}")  # fmt: skip
    assert now.color[full].mean(0) == pytest.approx(np.ones(3), abs=0.01)
    assert now.open.mean() == pytest.approx(1, abs=0.01)
    assert np.abs(now.shadow - 1).mean() < 0.01
    assert np.abs(off).mean() < 0.002
    assert np.percentile(np.abs(off), 99.9) < 0.02


def test_the_denoiser_leaves_even_light_alone() -> None:
    """Up to the border of the picture, where the network alone makes a third too little."""
    even = np.ones((90, 160, 3), np.float32)
    off = np.abs(clean(even, even * [0, 0, 1], even[..., 0]) - 1)
    print(f"off by {off.max():.4f} at most")
    assert off.max() < 0.01


def test_far_from_the_things_the_plate_is_untouched(truth_domino) -> None:
    assets, camera, look, rollout = (truth_domino.load(n) for n in ("assets", "camera", "appearance", "rollout"))
    look.camera.noise = [0.0, 0.0]
    now = layers(assets, camera, look, rollout, 0.0, samples=16)
    far = (now.alpha == 0) & (now.lit == now.open).all(-1) & (now.gloss1 == now.gloss0).all(-1)
    print(f"{far.mean():.2f} of the picture is the plate itself")
    assert far.mean() > 0.2
    levels = np.round(finish(now, look, 0) * 255)
    assert (levels == np.round(look.camera.to_display(look.plate) * 255))[far].all()


def test_single_lamps_add_up(tmp_path) -> None:
    """Also when a wall behind the things glows with the plate."""
    lights = [Light("world", [0.3, 0.3, 0.4]), Light("sun", [90.0, 80.0, 70.0], quat=list(geom.rotvec_to_quat([0.6, 0.3, 0.0])), size=[0.1]),
              Light("area", [5.0, 5.0, 4.0], [-0.5, 0.0, 0.7], list(geom.mat_to_quat(_facing([-0.5, 0.0, 0.7]))), [0.3, 0.2])]  # fmt: skip
    table = Table(tmp_path, {"box": (block((0.03, 0.02, 0.08)), rests((0.0, 0.42, 0.04)))}, lights=lights,
                  background={"wall": box((3.0, 0.02, 2.0)).moved((0, 0.7, 0))},
                  materials={"support": Material([0.4, 0.3, 0.2], roughness=0.4, ior=1.5), "wall": Material([0.8] * 3),
                             "box": Material([0.7, 0.2, 0.1], roughness=0.4, ior=1.5)})  # fmt: skip
    whole = layers(*table.given(), 0.0, samples=512)
    single = layers(*table.given(), 0.0, samples=256, per_light=True)
    assert len(single) == len(lights) + 1
    total = mix(single, np.array([*(x.radiance for x in lights), [1, 1, 1]]))
    assert single[-1].open.mean() > 0.01  # the wall does light the table
    for name in ("color", "lit", "open", "gloss0", "gloss1"):
        mine, true = getattr(total, name), getattr(whole, name)
        rms = np.sqrt(np.mean((mine - true) ** 2)) / true.max()
        print(f"{name}: mean off by {mine.mean() / true.mean() - 1:+.4f}, rms {rms:.4f} of the largest value")
        assert mine.mean() == pytest.approx(true.mean(), rel=0.01)
        assert rms < 0.01


def test_the_things_alone_are_the_same_things(tmp_path) -> None:
    table = Table(tmp_path, {"box": (block(), slides((0.0, 0.42, 0.06), (0.5, 0, 0)))}, materials={"box": WHITE},
                  profile=CameraProfile(shutter_s=0.015))  # fmt: skip
    whole = layers(*table.given(), 0.0, samples=16)
    alone = layers(*table.given(), 0.0, samples=16, things_only=True)
    assert list(studio().took[-1]["samples"]) == ["things"]
    np.testing.assert_allclose(alone.color, whole.color, atol=1e-4)
    np.testing.assert_allclose(alone.alpha, whole.alpha, atol=1e-4)
    assert whole.lit.any() and not alone.lit.any()


def test_a_texture_written_again_is_seen(tmp_path) -> None:
    look = {"box": Material(base_color_texture="paint.png", roughness=1.0, ior=1.0)}
    table = Table(tmp_path, {"box": (block(), STANDS)}, size=(64, 36), materials=look)
    table.look.textures = tmp_path / "textures"
    table.look.textures.mkdir()
    strongest = []
    for channel in range(3):
        flat = np.zeros((8, 8, 3), np.uint8)
        flat[..., channel] = 200
        media.write_image(table.look.textures / "paint.png", flat)
        strongest.append(int(layers(*table.given(), 0.0, samples=4).color.sum((0, 1)).argmax()))
    assert strongest == [0, 1, 2]


def test_smaller_picture(tmp_path) -> None:
    table = Table(tmp_path, {"box": (block(), STANDS)}, size=(640, 360))
    large = layers(*table.given(), 0.0, samples=64)
    small = layers(*table.given(), 0.0, samples=256, size=(320, 180))
    assert small.alpha.shape == (180, 320)
    halved = large.alpha.reshape(180, 2, 320, 2).mean((1, 3))
    assert np.nanmax(np.abs(shift(small.alpha, halved))) < 0.1


def test_focus(tmp_path) -> None:
    """A box out of focus gets edges as wide as the lens equation says; at the focus distance it stays sharp."""
    table = Table(tmp_path, {"box": (block((0.05, 0.001, 0.1)), rests((0.0, 0.5, 0.06)))}, size=(640, 360))
    eye, focal = table.camera.T_world_cam, table.camera.K[0, 0]
    depth = float((np.array([0.0, 0.5, 0.06]) - eye[:3, 3]) @ eye[:3, 2])
    for focus in (depth, 0.3):
        table.look.camera = CameraProfile(focus_m=focus, aperture_m=0.004)
        now = layers(*table.given(), 0.0, samples=1024)
        row = int(table.camera.project(np.array([0.0, 0.5, 0.06]))[0][1])
        ramp = now.alpha[row - 2 : row + 3, : int(table.camera.project(np.array([0.0, 0.5, 0.06]))[0][0])].mean(0)
        width = 6.94 * (ramp * (1 - ramp)).sum()  # diameter of an even disc that has blurred an edge
        true = focal * 0.004 * abs(1 / focus - 1 / depth)
        print(f"focus {focus:.3f} m, thing at {depth:.3f} m: blur {width:.2f} px, lens equation {true:.2f} px")
        assert width == pytest.approx(true, rel=0.05, abs=0.6)


def test_what_it_refuses(tmp_path) -> None:
    table = Table(tmp_path, {"box": (block(), STANDS)}, size=(64, 36))
    assets, camera, look, motion = table.given()
    bent = dataclasses.replace(camera, dist=np.array([0, 0, 0.01, 0, 0]))  # not alike all around
    bare = dataclasses.replace(look, materials={"support": WHITE})
    for given, code in (
        ((assets, bent, look, motion), "lens_distortion"),
        ((assets, camera, bare, motion), "no_material"),
    ):
        with pytest.raises(Refused) as refused:
            layers(*given, 0.0)
        assert refused.value.code == code


def _facing(place: list[float]) -> np.ndarray:
    """Axes of a lamp at `place` whose -z points at the box."""
    z = np.array(place) - [0.0, 0.42, 0.03]
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], -1)
