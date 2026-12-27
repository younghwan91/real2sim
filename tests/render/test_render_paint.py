"""Surfaces that are drawn instead of taken from the plate. Needs the image `render`; elsewhere these tests skip themselves."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
from render_truth import Moves, Table, block, coverage, rests

from real2sim.contract import Camera, CameraProfile, Light, Material, Refused, call, geom
from real2sim.contract.look import finish
from real2sim.render import fit_paint, layers, without_plate
from real2sim.render.cycles import BLENDER
from real2sim.render.modules import frames

pytestmark = pytest.mark.skipif(not Path(BLENDER).exists(), reason="Blender is only in the image `render`")

LEVEL = 1 / 255
NAMES = ("assets", "camera", "appearance", "rollout")


def test_paint_is_the_colour_of_a_matte_table(tmp_path) -> None:
    """An even white sky shows the colour itself, grain and all."""
    table = Table(tmp_path, {}, materials={"support": Material(roughness=1.0, ior=1.0)})
    table.look.plate = np.random.default_rng(0).uniform(0.05, 0.9, table.look.plate.shape).astype(np.float32)
    paint = fit_paint(*table.given(), samples=64)
    off = np.abs(paint.color - table.look.plate)
    print(f"colour off by {off.mean():.4f} on average, {off.max():.4f} at most; the picture by {paint.off:.3f} levels")
    assert (
        np.percentile(off, 99) < 0.01 and off.max() < 0.02
    )  # a ray at a pixel's border can hit the colour of the next one
    assert paint.off < 0.05
    assert (paint.shine == 1).all() and paint.rest.max() < 1e-3


def test_a_mirror_brighter_than_the_plate_gets_weaker(tmp_path) -> None:
    """Black patches, darker than what a glossy table mirrors of the sky, and one so bright that no colour is enough."""
    table = Table(tmp_path, {}, materials={"support": Material(roughness=0.3, ior=1.5)})
    table.look.plate[60:120, 60:120] = 0.004
    table.look.plate[60:120, 200:260] = 1.5
    paint = fit_paint(*table.given(), samples=64)
    dark, bright, usual = (paint.shine[80:100, x : x + 20].mean() for x in (80, 220, 150))
    print(
        f"shine {dark:.3f} on the black patch, {bright:.3f} on the bright one, {usual:.3f} between; off {paint.off:.3f}"
    )
    assert dark < 0.1 and bright == usual == 1
    assert paint.off < 0.1
    assert paint.rest[80:100, 220:240].mean() > 0.3
    now = layers(*table.given(), 0.0, paint=paint)
    drawn = without_plate(now, table.look).plate
    assert np.abs(drawn - table.look.plate)[70:110, 70:110].max() < 0.002
    assert np.abs(drawn / table.look.plate - 1)[70:110, 210:250].max() < 0.02


def test_the_lens_does_not_blur_the_paint_again(tmp_path) -> None:
    """The plate was out of focus already: stripes in it are drawn as they are, also through a lens."""
    lens = CameraProfile(focus_m=0.3, aperture_m=0.004)
    table = Table(tmp_path, {}, materials={"support": Material(roughness=0.4, ior=1.5)}, profile=lens)
    table.look.plate[:, ::4] = 0.2
    paint = fit_paint(*table.given(), samples=64)
    print(f"stripes off by {paint.off:.3f} levels rms")
    assert paint.off < 0.2


def test_paint_stays_in_its_place(tmp_path) -> None:
    """A bright square of the plate, seen from another camera."""
    table = Table(tmp_path, {}, materials={"support": Material(roughness=1.0, ior=1.0)}, plate=0.1)
    table.look.plate[70:110, 140:200] = 0.8
    paint = fit_paint(*table.given(), samples=64)
    side = geom.look_at(np.array([-0.35, 0.25, 0.3]), np.array([0.0, 0.45, 0.0]))
    other = Camera(table.size, table.camera.K, side, table.camera.t)
    now = layers(table.assets, other, table.look, table.motion, 0.0, samples=256, paint=paint)
    corners = np.array([[140, 70], [200, 70], [200, 110], [140, 110]], float)
    T, K = table.camera.T_world_cam, table.camera.K
    rays = (T[:3, :3] @ np.linalg.solve(K, np.c_[corners, np.ones(4)].T)).T
    outline = other.project(T[:3, 3] - rays * (T[2, 3] / rays[:, 2:]))[0]
    fine = np.zeros((table.size[1] * 8, table.size[0] * 8), np.uint8)  # its pixel i reaches from i / 8 to (i + 1) / 8
    cv2.fillConvexPoly(fine, np.round((outline * 8 - 0.5) * 16).astype(np.int32), 1, shift=4)
    true = fine.reshape(table.size[1], 8, table.size[0], 8).mean((1, 3))
    seen = (without_plate(now, table.look).plate[..., 1] - 0.1) / 0.7 * (cv2.blur(true, (9, 9)) > 0)
    y, x = np.mgrid[: table.size[1], : table.size[0]] + 0.5
    middle = [np.array([(m * x).sum(), (m * y).sum()]) / m.sum() for m in (seen, true)]
    print(f"middle off by {(middle[0] - middle[1]).round(3)} px, area {seen.sum() / true.sum():.4f}")
    assert np.linalg.norm(middle[0] - middle[1]) < 0.1
    assert seen.sum() == pytest.approx(true.sum(), rel=0.02)


def test_drawn_and_real_surfaces_look_alike(truth_domino) -> None:
    """Where lamps and materials are the true ones, a picture without any pixel of the video is the picture with them."""
    assets, camera, look, rollout = (truth_domino.load(n) for n in NAMES)
    look.camera.noise = [0.0, 0.0]
    paint = fit_paint(assets, camera, look, rollout, samples=64)
    print(
        f"empty scene off by {paint.off:.3f} levels rms; mirror weakened on {(paint.shine < 0.9).mean():.3f} of the picture"
    )
    assert paint.off < 1
    for frame in (0, 22):
        t = float(camera.t[frame])
        now, plain = (layers(assets, camera, look, rollout, t, samples=64, paint=p) for p in (paint, None))
        off = (finish(now, without_plate(now, look), 0) - finish(plain, look, 0)) / LEVEL
        near = (now.alpha < 0.01) & (np.abs(plain.shadow - 1).max(-1) > 0.05)
        around, things = (np.sqrt((off[m] ** 2).mean()) for m in (near, now.alpha > 0.99))
        print(f"frame {frame}: {around:.2f} levels rms in the shadows, {things:.2f} on the things")
        assert around < 2 and things < 2


def test_another_camera_sees_no_image_of_what_stood_there(tmp_path) -> None:
    """A black box hid a part of an even table from the camera of the plate. From the side the table is even there as well, and
    beside the plate."""
    box = block((0.06, 0.06, 0.08))
    box.vertices += [0.0, 0.45, 0.04]
    table = Table(tmp_path, {}, background={"box": box})
    side = geom.look_at(np.array([-0.35, 0.25, 0.3]), np.array([0.0, 0.45, 0.0]))
    other = Camera(table.size, table.camera.K, side, table.camera.t)
    still = Moves({"box": rests((0.0, 0.0, 0.0))})
    hidden, stands = (coverage(c, {"box": box}, still, 0.0, table.profile) for c in (table.camera, other))
    table.look.plate[hidden > 0] = 0.01
    light = layers(*table.given(), 0.0).open
    table.look.plate = np.where(hidden[..., None] > 0, 0.01, 0.5 * light).astype(np.float32)
    paint = fit_paint(*table.given(), samples=64)
    even = replace(paint, color=np.full_like(paint.color, 0.5))
    now, plain = (
        layers(table.assets, other, table.look, table.motion, 0.0, paint=p).open[..., 1] for p in (paint, even)
    )
    near = cv2.blur(stands, (5, 5))
    around, on_box = (now / plain)[near == 0], (now / plain)[near > 0.999]
    print(f"table {around.min():.3f} to {around.max():.3f} of its colour, the box at most {on_box.max():.3f}")
    assert np.abs(around - 1).max() < 0.05 and on_box.max() < 0.2


def test_frames_without_a_pixel_of_the_video(truth_domino, tmp_path) -> None:
    inputs = {name: truth_domino.dir(name) for name in NAMES}
    call(frames, inputs, tmp_path, {"mode": "full", "pick": [0, 22], "samples": 16})
    made = frames.outputs["frames"].load(tmp_path / "frames")
    assert made.mode == "full" and made.plate_share == made.relit_share == 0
    assert made.read().shape == (2, 216, 384, 3)


def test_nothing_to_paint_on_is_refused(tmp_path) -> None:
    table = Table(tmp_path, {"box": (block(), rests((0.02, 0.42, 0.06)))}, lights=[Light("world", [1.0] * 3)])
    up = geom.look_at(np.array([0.0, 0.0, 0.3]), np.array([0.0, 0.9, 0.2]))
    camera = Camera(table.size, table.camera.K, up, table.camera.t)
    with pytest.raises(Refused) as refused:
        fit_paint(table.assets, camera, table.look, table.motion, samples=16)
    assert refused.value.code == "no_background"
