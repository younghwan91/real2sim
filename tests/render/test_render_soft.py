"""Soft things against pictures whose content is known. The first tests need no Blender; the others skip themselves without it."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from render_truth import Table, rays, sun_from, upright

from real2sim.contract import CameraProfile, Material, geom, media
from real2sim.render import layers
from real2sim.render.cycles import BLENDER
from real2sim.render.layers import _bends, _crop, _poses, _scene

blender = pytest.mark.skipif(not Path(BLENDER).exists(), reason="Blender is only in the image `render`")

BLACK, WHITE = (Material([c] * 3, roughness=1.0, ior=1.0) for c in (0.0, 1.0))
AWAY = 0.45  # m from the camera to the sheets
SUN = np.array([0.5, -0.8, 0.4]) / np.linalg.norm([0.5, -0.8, 0.4])


def _around(radius: float):
    """The sheet bends around an upright cylinder and turns its outer side to the camera."""

    def bend(x: np.ndarray, _: float) -> np.ndarray:
        turn = x[:, 0] / radius
        return np.stack([radius * np.sin(turn), AWAY + radius * (1 - np.cos(turn)), x[:, 2]], -1)

    return bend


def _pressed(depth):
    """The upper edge of the sheet goes down by `depth(t)` in the middle, less towards the sides, and the sheet with it."""

    def bend(x: np.ndarray, t: float) -> np.ndarray:
        down = depth(t) * np.exp(-0.5 * (x[:, 0] / 0.03) ** 2) * x[:, 2] / 0.12
        return x + np.stack([0 * down, AWAY - 0.3 * down, -down], -1)

    return bend


def test_as_few_moments_as_the_path_needs(tmp_path) -> None:
    """Between the moments that are drawn a vertex goes straight; that may miss its path by a twentieth of a pixel."""
    profile = CameraProfile(shutter_s=0.01, readout_s=0.02)
    drawn, body = upright(0.16, 0.12, 40, 30), upright(0.16, 0.12, 16, 12)
    for depth, count in (
        (lambda t: 0.01, 1),
        (lambda t: 0.01 + 0.5 * t, 3),
        (lambda t: 0.01 + 0.5 * t + 20 * t * t, 17),  # h between them: lines miss it by 5 h^2, 0.12 px with nine
        (lambda t: 0.01 + 1.0 * max(t, 0.0), 3),
    ):
        table = Table(tmp_path, {}, sheets={"cloth": (drawn, body, _pressed(depth))}, size=(640, 360), profile=profile)
        scene = _scene(*table.given())
        (places,) = _bends(scene, table.motion, 0.0, profile).values()
        fine = np.linspace(0, len(places) - 1, 65)
        low = np.minimum(fine.astype(int), max(len(places) - 2, 0))
        straight = places[low] + (fine - low)[:, None, None] * (
            places[np.minimum(low + 1, len(places) - 1)] - places[low]
        )
        path = table.motion.surface(table.assets, "cloth", np.linspace(-0.015, 0.015, 65))
        off = np.linalg.norm(table.camera.project(straight)[0] - table.camera.project(path)[0], axis=-1).max()
        print(f"{len(places)} moments, off the path by {off:.3f} px at most")
        assert len(places) == count
        assert off < 0.06
        x0, y0, x1, y1 = _crop(scene, _poses(scene, table.motion, 0.0, profile), {"cloth": places})
        pixels = table.camera.project(places)[0].reshape(-1, 2)
        assert x0 <= pixels[:, 0].min() and pixels[:, 0].max() <= x1
        assert y0 <= pixels[:, 1].min() and pixels[:, 1].max() <= y1


@blender
def test_light_on_a_bent_sheet(tmp_path) -> None:
    """A sheet around a cylinder in the sun: every pixel has the light that its slope there says, and nobody sees the cells. Judged
    where the drawn mesh hangs on nodes on all sides: in the outermost cells `mesh.hang` has them on one side only and is off by
    several levels, which is a matter of the binding."""
    radius, half, high, columns, rows = 0.08, 0.065, 0.12, 7, 6
    table = Table(tmp_path, {}, size=(640, 360), lights=[sun_from(SUN, 0.8)], materials={"support": BLACK, "cloth": WHITE},
                  sheets={"cloth": (upright(2 * half, high, 130, 60), upright(2 * half, high, columns, rows), _around(radius))})  # fmt: skip
    now = layers(*table.given(), 0.0, samples=256)
    eye, ways = rays(table.camera)
    to_axis = eye[:2] - [0.0, AWAY + radius]
    a, b, c = (ways[..., :2] ** 2).sum(-1), ways[..., :2] @ to_axis, to_axis @ to_axis - radius**2
    far = (-b - np.sqrt(np.maximum(b * b - a * c, 0))) / a
    place = eye + far[..., None] * ways
    normal = (place[..., :2] - [0.0, AWAY + radius]) / radius
    inside = (
        (b * b > a * c)
        & (np.abs(np.arcsin(np.clip(normal[..., 0], -1, 1))) < half / radius)
        & (np.abs(place[..., 2] - high / 2) < high / 2)
    )
    true = 0.8 * np.clip(normal @ SUN[:2], 0, None)
    along = radius * np.abs(np.arcsin(np.clip(normal[..., 0], -1, 1)))
    held = (along < half - 2 * half / columns) & (np.abs(place[..., 2] - high / 2) < high / 2 - high / rows)
    seen = inside & held & (now.alpha > 0.999)
    print(f"covered {now.alpha.sum():.0f} px, by the formula {inside.sum()} px")
    assert now.alpha.sum() == pytest.approx(inside.sum(), rel=0.005)
    level = lambda x: 255 * geom.linear_to_srgb(x)
    off = np.where(seen, level(now.color.mean(-1)) - level(true), 0)
    print(
        f"light off by {np.sqrt(np.mean(off[seen] ** 2)):.2f} levels rms, {np.percentile(np.abs(off[seen]), 99.5):.2f} at 99.5 %"
    )
    assert np.sqrt(np.mean(off[seen] ** 2)) < 0.5
    assert np.percentile(np.abs(off[seen]), 99.5) < 1.5


@blender
def test_a_pattern_is_stretched_with_the_sheet(tmp_path) -> None:
    """A checkerboard on cloth that gets 1.5 times as wide and 0.7 times as high."""
    (tmp_path / "textures").mkdir()
    squares = np.indices((6, 8)).sum(0) % 2
    media.write_image(
        tmp_path / "textures/checks.png",
        np.uint8(np.kron(60 + 140 * squares, np.ones((64, 64))))[..., None].repeat(3, -1),
    )
    wide, high = 0.08, 0.12
    table = Table(tmp_path, {}, size=(640, 360), lights=[sun_from((0.2, -1.0, 0.3), 0.8)],
                  materials={"support": BLACK, "cloth": Material([0.5] * 3, "checks.png", 1.0, 1.0)},
                  sheets={"cloth": (upright(wide, high, 40, 60), upright(wide, high, 7, 9),
                                    lambda x, _: x * [1.5, 1, 0.7] + [0, AWAY, 0.02])})  # fmt: skip
    table.look.textures = tmp_path / "textures"
    now = layers(*table.given(), 0.0, samples=256)
    fine = 6
    eye, ways = rays(table.camera, fine)
    place = eye + ways * ((AWAY - eye[1]) / ways[..., 1])[..., None]
    u, v = place[..., 0] / (1.5 * wide) + 0.5, (place[..., 2] - 0.02) / (0.7 * high)
    inside = (u > 0) & (u < 1) & (v > 0) & (v < 1)
    bright = squares[np.clip((6 * (1 - v)).astype(int), 0, 5), np.clip((8 * u).astype(int), 0, 7)]
    dark_, light_ = geom.srgb_to_linear(np.array([60, 200]) / 255)
    true = (
        np.where(inside, np.where(bright, light_, dark_), 0)
        * 0.8
        * (np.array([0.2, -1.0, 0.3]) / np.linalg.norm([0.2, -1.0, 0.3]) @ [0, -1, 0])
    )
    true = true.reshape(360, fine, 640, fine).mean((1, 3))
    mine = now.color.mean(-1)
    print(f"rms {np.sqrt(np.mean((mine - true)[inside[::fine, ::fine]] ** 2)) / true.max():.4f} of the largest value")
    assert np.sqrt(np.mean((mine - true)[inside[::fine, ::fine]] ** 2)) < 0.03 * true.max()


@blender
def test_blur_of_a_moving_dent(tmp_path) -> None:
    """Its picture is the mean of sharp pictures at the times of each row, and two pictures in a row do not mix."""
    profile = CameraProfile(shutter_s=0.012, readout_s=0.02)
    depth = lambda t: 0.03 + 1.2 * t + 15 * t * t
    table = Table(tmp_path, {}, size=(192, 108), profile=profile, lights=[sun_from(SUN, 0.8)], materials={"support": WHITE, "cloth": WHITE},
                  sheets={"cloth": (upright(0.14, 0.12, 70, 60), upright(0.14, 0.12, 12, 9), _pressed(depth))})  # fmt: skip
    assets, camera, look, motion = table.given()
    layers(assets, camera, look, motion, 0.1, samples=4)
    now = layers(assets, camera, look, motion, 0.0, samples=1024)
    sharp, count, height = dataclasses.replace(look, camera=CameraProfile()), 48, table.size[1]
    offsets = ((np.arange(count) + 0.5) / count - 0.5) * (profile.shutter_s + profile.readout_s)
    middle = geom.row_time(0.0, np.arange(height) + 0.5, height, profile.readout_s)
    open_ = np.abs(offsets[:, None] - middle[None]) <= profile.shutter_s / 2
    total = dict.fromkeys(("color", "alpha", "lit"), 0.0)
    frozen = layers(assets, camera, sharp, motion, 0.0, samples=256)
    for offset, weight in zip(offsets, open_ / open_.sum(0)):
        one = layers(assets, camera, sharp, motion, float(offset), samples=64)
        for name in total:
            value = np.asarray(getattr(one, name))
            total[name] = total[name] + value * weight.reshape(-1, *[1] * (value.ndim - 1))
    for name, true in total.items():
        mine, still = np.asarray(getattr(now, name)), np.asarray(getattr(frozen, name))
        rms, blur = (np.sqrt(np.mean((x - true) ** 2)) / np.max(true) for x in (mine, still))
        print(f"{name}: rms {rms:.4f} of the largest value; without blur it would be {blur:.4f}")
        assert rms < 0.015
    assert blur > 0 and np.sqrt(np.mean((frozen.alpha - total["alpha"]) ** 2)) > 0.03
