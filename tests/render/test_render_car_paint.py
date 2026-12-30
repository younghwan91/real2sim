"""The paint of a car, read off a film that was drawn with a paint that is known. It needs Blender, and skips itself without it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from real2sim import contract
from real2sim.car.look import Worn
from real2sim.car.look.materials import stock
from real2sim.car.look.modules import paint, skin
from real2sim.contract import (
    Appearance,
    Camera,
    CameraProfile,
    Clip,
    Impact,
    Light,
    Material,
    Obstacle,
    Quantity,
    Skin,
    Structure,
    call,
    geom,
    media,
)
from real2sim.contract.look import finish
from real2sim.render import crash_layers
from real2sim.render.crash import floor_paint
from real2sim.render.cycles import BLENDER

blender = pytest.mark.skipif(not Path(BLENDER).exists(), reason="Blender is only in the image `render`")
SIZE, FOCAL, FPS, FRAMES = (480, 320), 900.0, 250.0, 9
LABEL = {"picture": "label", "side": "right", "outline": "strip", "places": [[0.05, 0.62]], "size": [0.48, 0.16]}
TAPE = {"material": "black", "side": "right", "points": [[-0.5, 0.45], [-0.3, 0.45], [-0.3, 0.85], [-0.5, 0.85]]}
COLOR, SHARE, BLACK = [0.20, 0.03, 0.06], 0.4, 0.05


def door() -> Structure:
    """1.2 m long and 0.7 high, bent like a real one, 0.9 m to the right of the car's middle."""
    x, z = np.meshgrid(np.linspace(-0.6, 0.6, 49), np.linspace(0.3, 1.0, 29), indexing="ij")
    y = -0.9 + 0.06 * (x / 0.6) ** 2 + 0.05 * ((z - 0.6) / 0.35) ** 2
    row = np.arange(x.size).reshape(x.shape)
    faces = np.stack([row[:-1, :-1], row[1:, :-1], row[1:, 1:], row[:-1, 1:]], -1).reshape(-1, 4)
    part = contract.Part(1, "doorfrontouterR", "paint", True, 0.001, 7800.0, 2e8, 5.0)
    return Structure(nodes=np.stack([x, y, z], -1).reshape(-1, 3).astype(np.float32), node_ids=np.arange(x.size),
                     shells=faces.astype(np.int32), shell_part=np.zeros(len(faces), np.int32), solids=np.zeros((0, 8), np.int32),
                     solid_part=np.zeros(0, np.int32), parts=[part])  # fmt: skip


def letters() -> np.ndarray:
    """(H, W, 3) linear: a white label with black and blue blocks of the size of letters."""
    random = np.random.default_rng(3)
    blocks = np.full((8, 24, 3), 0.7, np.float32)
    blocks[1:-1, 1:-1][random.random((6, 22)) < 0.35] = 0.02
    blocks[1:-1, 1:-1][random.random((6, 22)) < 0.12] = [0.02, 0.05, 0.4]
    return cv2.resize(blocks, (384, 128), interpolation=cv2.INTER_NEAREST)


@pytest.fixture(scope="module")
def filmed(tmp_path_factory) -> dict[str, object]:
    """The door on its way past a camera, 10 m/s, under two lamps that its clear coat mirrors."""
    folder = tmp_path_factory.mktemp("paint")
    car, at, wall = door(), np.eye(4), np.eye(4)
    at[:3, 3], wall[:3, 3] = [0.0, 5.9, 0.0], [2.5, 5.0, 0.0]
    told = lambda value, unit: Quantity(value, unit, 0.01, 0, 40, "truth", "a test")
    impact = Impact(told(10.0, "m/s"), at, Obstacle("wall", wall.tolist(), [0.3, 2.0, 1.2], 0.5), end_s=0.05,
                    touch_s=told(FRAMES / FPS, "s"))  # fmt: skip
    pose, low, far = np.eye(4), np.sin(0.15), np.cos(0.15)  # a little downwards
    pose[:3, :3], pose[:3, 3] = np.array([[1, 0, 0], [0, -low, -far], [0, far, -low]]).T, [-0.2, 0.0, 1.4]
    camera = Camera(
        SIZE, np.array([[FOCAL, 0, 240.0], [0, FOCAL, 160.0], [0, 0, 1]]), pose, np.arange(FRAMES + 1) / FPS
    )
    lamps = [Light("world", [0.15] * 3), Light("area", [18.0] * 3, [-0.8, 2.0, 3.2], size=[0.5, 0.3]),
             Light("area", [18.0] * 3, [0.9, 1.6, 3.0], size=[0.5, 0.3])]  # fmt: skip
    matte = Material([0.3] * 3, roughness=1.0, ior=1.0)
    hall = Appearance({"support": matte, "obstacle": matte}, lamps, CameraProfile(shutter_s=0.001, psf_px=0.7),
                      np.full((*SIZE[::-1], 3), 0.1, np.float32), np.ones(SIZE[::-1], int))  # fmt: skip
    for name, thing in (("structure", car), ("impact", impact), ("camera", camera), ("hall", hall)):
        thing.save(folder / name)
    call(skin, {"structure": folder / "structure"}, folder / "dress", {"stickers": [LABEL], "areas": [TAPE]})
    dressed = Skin.load(folder / "dress/skin")
    truth = stock(dressed.groups)
    truth["car/paint"] = replace(truth["car/paint"], base_color=COLOR, metallic=SHARE)
    truth["car/black"] = replace(truth["car/black"], base_color=[BLACK] * 3)
    truth["car/sticker_label"] = replace(truth["car/sticker_label"], base_color_texture="label.png")
    (folder / "true").mkdir()
    media.write_image(folder / "true/label.png", np.uint8(255 * geom.linear_to_srgb(letters()) + 0.5))
    look = replace(hall, materials=hall.materials | truth, textures=folder / "true")
    since = impact.since(camera.t)
    worn = Worn.rolling(dressed, car, impact, since[:FRAMES])
    floor = floor_paint(worn, impact, camera, look, samples=96)
    drawn = [finish(crash_layers(worn, impact, camera, look, float(t), samples=96, paint=floor), look, n)
             for n, t in enumerate(since[:FRAMES])]  # fmt: skip
    media.write_video(folder / "film.mp4", (np.uint8(255 * x + 0.5) for x in [*drawn, drawn[-1]]), FPS)
    Clip(folder / "film.mp4", SIZE, camera.t).save(folder / "clip")
    inputs = {name: folder / name for name in ("clip", "camera", "impact", "structure")}
    job = call(paint, inputs | {"skin": folder / "dress/skin", "appearance": folder / "hall"}, folder / "read",
               {"compared": 2, "samples": 48})  # fmt: skip
    return {"look": Appearance.load(job.outputs["appearance"]), "notes": job.notes}


@blender
def test_the_paint_is_told_from_the_lamps_that_it_mirrors(filmed) -> None:
    found = filmed["look"].materials["car/paint"]
    print(filmed["notes"])
    assert np.abs(np.array(found.base_color) - COLOR).max() < 0.02
    assert found.metallic == pytest.approx(SHARE, abs=0.2)


@blender
def test_the_sheen_of_black_tape_is_not_taken_for_its_colour(filmed) -> None:
    found = filmed["look"].materials["car/black"].base_color
    print(f"black tape {np.round(found, 4)} for {BLACK}")
    np.testing.assert_allclose(found, BLACK, rtol=0.1)


@blender
def test_a_label_is_read_without_the_blur_of_its_way(filmed) -> None:
    look, true = filmed["look"], letters()
    shown = geom.srgb_to_linear(
        media.read_image(look.textures / look.materials["car/sticker_label"].base_color_texture) / 255
    )
    true = cv2.resize(true, shown.shape[1::-1], interpolation=cv2.INTER_AREA)
    print(
        f"mean {shown.mean((0, 1)).round(3)} of {true.mean((0, 1)).round(3)}, alike {np.corrcoef(shown.ravel(), true.ravel())[0, 1]:.3f}"
    )
    assert np.corrcoef(shown.ravel(), true.ravel())[0, 1] > 0.9
    np.testing.assert_allclose(shown.mean((0, 1)), true.mean((0, 1)), atol=0.06)
