"""A clip drawn by `render.layers` itself, so that all that `light.fit` has to find is known: a glossy table before a wall, two
lamps and a weak sky, three painted blocks that stand, fall and lie, and a rod of two materials that slides through the picture
and comes with a photograph of itself."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from real2sim.contract import (
    Appearance,
    Asset,
    Assets,
    Camera,
    CameraProfile,
    Clip,
    Light,
    Masks,
    Material,
    Poses,
    Shape,
    geom,
    media,
    mesh,
)
from real2sim.contract.artifacts import ObjectInfo
from real2sim.contract.look import blur, finish, lens
from real2sim.light import paint, rays
from real2sim.render import layers

SIZE, FRAMES, STANDING, LYING = (640, 360), 24, (0, 10), (14, 24)
BLOCK, ROD = (0.015, 0.025, 0.075), (0.12, 0.01, 0.01)
TARGET = np.array([0.0, 0.4, 0.0])
LAMPS = {(200, 20, 11, 6): 18.0, (322, 32, 7, 5): 30.0}  # degrees: azimuth, height, half width, half height -> radiance
SKY, WALL, WOOD = 0.05, (0.40, 0.38, 0.43), (0.40, 0.20, 0.07)
PAINTS = {"red": (0.60, 0.10, 0.04), "green": (0.05, 0.25, 0.08), "blue": (0.03, 0.12, 0.40)}
PARTS = {"wood": (0.55, 0.38, 0.20), "tape": (0.03, 0.03, 0.035)}
IN_THE_PHOTOGRAPH = (0.80, 0.72, 0.65)  # light on the rod when it was photographed, over the light in the film


def film(folder: Path) -> dict[str, Path]:
    """The inputs of `light.fit` without `appearance`, and beside them the truth: `look`."""
    folder.mkdir(parents=True, exist_ok=True)
    camera = _camera()
    assets, textures = _assets(folder / "shapes", folder / "textures")
    poses = _poses(camera.t)
    look = _look(assets, camera, poses, textures)
    _photograph(assets, camera, poses, look)
    pictures, ids = [], [a.id for a in assets.items]
    masks = {i: [] for i in (*PAINTS, "rod")}
    for frame, t in enumerate(camera.t):
        now = layers(assets, camera, look, poses, float(t), samples=128)
        pictures.append(np.round(finish(now, look, frame) * 255).astype(np.uint8))
        owner = rays.look(camera, SIZE, rays.placed(assets, poses, float(t)), ids).owner
        for i, seen in masks.items():
            seen.append(owner == ids.index(i))
    media.write_video(folder / "film.mp4", pictures, 30.0, crf=6)
    infos = [ObjectInfo(i, i, "driver" if i == "rod" else "dynamic") for i in masks]
    bits = {i: Masks.pack(np.stack(seen)) for i, seen in masks.items()}
    made = {
        "clip": Clip(folder / "film.mp4", SIZE, camera.t, static_camera=True),
        "masks": Masks(infos, SIZE, np.arange(FRAMES), bits),
        "camera": camera, "assets": assets, "poses": poses, "look": look,
    }  # fmt: skip
    return {name: artifact.save(folder / name) for name, artifact in made.items()}


def _camera() -> Camera:
    K = np.array([[1.35 * SIZE[0], 0, SIZE[0] / 2], [0, 1.35 * SIZE[0], SIZE[1] / 2], [0, 0, 1.0]])
    T = geom.look_at(np.array([-0.02, 0.0, 0.23]), np.array([0.0, 0.42, 0.03]))
    return Camera(SIZE, K, T, np.arange(FRAMES) / 30.0)


def _pattern(point: np.ndarray, seed: int) -> np.ndarray:
    """(..., 1) factor on a paint: fine lines and spots, by the place on the thing."""
    waves = np.random.default_rng(seed).normal(0, 1, (6, 3)) * [900, 700, 300]
    return 1 + 0.06 * np.sin(point @ waves.T + np.arange(6)).sum(-1, keepdims=True)


def _write(file: Path, color: np.ndarray) -> None:
    media.write_image(file, np.round(np.clip(geom.linear_to_srgb(color), 0, 1) * 255).astype(np.uint8))


def _assets(folder: Path, textures: Path) -> tuple[Assets, dict[str, Material]]:
    """With the paint of every thing as a texture."""
    for made in (folder, textures):
        made.mkdir(parents=True)
    materials, items = {}, []
    for n, (name, color) in enumerate(PAINTS.items()):
        shape = mesh.box(BLOCK, 0.001)
        mesh.write_obj(folder / f"{name}.obj", shape)
        skin = paint.skin(shape, 512)
        _write(textures / f"{name}.png", _pattern(skin.point, n) * color)
        materials[name] = Material(list(color), f"{name}.png", roughness=0.4, ior=1.4)
        items.append(Asset(name, "dynamic", [Shape("box", list(BLOCK))], f"{name}.obj", 1e-6, [1e-6] * 3))
    shape = mesh.box(ROD, 0.0005)
    mesh.write_obj(folder / "rod.obj", shape)
    left = shape.vertices[shape.faces].mean(1)[:, 0] < 0
    _split(folder / "rod.obj", left)
    skin = paint.skin(shape, 512)
    color = np.where(skin.point[..., :1] < 0, PARTS["tape"], PARTS["wood"]) * _pattern(skin.point, 9)
    for place in (textures, folder):  # the second one makes room for the photograph
        _write(place / "rod.png", color)
    for part, mean in PARTS.items():
        materials[f"rod/{part}"] = Material(list(mean), "rod.png", roughness=0.4, ior=1.4)
    items.append(Asset("rod", "driver", [Shape("box", list(ROD))], "rod.obj", 1e-5, [1e-6] * 3, texture="rod.png"))
    corners = np.array([[-0.6, 0.66, 0], [0.6, 0.66, 0], [0.6, 0.66, 0.5], [-0.6, 0.66, 0.5]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    mesh.write_obj(folder / "wall.obj", mesh.Mesh(corners, faces, uv[faces]))
    items.append(Asset("wall", "background", [], "wall.obj", 0.0, [0.0] * 3))
    return Assets(items, folder), materials


def _photograph(assets: Assets, camera: Camera, poses: Poses, look: Appearance) -> None:
    """The rod as a camera sees it, in other light: its paint and what its varnish mirrors, which on black tape is as much."""
    paints = geom.srgb_to_linear(media.read_image(look.textures / "rod.png") / 255)
    left = paint.skin(mesh.box(ROD, 0.0005), len(paints)).point[..., :1] < 0
    seen = np.where(
        left, paints + _shine(assets, camera, poses, look, "tape"), paints + _shine(assets, camera, poses, look, "wood")
    )
    _write(assets.meshes / "rod.png", seen * IN_THE_PHOTOGRAPH)


def _shine(assets: Assets, camera: Camera, poses: Poses, look: Appearance, part: str) -> np.ndarray:
    """(3,) what the varnish of a part of the rod mirrors, over the light that falls on its paint."""
    name, hide = f"rod/{part}", (*PAINTS, *(f"rod/{other}" for other in PARTS if other != part))

    def drawn(base: float) -> np.ndarray:
        plain = replace(look.materials[name], base_color=[base] * 3, base_color_texture=None)
        now = layers(
            assets, camera, replace(look, materials=look.materials | {name: plain}), poses, 0.0, samples=256, hide=hide
        )
        return np.median(now.color[now.alpha > 0.99], axis=0)

    black, grey = drawn(0.0), drawn(0.5)
    return black / ((grey - black) / 0.5)


def _split(file: Path, first: np.ndarray) -> None:
    """Gives the triangles of an OBJ file to two materials: `tape` where `first` is true, `wood` elsewhere."""
    lines = file.read_text().splitlines()
    faces = [x for x in lines if x.startswith("f ")]
    parts = [
        ["usemtl " + name, *(f for f, mine in zip(faces, first) if mine == want)]
        for name, want in (("tape", True), ("wood", False))
    ]
    file.write_text("\n".join([x for x in lines if not x.startswith("f ")] + parts[0] + parts[1]) + "\n")


def _poses(t: np.ndarray) -> Poses:
    fallen = np.clip((np.arange(FRAMES) - STANDING[1] + 1) / (LYING[0] - STANDING[1] + 1), 0, 1)[:, None]
    pos, quat = {}, {}
    for n, name in enumerate(PAINTS):
        a, b = np.array([0.08 * (n - 1), 0.4, BLOCK[2] / 2]), np.array([0.12 * (n - 1), 0.4, BLOCK[0] / 2])
        pos[name] = a + (b - a) * fallen
        quat[name] = geom.rotvec_to_quat(fallen * [0, np.pi / 2, 0])
    pos["rod"] = np.array([0.12, 0.52, 0.06]) + np.linspace(0, 1, FRAMES)[:, None] * [-0.03, 0, 0]
    quat["rod"] = np.tile(geom.rotvec_to_quat(np.array([0, 0, 0.3])), (FRAMES, 1))
    info = {name: np.tile(np.eye(6) * 1e8, (FRAMES, 1, 1)) for name in pos}
    state = {name: np.zeros(FRAMES, int) for name in pos}
    return Poses(np.arange(FRAMES), t, pos, quat, info, state, exposure_s=0.015, readout_s=0.030)


def _look(assets: Assets, camera: Camera, poses: Poses, materials: dict[str, Material]) -> Appearance:
    """The truth. The plate is what the lamps make of a table with some grain."""
    lights = [Light("world", [SKY] * 3)]
    for place, radiance in LAMPS.items():
        lights.append(replace(rays.lamp(np.radians(place), TARGET, 1.5), radiance=[radiance] * 3))
    profile = CameraProfile(shutter_s=0.015, readout_s=0.030, psf_px=0.5, noise=[2e-5, 0.0], noise_corr_px=1.0,
                            noise_frozen=True, focus_m=0.47, aperture_m=0.002)  # fmt: skip
    materials = materials | {"support": Material(list(WOOD), roughness=0.45, ior=1.5), "wall": Material([1.0] * 3)}
    seen = rays.look(camera, SIZE, {k: v for k, v in rays.placed(assets, poses, 0.0).items() if k == "wall"}, ["wall"])
    table = (seen.owner == rays.SUPPORT)[..., None]
    plate = np.where(table, WOOD, WALL).astype(np.float32)
    look = Appearance(materials, lights, profile, plate, np.ones(SIZE[::-1], int), assets.meshes.parent / "textures")
    bare = layers(assets, camera, look, poses, 0.0, samples=256, hide=(*PAINTS, "rod"))
    grain = _pattern(seen.point * [1.0, 0.2, 1.0], 77)
    shown = blur((bare.open * grain * WOOD + bare.gloss0) * lens(profile, SIZE[::-1]), profile.psf_px)
    return replace(look, plate=np.where(table, shown, plate).astype(np.float32))
