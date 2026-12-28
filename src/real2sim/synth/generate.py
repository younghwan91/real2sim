"""Make a clip whose every hidden truth is known: simulate a scene, film it, write the artifacts.

    truth = make("domino", "out/domino")
    truth.load("camera"), truth.dir("clip"), truth.view("right").load("masks")

`cache.cached` does the same once and keeps the result.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import mujoco
import numpy as np

from ..contract import (
    Appearance,
    Asset,
    Assets,
    Camera,
    CameraProfile,
    Clip,
    Frames,
    Masks,
    Material,
    ObjectInfo,
    Poses,
    Rollout,
    geom,
    look,
    media,
)
from ..contract.mesh import principal, solid, write_obj
from . import physics, scenes
from .render import Eye, Placed, Renderer, band_times, sub_times
from .stage import Stage
from .truth import Truth

# The shutter of the first real clip, a little dark in the corners, sensor noise. No lens blur: `look.finish` would
# take most of the time a clip costs. Pass `camera=CameraProfile(psf_px=0.6, ...)` where it matters.
LOOK = CameraProfile(vignette=[-0.10, -0.05, 0.0], shutter_s=0.015, readout_s=0.030, noise=[1.5e-4, 2e-6])
# Pixels that a thing may move between two sub-images of an exposure, and within one band of a mask.
STEP_PX, BAND_PX = 2.0, 1.0
FINE = 4  # A lens with distortion needs outlines on smaller pixels: light can be interpolated, a body's number cannot.

# Clip times (...) -> poses of all bodies (..., B, 3), (..., B, 4), and the vertices of soft ones, see `Renderer.place`.
Motion = Callable[[np.ndarray], tuple]


def make(
    scene: str,
    out: str | Path,
    *,
    seed: int = 0,
    take: int = 0,
    size: tuple[int, int] = (640, 360),
    fps: float = 30.0,
    frames: int | None = None,
    camera: CameraProfile = LOOK,
    dist: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0),
    views: tuple[str, ...] = ("left", "right"),
    samples: int = 8,
    sun: Sequence[float] | None = None,
) -> Truth:
    """Write every artifact of one clip under `out`, which must not exist yet.

    `take` 1, 2, ... film the same scene again from other start positions and are marked `holdout`, like the side
    `views`. `scene`: one of `scenes.SCENES`, or `pillow`, see `bending`. `frames`: None films until the scene is at rest. `camera` is the look: shutter, readout, blur, noise;
    `dist` the lens distortion k1 k2 p1 p2 k3; `samples` the fewest sub-images per exposure, see `render`; `sun` where the key light
    stands, see `scenes.lit_from`.
    """
    if camera.focus_m is not None:
        raise ValueError("the synthetic camera has no focus distance")
    if camera.readout_s > 10 * camera.shutter_s:
        raise ValueError("a rolling shutter needs an exposure of at least a tenth of the readout")
    if scene == "pillow":
        from . import bending

        if take or np.any(dist):
            raise ValueError("the pillow has one take, filmed with a straight lens")
        return bending.make(
            out, seed=seed, size=size, fps=fps, frames=frames, camera=camera, views=views, samples=samples, sun=sun
        )
    out = Path(out)
    out.mkdir(parents=True)
    stage = scenes.build(scene, seed, take, sun)
    count = frames or round(stage.seconds * fps)
    t = np.arange(count) / fps

    _write_assets(stage, out / "assets")
    params = stage.params(f"synth.{scene}")
    params.save(out / "params")
    rollout = physics.simulate(physics.write_scene(stage, out / "scene", count / fps), params)
    rollout.save(out / "rollout")
    motion = _motion(stage, rollout)

    asked = {"scene": scene, "seed": seed, "take": take}
    objects = [ObjectInfo(b.id, b.label, b.role, "owner", "synthetic") for b in stage.bodies]
    eyes = {name: Eye(stage.views[name].camera(size, t, np.array(dist))) for name in ("main", *views)}
    largest = np.max([e.drawn.size for e in eyes.values()], 0) * (FINE if np.any(dist) else 1)
    renderer = Renderer(stage, tuple(int(x) for x in largest), samples)
    try:
        for index, (name, eye) in enumerate(eyes.items()):
            folder = out if name == "main" else out / "views" / name
            eye.camera.save(folder / "camera")
            first_noise = int(np.random.SeedSequence([seed, take, index]).generate_state(1)[0])
            seen, appearance = _film(renderer, eye, camera, motion, folder, first_noise, clean=name == "main")
            Clip(folder / "clip" / "clip.mp4", size, t, view=name, static_camera=True, exposure_s=camera.shutter_s,
                 readout_s=camera.readout_s, holdout=take > 0 or name != "main",
                 source={"synthetic": True, **asked}).save(folder / "clip")  # fmt: skip
            shown = {b.id: seen == i for i, b in enumerate(stage.bodies)}
            Masks(objects, size, np.arange(count), {i: Masks.pack(m) for i, m in shown.items()}).save(folder / "masks")
            if name == "main":
                _write_poses(stage, eye.camera, shown, motion, camera, out / "poses")
                _write_appearance(stage, appearance, out / "appearance")
    finally:
        renderer.close()
    note = {**asked, "size": size, "fps": fps, "dist": dist, "samples": samples, "sun": sun, "camera": asdict(camera),
            "engine": rollout.engine, "physics": rollout.settings}  # fmt: skip
    (out / "note.json").write_text(json.dumps(note, indent=1) + "\n")
    return Truth(out)


def _motion(stage: Stage, rollout: Rollout) -> Motion:
    """The poses of all bodies, in the stage's order. The first exposure opens before the rollout starts; until then a
    body coasts with its first velocity."""

    def at(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        early = np.minimum(t - rollout.t[0], 0)[..., None]
        poses = []
        for b in stage.bodies:
            if b.motion:
                poses.append([x.reshape(*t.shape, -1) for x in b.motion(t.reshape(-1))])
            else:
                pos, quat = rollout.at(b.id, t)
                poses.append([pos + early * b.linvel, geom.quat_mul(geom.rotvec_to_quat(early * b.angvel), quat)])
        return np.stack([pos for pos, _ in poses], -2), np.stack([quat for _, quat in poses], -2)

    return at


# --- pictures --------------------------------------------------------------------------------------


def _film(
    renderer: Renderer, eye: Eye, profile: CameraProfile, motion: Motion, folder: Path, first_noise: int, clean: bool
) -> tuple[np.ndarray, Appearance]:
    """Write the video and, if `clean`, the `frames` without noise. Return which body each pixel shows, (F, H, W), and
    the look with the clean plate. Only what moved since the last frame is drawn again."""
    camera, shutter, readout = eye.camera, profile.shutter_s, profile.readout_s
    bare = renderer.bare(eye)
    shape = bare.shape[:2]
    color, alpha, shadow = np.zeros_like(bare), np.zeros(shape, np.float32), np.ones_like(bare)
    sharp = Eye(camera, FINE) if np.any(camera.dist) else eye
    ids = np.full(sharp.drawn.size[::-1], -1, np.int8)
    lens = look.vignette(profile, camera.size[::-1])[..., None] * np.asarray(profile.gain, np.float32)
    plate = look.blur(eye.on_grid(bare) * lens, profile.psf_px)
    noisy = Appearance({}, [], profile, plate, np.zeros(plate.shape[:2], int))
    noiseless = replace(noisy, camera=replace(profile, noise=[0.0, 0.0]))
    images = folder / "frames" / "images"
    if clean:
        images.mkdir(parents=True)
    no_gloss = np.zeros(plate.shape, np.float32)  # matte surfaces mirror nothing
    all_open = np.ones(plate.shape, np.float32)  # `shadow` is the ratio already
    speed = _speed(renderer, eye, motion, shutter + readout)
    counts = renderer.samples * np.ceil(np.clip(speed * shutter / STEP_PX / renderer.samples, 1, 4)).astype(int)
    bands = np.ceil(np.clip(speed * readout / BAND_PX, 1, camera.size[1] / 4)).astype(int)
    seen, video = [], []
    before: Placed | None = None
    boxes = np.zeros((len(renderer.bodies), 4), int)
    start = time.perf_counter()
    for f, t in enumerate(camera.t):
        placed = renderer.place(*motion(t + sub_times(shutter, readout, counts[f])))
        moved = np.ones(len(boxes), bool) if before is None else _moved(before, placed)
        if moved.any():
            now = np.where(moved[:, None], renderer.reach(eye, placed), boxes)
            window = _union(np.concatenate([boxes[moved], now[moved]]))
            before, boxes = placed, now
            if window:
                part = np.s_[window[1] : window[3], window[0] : window[2]]
                color[part], alpha[part], behind = renderer.layers(eye, window, placed, shutter, readout, counts[f])
                shadow[part] = _shadow(behind, bare[part], alpha[part])
                placed = renderer.place(*motion(t + band_times(readout, bands[f])))
                x0, y0, x1, y1 = window = tuple(sharp.fine * x for x in window)
                ids[y0:y1, x0:x1] = renderer.segment(sharp, window, placed)
        seen.append(sharp.on_grid(ids, cv2.INTER_NEAREST).copy())
        layers = look.Layers(*(eye.on_grid(x) for x in (color, alpha, shadow)), all_open, no_gloss, no_gloss)
        video.append(_to_8_bits(look.finish(layers, noisy, first_noise + f)))
        if clean:
            picture = _to_8_bits(look.finish(layers, noiseless, 0))
            cv2.imwrite(str(images / f"{f:06d}.png"), picture[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    seconds = (time.perf_counter() - start) / len(camera.t)
    (folder / "clip").mkdir()
    media.write_video(folder / "clip" / "clip.mp4", np.stack(video), 1 / (camera.t[1] - camera.t[0]))
    if clean:
        name = f"synth@mujoco-{mujoco.__version__}"
        Frames(images, camera.size, camera.t, "full", renderer=name, seconds_per_frame=seconds).save(images.parent)
    seen = np.stack(seen)
    return seen, replace(noisy, plate_count=(seen < 0).sum(0))


def _speed(renderer: Renderer, eye: Eye, motion: Motion, span: float) -> np.ndarray:
    """(F,) pixels per second of the fastest corner of any body, within `span` seconds around each frame."""
    if span <= 0:
        return np.zeros(len(eye.camera.t))
    corners = renderer.corners(renderer.place(*motion(eye.camera.t[:, None] + span * np.linspace(-0.5, 0.5, 5))))
    steps = np.diff(eye.drawn.project(corners)[0], axis=1)  # (F, 4, B, 8, 2)
    return np.linalg.norm(steps, axis=-1).max((1, 2, 3)) * 4 / span


def _moved(before: Placed, now: Placed) -> np.ndarray:
    """(B,) whether a body changed its place, by more than a thousandth of a millimetre or of a degree, within the frame
    in which it was last drawn or since."""
    moved = np.zeros(now[0].shape[1], bool)
    for old, new, limit in zip(before, now, (1e-6, 1e-5)):
        both = np.concatenate([old, new])
        moved |= np.abs(both - both[-1:]).reshape(len(both), len(moved), -1).max((0, 2)) > limit
    for n, x in now.bent.items():
        both = np.concatenate([before.bent[n], x])
        moved[n] |= np.abs(both - both[-1:]).max() > 5e-5
    return moved


def _union(boxes: np.ndarray) -> tuple[int, int, int, int] | None:
    """One window around all that have an area."""
    boxes = boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
    return (*boxes[:, :2].min(0), *boxes[:, 2:].max(0)) if len(boxes) else None


def _shadow(behind: np.ndarray, bare: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Factor on the background's light. Under a body it is unknown and continues what is next to it, because the lens
    blur mixes both."""
    free = (1 - alpha)[..., None]
    factor = behind / np.maximum(bare * free, 1e-6)
    around = cv2.blur(factor * free, (5, 5)) / np.maximum(cv2.blur(free, (5, 5))[..., None], 1e-6)
    return np.where(free > 0.01, factor, np.where(around > 0, around, 1)).astype(np.float32)


def _to_8_bits(display: np.ndarray) -> np.ndarray:
    return np.round(display * 255).astype(np.uint8)


# --- artifacts -------------------------------------------------------------------------------------


def _write_assets(stage: Stage, folder: Path) -> None:
    meshes = folder / "meshes"
    meshes.mkdir(parents=True)
    items = []
    for b in stage.bodies:
        for name, mesh in {f"{b.id}.obj": b.mesh, **b.hulls}.items():
            write_obj(meshes / name, mesh)
        media.write_image(meshes / f"{b.id}.png", _paint(b.color) if b.texture is None else b.texture)
        items.append(Asset(b.id, b.role, b.shapes, f"{b.id}.obj", b.volume, list(b.inertia), list(b.inertia_quat),
                           b.symmetry, b.surface, f"{b.id}.png", "truth"))  # fmt: skip
    for i, (mesh, color) in stage.background.items():
        write_obj(meshes / f"{i}.obj", mesh)
        media.write_image(meshes / f"{i}.png", _paint(color))
        volume, _, inertia = solid(mesh)
        moments, axes = principal(inertia)
        items.append(Asset(i, "background", [], f"{i}.obj", volume, list(moments), list(axes), texture=f"{i}.png",
                           method="truth"))  # fmt: skip
    Assets(items, meshes, metric=True, size_sigma=0.0).save(folder)


def _paint(color: tuple[float, float, float]) -> np.ndarray:
    """A small sRGB image of one linear colour."""
    return np.broadcast_to(_to_8_bits(geom.linear_to_srgb(np.array(color))), (8, 8, 3)).copy()


def _write_poses(
    stage: Stage, camera: Camera, shown: dict[str, np.ndarray], motion: Motion, profile: CameraProfile, folder: Path
) -> None:
    """The poses in every frame that shows at least one pixel of the body; the rollout has the rest."""
    table: dict[str, dict] = {"pos": {}, "quat": {}, "info": {}, "state": {}}
    every_pos, every_quat = motion(camera.t)
    for n, b in enumerate(stage.bodies):
        pos, quat, visible = every_pos[:, n].copy(), every_quat[:, n].copy(), shown[b.id].any((1, 2))
        pixels = camera.project(np.einsum("fij,vj->fvi", geom.quat_to_mat(quat), b.mesh.vertices) + pos[:, None])[0]
        inside = ((pixels > 0) & (pixels < camera.size)).all(-1).any(-1)
        pos[~visible], quat[~visible] = np.nan, np.nan
        table["pos"][b.id], table["quat"][b.id] = pos, quat
        table["info"][b.id] = 1e10 * np.eye(6) * visible[:, None, None]
        table["state"][b.id] = np.where(visible, 0, np.where(inside, 1, 2))  # tracked, hidden, out_of_frame
    Poses(np.arange(len(camera.t)), camera.t, **table, metric=True, exposure_s=profile.shutter_s,
          readout_s=profile.readout_s).save(folder)  # fmt: skip


def _write_appearance(stage: Stage, appearance: Appearance, folder: Path) -> None:
    textures = folder / "textures"
    textures.mkdir(parents=True)

    def matte(color: tuple[float, float, float], image: np.ndarray | None, name: str) -> Material:
        """All light is reflected evenly in every direction. A texture stands instead of the colour."""
        if image is None:
            return Material(list(color), roughness=1.0, ior=1.0)
        media.write_image(textures / f"{name}.png", image)
        return Material([1.0, 1.0, 1.0], f"{name}.png", roughness=1.0, ior=1.0)

    materials = {b.id: matte(b.color, b.texture, b.id) for b in stage.bodies}
    materials |= {i: matte(color, None, i) for i, (_, color) in stage.background.items()}
    materials["support"] = matte((1, 1, 1), stage.table, "support")
    replace(appearance, materials=materials, lights=stage.lights, textures=textures).save(folder)
