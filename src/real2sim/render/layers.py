"""One picture as layers of linear light, drawn by Blender's Cycles 5.3.1 (GNU GPL, a process of its own).

    now = layers(assets, camera, look, rollout, t)            # contract.look.Layers
    picture = contract.look.finish(now, look, seed)           # display values 0..1

Two pictures are drawn at a time: the things over nothing, and the surfaces the plate shows (table, wall, whatever does not
move) lit and mirrored with the things, which are holes in them. Under a hole goes on what is next to it: with the true
light under a block, which is none, every lens blur would draw a dark line around its foot. The surfaces alone are drawn
once and kept.
Their scattered light comes without their own colour, so the plate's colour does not count twice; that colour matters
only for the light they throw back at the things. A `background` object takes shadows and mirror images as the others do,
but the light it sends to the rest of the scene is the plate as it is: nobody knows which lamps make it, or how bright it
is outside the picture.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from ..contract import Appearance, Asset, Assets, Camera, CameraProfile, Material, Refused, geom, media
from ..contract.look import Layers, lens
from . import parts as meshes
from .cycles import Blender
from .denoise import clean

MARGIN = 0.12  # m of table around the things where their shadow and reflection still count
STEPS = 32  # poses while the shutter is open, less one; fits `motion_steps` in inside.py
KEPT = 64  # pictures of the surfaces alone, one per lamp or set of lamps
FEATHER = 16  # px over which the effect of the things fades to nothing at the edge of what was drawn
PAINT = (0.005, 0.95)  # darkest and brightest colour of a painted surface

Crop = tuple[int, int, int, int]  # x0, y0, x1, y1 px
Poses = dict[str, tuple[np.ndarray, np.ndarray]]  # body -> positions (N, 3), quaternions (N, 4)


class Motion(Protocol):
    def at(self, object_id: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


def layers(
    assets: Assets,
    camera: Camera,
    look: Appearance,
    motion: Motion,
    t: float,
    *,
    samples: int = 64,
    hide: Iterable[str] = (),
    size: tuple[int, int] | None = None,
    per_light: bool = False,
) -> Layers | list[Layers]:
    """The picture taken at clip time `t`, on the camera's grid or in `size` pixels. Runs in the image `render`.

    What moves is drawn with its material, `<id>/<group>` before `<id>`; the plate shows what does not. `hide`: objects and
    `<id>/<group>` that are not there at all. An object without a pose at `t` is not there either.

    `per_light`: one `Layers` for each of `look.lights`, in their order, at radiance 1, and a last one for the light of
    the `background` objects as their materials say; `contract.look.mix` adds them up.
    """
    scene = _scene(assets, camera if size is None else _resized(camera, size), look, motion, tuple(hide))
    room = studio()
    room.load(scene)
    poses = _poses(scene, motion, t, look.camera)
    crop = _crop(scene, poses)
    seed = 0 if look.camera.noise_frozen else int(np.argmin(np.abs(camera.t - t)))
    if not per_light:
        return room.picture(scene, scene.lamps, 1.0, poses, crop, samples, seed)
    one = [[{**x, "radiance": [float(i == n)] * 3} for i, x in enumerate(scene.lamps)] for n in range(len(scene.lamps))]
    dark = [{**x, "radiance": [0.0] * 3} for x in scene.lamps]
    lit_by = [*((lamps, 0.0) for lamps in one), (dark, 1.0)]
    return [room.picture(scene, lamps, glow, poses, crop, samples, seed) for lamps, glow in lit_by]


def empty(assets: Assets, camera: Camera, look: Appearance, motion: Motion, *, samples: int = 64) -> np.ndarray:
    """(H, W, 3) what `look.plate` shows, table, wall and all else that stands still, but drawn: put it in the place of the
    plate, and no pixel of a finished picture comes from the video.

    The surfaces get the paint with which the lamps of `look` make them look as in the plate. It is seen through the
    plate's camera, so it is as sharp as the plate, already has the blur of the lens, and keeps the grain of the wood.
    Light that no paint explains, because the lamps leave a place too dark, the surface gives off by itself.
    """
    scene = _scene(assets, camera, look, motion, ())
    room = studio()
    room.load(scene)
    return room.empty(scene, samples) * lens(look.camera, look.plate.shape[:2])


# --- the scene ---------------------------------------------------------------------------------------


@dataclass
class Scene:
    """What Blender gets. `parts` move with their `body`; the bodies in `still` have one pose for the whole clip."""

    camera: Camera
    optics: dict[str, Any]  # the camera as `inside.py` takes it
    parts: list[dict[str, Any]]  # {name, body, mesh, plate: whether the plate shows it, material}, see `inside.py`
    corners: dict[str, np.ndarray]  # part -> (8, 3) corners of its box, in the frame of its body
    lamps: list[dict[str, Any]]
    still: Poses
    plate: np.ndarray  # (H, W, 3) the light that came from there, before the lens; background objects glow with it


def _resized(camera: Camera, size: tuple[int, int]) -> Camera:
    scale = np.diag([size[0] / camera.size[0], size[1] / camera.size[1], 1.0])
    return dataclasses.replace(camera, size=tuple(size), K=scale @ camera.K)


def _scene(assets: Assets, camera: Camera, look: Appearance, motion: Motion, hide: tuple[str, ...]) -> Scene:
    if camera.T_world_cam.ndim != 2:
        raise Refused("moving_camera", "one plate cannot serve a camera that moves")
    if np.abs(camera.dist).max() > 0.01:
        raise Refused("lens_distortion", f"{camera.dist}: only a straight lens can be drawn so far")
    if look.plate is None:
        raise Refused("no_plate", "the look has no picture of the empty scene")
    parts, corners, still = [], {}, {}

    def add(name: str, body: str, role: str, mesh: meshes.Part) -> None:
        material = look.materials.get(name) or look.materials.get(name.partition("/")[0])
        if material is None and role != "background":
            raise Refused("no_material", f"nothing says what {name} looks like")
        corners[name] = _box(mesh.vertices)
        parts.append({"name": name, "body": body, "mesh": mesh, "plate": role in ("support", "static", "background"),
                      "material": _material(material, look, role)})  # fmt: skip

    add("support", "support", "support", _ground(camera))
    still["support"] = np.zeros((1, 3)), np.eye(4)[:1]
    for asset in assets.items:
        if asset.id not in hide:
            if asset.role in ("static", "background"):
                still[asset.id] = _still(asset, motion, camera)
            for group, mesh in _mesh(assets.visual_path(asset.id)).items():
                name = f"{asset.id}/{group}" if group else asset.id
                if name not in hide:
                    add(name, asset.id, asset.role, mesh)
    p = look.camera
    window = p.shutter_s + p.readout_s
    optics = {"size": list(camera.size), "K": camera.K.tolist(), "T": camera.T_world_cam.tolist(), "focus_m": p.focus_m,
              "aperture_m": p.aperture_m, "shutter_share": p.shutter_s / window if window > 0 else None}  # fmt: skip
    lamps = [{"kind": x.kind, **{k: np.asarray(getattr(x, k), float).tolist() for k in ("radiance", "pos", "quat", "size")}}
             for x in look.lights]  # fmt: skip
    light = look.plate / lens(look.camera, look.plate.shape[:2])
    if light.shape[1::-1] != tuple(camera.size):
        light = cv2.resize(light, tuple(camera.size), interpolation=cv2.INTER_AREA)
    return Scene(camera, optics, parts, corners, lamps, still, light.astype(np.float32))


@functools.lru_cache(64)
def _parts_of(path: Path, stamp: tuple[int, int]) -> dict[str, meshes.Part]:
    return meshes.read(path)


def _mesh(path: Path) -> dict[str, meshes.Part]:
    stat = path.stat()
    return _parts_of(path, (stat.st_mtime_ns, stat.st_size))


def _still(asset: Asset, motion: Motion, camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    if asset.role == "background":  # its mesh is in world coordinates
        return np.zeros((1, 3)), np.eye(4)[:1]
    pos, quat = _at(motion, asset.id, camera.t)
    known = np.flatnonzero(np.isfinite(pos).all(-1) & np.isfinite(quat).all(-1))[:1]
    if not len(known):
        raise Refused("no_pose", f"{asset.id} stands still, but nobody measured where")
    return pos[known], quat[known]


def _at(motion: Motion, object_id: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        return motion.at(object_id, t)
    except KeyError:
        raise Refused("no_pose", f"the motion does not know {object_id}") from None


def _material(m: Material | None, look: Appearance, role: str) -> dict[str, Any]:
    strength = {"strength": list(map(float, m.base_color)) if m else [1.0] * 3} if role == "background" else {}
    m = m or Material()
    made = {"roughness": m.roughness, "ior": m.ior, "metallic": m.metallic, "coat": m.coat, **strength}
    if (
        strength
    ):  # its colour is a factor on the light it gives off; the camera sees any colour, for only the light counts
        return {**made, "base_color": [0.5] * 3}
    if not m.base_color_texture:
        return {**made, "base_color": list(map(float, m.base_color))}
    if look.textures is None:
        raise Refused("no_textures", f"{m.base_color_texture} is named, but the look has no textures")
    file = Path(look.textures).resolve() / m.base_color_texture
    if role == "support":  # nobody says how the picture lies on it; its mean is enough for the light it throws back
        return {**made, "base_color": geom.srgb_to_linear(media.read_image(file) / 255).mean((0, 1)).tolist()}
    return {**made, "texture": str(file)}


def _ground(camera: Camera) -> meshes.Part:
    """The plane z = 0 around the point the camera looks at, as far as it lies in front of the camera."""
    T = camera.T_world_cam
    eye, ahead = T[:3, 3], T[:3, 2]
    if eye[2] <= 0 or ahead[2] > -0.05:
        raise Refused("camera_not_looking_down", "the support plane is not what the camera sees")
    distance = eye[2] / -ahead[2]
    middle, reach = eye + distance * ahead, 5 * distance
    square = [middle + reach * np.array([x, y, 0.0]) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    depth = [(p - eye) @ ahead - 0.05 * distance for p in square]
    kept = []
    for i, (p, d) in enumerate(zip(square, depth)):
        q, e = square[i - 1], depth[i - 1]
        if (d > 0) != (e > 0):
            kept.append(q + (p - q) * e / (e - d))
        if d > 0:
            kept.append(p)
    vertices = np.array(kept) * [1, 1, 0]
    faces = np.array([[0, i, i + 1] for i in range(1, len(kept) - 1)])
    return meshes.Part(vertices, faces, np.broadcast_to([0.0, 0.0, 1.0], (len(faces), 3, 3)).copy(), None)


def _box(points: np.ndarray) -> np.ndarray:
    low, high = points.min(0), points.max(0)
    return np.where(np.indices((2, 2, 2)).reshape(3, -1).T, high, low)


# --- where things are ----------------------------------------------------------------------------------


def _poses(scene: Scene, motion: Motion, t: float, p: CameraProfile) -> Poses:
    """All poses while the shutter is open for any row; one pose for what stands still."""
    times = t + (p.shutter_s + p.readout_s) * (np.arange(STEPS + 1) / STEPS - 0.5)
    poses = dict(scene.still)
    for body in {part["body"] for part in scene.parts if not part["plate"]}:
        pos, quat = _at(motion, body, times)
        known = np.flatnonzero(np.isfinite(pos).all(-1) & np.isfinite(quat).all(-1))
        if STEPS // 2 not in known:
            continue
        nearest = known[np.abs(np.arange(len(times))[:, None] - known).argmin(1)]
        pos, quat = pos[nearest], quat[nearest]
        rests = np.ptp(pos, axis=0).max() < 1e-6 and geom.quat_angle(quat, quat[:1]).max() < 1e-5
        middle = slice(STEPS // 2, STEPS // 2 + 1)
        poses[body] = (pos[middle], quat[middle]) if rests else (pos, quat)
    return poses


def _crop(scene: Scene, poses: Poses) -> Crop | None:
    """The part of the picture with the things, their mirror images and MARGIN of table around them."""
    points = []
    around = np.array([[x, y, 0.0] for x in (-MARGIN, MARGIN) for y in (-MARGIN, MARGIN)])
    for part in scene.parts:
        if part["body"] in poses and not part["plate"]:
            pos, quat = poses[part["body"]]
            at = np.einsum("tij,cj->tci", geom.quat_to_mat(quat), scene.corners[part["name"]]) + pos[:, None]
            at = at.reshape(-1, 3)
            points += [at, at * [1, 1, -1], ((at * [1, 1, 0])[:, None] + around).reshape(-1, 3)]
    if not points:
        return None
    pixels, depth = scene.camera.project(np.concatenate(points))
    if depth.min() < 0.01:  # something is beside or behind the camera
        return (0, 0, *scene.camera.size)
    x0, y0 = np.clip(np.floor(pixels.min(0)) - FEATHER, 0, scene.camera.size).astype(int)
    x1, y1 = np.clip(np.ceil(pixels.max(0)) + FEATHER, 0, scene.camera.size).astype(int)
    return (int(x0), int(y0), int(x1), int(y1)) if x1 - x0 > 1 and y1 - y0 > 1 else None


# --- drawing -------------------------------------------------------------------------------------------


@dataclass
class Bare:
    """The surfaces without the things."""

    open: np.ndarray  # (H, W, 3) as in `Layers`
    gloss: np.ndarray  # (H, W, 3)
    normal: np.ndarray  # (H, W, 3) guides for the denoiser, free of noise
    surface: np.ndarray  # (H, W) share of the pixel that shows a surface


@functools.cache
def studio() -> Studio:
    return Studio()


class Studio:
    """The Blender process, what it has loaded, and the light on the surfaces alone, which one clip needs only once."""

    def __init__(self) -> None:
        self.blender = Blender()
        self.shape = self.ground = ""  # digests of what is loaded: all geometry; the look of the surfaces
        self.painted: dict[str, dict[str, Any]] = {}
        self.lit_by: tuple[list, float] | None = None  # lamps, strength of the glow of the background
        self.bare: dict[str, Bare] = {}
        self.count = 0
        self.took: list[dict[str, Any]] = []  # of every picture drawn, for the notes of a run

    def load(self, scene: Scene) -> None:
        """Send what differs from the last scene."""
        plate = str(self._store("plate", scene.plate))
        materials = {p["name"]: p["material"] for p in scene.parts}
        materials |= {name: {**m, "glows": plate} for name, m in materials.items() if "strength" in m}
        shape = _digest(scene.optics, [(p["name"], p["body"], p["plate"], p["mesh"]) for p in scene.parts])
        if shape != self.shape:
            parts = [{**p, "mesh": str(self._mesh(p["mesh"])), "material": materials[p["name"]]} for p in scene.parts]
            self.blender.ask("scene", camera=scene.optics, plate=scene.optics, parts=parts, lamps=scene.lamps)
            self.shape, self.painted, self.lit_by = shape, dict(materials), (scene.lamps, 1.0)
        self._paint(materials)
        ground = _digest(shape, {p["name"]: materials[p["name"]] for p in scene.parts if p["plate"]})
        if ground != self.ground:
            self.ground = ground
            self.bare.clear()

    def _paint(self, materials: dict[str, dict[str, Any]]) -> None:
        new = {name: m for name, m in materials.items() if self.painted.get(name) != m}
        if new:
            self.blender.ask("paint", materials=new)
            self.painted |= new
            self.lit_by = None  # a new glow starts at its full strength

    def _shine(self, lamps: list[dict[str, Any]], glow: float) -> None:
        if self.lit_by != (lamps, glow):
            self.blender.ask("lamps", lamps=lamps, glow=glow)
        self.lit_by = (lamps, glow)

    def picture(
        self, scene: Scene, lamps: list, glow: float, poses: Poses, crop: Crop | None, samples: int, seed: int
    ) -> Layers:
        self._shine(lamps, glow)
        bare = self._bare(scene, samples)
        height, width = bare.surface.shape
        color, alpha = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32)
        lit, gloss1 = bare.open.copy(), bare.gloss.copy()
        if crop:
            here = np.s_[crop[1] : crop[3], crop[0] : crop[2]]
            arrays = self._draw(["things", "with"], crop, samples, seed, poses)
            drawn = arrays["things/Combined"]
            color[here], alpha[here] = drawn[..., :3], np.clip(drawn[..., 3], 0, 1)
            seen = np.clip(arrays["with/Combined"][..., 3] / np.maximum(bare.surface[here], 1e-3), 0, 1)
            scattered, mirrored = _light(arrays, "with")
            weight = _feather(crop, scene.camera.size)
            for whole, now in ((lit, scattered * seen[..., None]), (gloss1, mirrored)):
                now = clean(_filled(now, seen), bare.normal[here], bare.surface[here])
                whole[here] += weight * (now - whole[here])
        return Layers(color, alpha, lit, bare.open.copy(), bare.gloss.copy(), gloss1)

    def _bare(self, scene: Scene, samples: int) -> Bare:
        key = _digest(self.lit_by, samples)
        if key not in self.bare:
            arrays = self._draw(["without"], (0, 0, *scene.camera.size), samples, 0, scene.still)
            normal, surface = arrays["without/Normal"], arrays["without/Combined"][..., 3]
            self.bare[key] = Bare(*(clean(x, normal, surface) for x in _light(arrays, "without")), normal, surface)
            if len(self.bare) > KEPT:
                del self.bare[next(iter(self.bare))]
        return self.bare[key]

    def empty(self, scene: Scene, samples: int) -> np.ndarray:
        """The surfaces alone, painted so that they look like the plate. The first picture, painted with the plate itself,
        tells how much light there is to scatter; the second one is the result."""
        self._shine(scene.lamps, 1.0)
        surfaces = {p["name"]: self.painted[p["name"]] for p in scene.parts if p["plate"]}
        paint, rest = np.clip(scene.plate, *PAINT), np.zeros_like(scene.plate)
        for _ in range(2):
            files = {"paint": str(self._store("paint", paint)), "rest": str(self._store("rest", rest))}
            self._paint({name: {**m, **files} for name, m in surfaces.items()})
            arrays = self._draw(["without"], (0, 0, *scene.camera.size), samples, 0, scene.still, pinhole=True)
            normal, surface = arrays["without/Normal"], arrays["without/Combined"][..., 3]
            if (surface < 0.99).mean() > 1e-3:
                raise Refused(
                    "no_background", f"{(surface < 0.99).mean():.1%} of the picture shows nothing that has a shape"
                )
            scattered, mirrored = (clean(x, normal, surface) for x in _light(arrays, "without"))
            color = arrays["without/Diffuse Color"]
            drawn = color * scattered + mirrored + arrays["without/Emission"]
            white = scattered * color / paint  # what a white paint would scatter
            paint = np.clip((scene.plate - mirrored) / np.maximum(white, 1e-3), *PAINT)
            rest = np.maximum(scene.plate - mirrored - white * paint, 0)
        self._paint(surfaces)
        return drawn

    def _draw(
        self, names: list[str], crop: Crop, samples: int, seed: int, poses: Poses, pinhole: bool = False
    ) -> dict[str, np.ndarray]:
        self.count += 1
        out = self.blender.folder / f"picture{self.count}"
        plain = {body: [pos.tolist(), quat.tolist()] for body, (pos, quat) in poses.items()}
        what = {"out": str(out), "layers": names, "crop": list(crop), "samples": samples, "seed": seed}
        took = self.blender.ask("draw", **what, poses=plain, pinhole=pinhole)
        self.took.append({"layers": names, "pixels": (crop[2] - crop[0]) * (crop[3] - crop[1]), **took})
        file = out.with_suffix(".npz")
        with np.load(file) as arrays:
            found = {name: arrays[name] for name in arrays.files}
        file.unlink()
        return found

    def _store(self, kind: str, array: np.ndarray) -> Path:
        path = self.blender.folder / f"{kind}-{_digest(array)}.npy"
        if not path.exists():
            np.save(path, np.asarray(array, np.float32))
        return path

    def _mesh(self, part: meshes.Part) -> Path:
        path = self.blender.folder / f"mesh-{_digest(part)}.npz"
        if not path.exists():
            np.savez(path, **{k: v for k, v in vars(part).items() if v is not None})
        return path


def _light(arrays: dict[str, np.ndarray], name: str) -> tuple[np.ndarray, np.ndarray]:
    """What the surfaces scatter, without their colour and as the mean over the part of the pixel that shows them, and
    what they mirror, as the mean over the whole pixel. Both with their noise."""

    def passed(kind: str) -> np.ndarray:
        return arrays[f"{name}/{kind} Direct"] + arrays[f"{name}/{kind} Indirect"]

    return passed("Diffuse"), passed("Glossy") * arrays[f"{name}/Glossy Color"]


def _filled(light: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """`light` (H, W, 3) is the mean over pixels of which only the share `seen` (H, W) gave any: the mean over that share,
    and where it is small what is around it."""
    known = np.minimum(seen * 5, 1)[..., None]
    mine = light * known / np.maximum(seen[..., None], 1e-6)
    height, width = seen.shape
    if known.min() == 1 or min(height, width) < 4:
        return mine
    half = ((width + 1) // 2, (height + 1) // 2)
    small = _filled(*(cv2.resize(x, half, interpolation=cv2.INTER_AREA) for x in (mine, known)))
    return mine + (1 - known) * cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _feather(crop: Crop, size: tuple[int, int]) -> np.ndarray:
    """(h, w, 1) 1 inside, falling to 0 at those edges of the crop that lie inside the picture."""
    sides = []
    for low, high, end in ((crop[1], crop[3], size[1]), (crop[0], crop[2], size[0])):
        at = np.arange(low, high) + 0.5
        near = np.minimum(at - low + (low == 0) * FEATHER, high - at + (high == end) * FEATHER)
        sides.append(np.clip(near / FEATHER, 0, 1))
    return (sides[0][:, None] * sides[1][None, :])[..., None].astype(np.float32)


def _digest(*values: Any) -> str:
    found = hashlib.blake2b(digest_size=12)

    def feed(value: Any) -> None:
        if isinstance(value, np.ndarray):
            found.update(str((value.shape, value.dtype)).encode() + np.ascontiguousarray(value).tobytes())
        elif dataclasses.is_dataclass(value):
            feed(list(vars(value).values()))
        elif isinstance(value, (list, tuple)):
            found.update(b"[")
            for item in value:
                feed(item)
        else:
            found.update(json.dumps(value, sort_keys=True).encode() + b";")

    feed(values)
    return found.hexdigest()
