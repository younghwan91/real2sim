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

With a `Paint` the surfaces are drawn in colour as well, and no pixel of the picture comes from the plate; see `paint.py`.

A soft thing has no pose: the motion gives the vertices of its drawn mesh, and they are taken at as many moments of the exposure
as their path needs. A `drawn` one, a strap, is a rigid thing whose pose follows from its rope.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import struct
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import cv2
import numpy as np

from ..contract import Appearance, Asset, Assets, Camera, CameraProfile, Light, Material, Refused, geom, media
from ..contract.look import Layers, lens
from . import parts as meshes
from .cycles import Blender
from .denoise import clean

if TYPE_CHECKING:
    from .paint import Paint

MARGIN = 0.12  # m of table around the things where their shadow and reflection still count
STEPS = 32  # poses while the shutter is open, less one; fits `motion_steps` in inside.py
STRAIGHT = 0.05  # px by which a soft thing may miss its path between two of the moments at which it is drawn
MISSED = 0.05  # px by which a drawn ray may miss the place where a bent lens throws it
FARTHEST = 5.0  # focal lengths beside its axis: no lens that is described by a polynomial sees farther
KEPT = 64  # pictures of the surfaces alone, one per lamp or set of lamps
FEATHER = 16  # px over which the effect of the things fades to nothing at the edge of what was drawn

Crop = tuple[int, int, int, int]  # x0, y0, x1, y1 px
Poses = dict[str, tuple[np.ndarray, np.ndarray]]  # body -> positions (N, 3), quaternions (N, 4)
Bends = dict[str, np.ndarray]  # part of a soft body -> (1, 3, 5, 9, 17 or 33 moments, V, 3) m, world
Moves = dict[str, dict[str, np.ndarray]]  # part that goes straight meanwhile -> what `_move` in `inside.py` takes


@dataclass
class Moment:
    """Where everything is while the shutter is open: what shifts and turns, what bends, and what goes straight. What is in none of them is
    not there."""

    poses: Poses
    bends: Bends = field(default_factory=dict)
    moves: Moves = field(default_factory=dict)


@dataclass(frozen=True)
class Effort:
    """Rays per pixel, on what moves and on the surfaces around it. `quick`: see `inside.draw`."""

    samples: int
    around: int
    quick: bool = False


class Motion(Protocol):
    def at(self, object_id: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...

    def surface(self, assets: Assets, object_id: str, t: np.ndarray) -> np.ndarray:
        """(*t.shape, V, 3) m, world: the vertices of the visual mesh. Only asked for things that are `soft`."""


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
    paint: Paint | None = None,
    things_only: bool = False,
) -> Layers | list[Layers]:
    """The picture taken at clip time `t`, on the camera's grid or in `size` pixels. Runs in the image `render`.

    What moves is drawn with its material, `<id>/<group>` before `<id>`; the plate shows what does not. `hide`: objects and
    `<id>/<group>` that are not there at all. An object without a pose at `t` is not there either.

    `per_light`: one `Layers` for each of `look.lights`, in their order, at radiance 1, and a last one for the light of
    the `background` objects as their materials say; `contract.look.mix` adds them up.

    `paint`: the surfaces have this look instead of the one in their materials, and `lit` and `open` hold their colour, so
    that `open + gloss0` is the picture of the empty scene, see `paint.without_plate`. `camera` may then be any camera.

    `things_only`: `color` and `alpha` are all that is wanted. The light on the surfaces, most of the work, is not drawn, and
    the other four are zero.
    """
    scene = _scene(assets, camera if size is None else resized(camera, size), look, motion, tuple(hide), paint)
    poses, bends = _poses(scene, motion, t, look.camera), _bends(scene, motion, t, look.camera)
    seed = 0 if look.camera.noise_frozen else int(np.argmin(np.abs(camera.t - t)))
    effort = Effort(samples, samples)
    return drawn(scene, Moment(poses, bends), _crop(scene, poses, bends), effort, seed, per_light, things_only)


def drawn(
    scene: Scene, moment: Moment, crop: Crop | None, effort: Effort, seed: int, per_light: bool, things_only: bool
) -> Layers | list[Layers]:
    """One picture, or one for every lamp, see `layers`."""
    room = studio()
    room.load(scene)
    if not per_light:
        return room.picture(scene, scene.lamps, 1.0, moment, crop, effort, seed, things_only)
    one = [[{**x, "radiance": [float(i == n)] * 3} for i, x in enumerate(scene.lamps)] for n in range(len(scene.lamps))]
    dark = [{**x, "radiance": [0.0] * 3} for x in scene.lamps]
    lit_by = [*((lamps, 0.0) for lamps in one), (dark, 1.0)]
    return [room.picture(scene, lamps, glow, moment, crop, effort, seed, things_only) for lamps, glow in lit_by]


def whole(scene: Scene, moment: Moment, samples: int, quick: bool = False) -> np.ndarray:
    """(H, W, 4) linear light and cover: everything in one picture, over nothing. `quick`: see `inside.draw`."""
    room = studio()
    room.load(scene)
    room.shine(scene.lamps, 1.0)
    return room.draw({"whole": samples}, (0, 0, *scene.camera.size), 0, moment, quick=quick)["whole/Combined"]


# --- the scene ---------------------------------------------------------------------------------------


@dataclass
class Scene:
    """What Blender gets. `parts` move with their `body`; the bodies in `still` have one pose for the whole clip."""

    camera: Camera
    optics: dict[str, Any]  # the camera as `inside.py` takes it
    projector: dict[str, Any]  # the camera from which `plate` and `paint` are thrown onto the surfaces, likewise
    parts: list[dict[str, Any]]  # {name, body, mesh, plate: whether the plate shows it, material}, see `inside.py`
    corners: dict[str, np.ndarray]  # part -> (8, 3) corners of its box, in the frame of its body
    lamps: list[dict[str, Any]]
    still: Poses
    plate: np.ndarray  # (H, W, 3) the light that came from there, before the lens; background objects glow with it
    paint: dict[str, dict[str, np.ndarray]] | None  # part -> its pictures `color`, `shine` and `rest`, see `paint.py`
    assets: Assets


def resized(camera: Camera, size: tuple[int, int]) -> Camera:
    scale = np.diag([size[0] / camera.size[0], size[1] / camera.size[1], 1.0])
    return dataclasses.replace(camera, size=tuple(size), K=scale @ camera.K)


def _scene(
    assets: Assets,
    camera: Camera,
    look: Appearance,
    motion: Motion,
    hide: tuple[str, ...] = (),
    paint: Paint | None = None,
) -> Scene:
    eye, pictures = paint.seen_from(camera) if paint else (camera, None)
    if camera.T_world_cam.ndim != 2:
        raise Refused("moving_camera", "one plate cannot serve a camera that moves")
    if look.plate is None:
        raise Refused("no_plate", "the look has no picture of the empty scene")
    parts, corners, still = [], {}, {}
    soft = {a.id for a in assets.items if a.soft}

    def add(name: str, body: str, role: str, mesh: meshes.Part) -> None:
        material = look.materials.get(name) or look.materials.get(name.partition("/")[0])
        if material is None and role != "background":
            raise Refused("no_material", f"nothing says what {name} looks like")
        corners[name] = _box(mesh.vertices)
        parts.append({"name": name, "body": body, "mesh": mesh, "plate": role in ("support", "static", "background"),
                      "soft": body in soft, "material": _material(material, look, role)})  # fmt: skip

    add("support", "support", "support", _table(assets.support) if assets.support else _ground(eye))
    still["support"] = np.zeros((1, 3)), np.eye(4)[:1]
    for asset in assets.items:
        if asset.id not in hide:
            if look.painted_on.get(asset.id) not in (None, assets.mesh_sha256(asset.id)):
                raise Refused(
                    "other_mesh", f"the textures of {asset.id} were painted on another mesh than {asset.visual}"
                )
            if asset.role in ("static", "background"):
                still[asset.id] = _still(asset, motion, eye)
            for group, mesh in _mesh(assets.visual_path(asset.id)).items():
                name = f"{asset.id}/{group}" if group else asset.id
                if name not in hide:
                    add(name, asset.id, asset.role, mesh)
    p = look.camera
    window = p.shutter_s + p.readout_s
    projector, optics = (optics_of(c) for c in (eye, camera))
    optics |= {"focus_m": p.focus_m, "aperture_m": p.aperture_m, "bend": bend(camera)}
    optics |= {"shutter_share": p.shutter_s / window if window > 0 else None}
    lamps = [lamp(light, look.textures) for light in look.lights]
    light = (look.plate / lens(look.camera, look.plate.shape[:2])).astype(np.float32)
    if paint:  # which may go on beyond the borders of the plate
        above, aside = ((n - m) // 2 for n, m in zip(eye.size[::-1], light.shape))
        light = np.pad(light, ((above, above), (aside, aside), (0, 0)), "edge")
    return Scene(camera, optics, projector, parts, corners, lamps, still, light, pictures, assets)


def optics_of(camera: Camera) -> dict[str, Any]:
    """A camera as `inside.py` takes it. `reach`: so many focal lengths beside its axis lies the farthest that it sees."""
    if np.any(camera.dist[2:4]):
        raise Refused("lens_distortion", f"{camera.dist}: a lens that does not bend alike all around cannot be drawn")
    came = np.linspace(0, FARTHEST, 5001)
    lands = geom.distort(np.stack([came, 0 * came], -1), camera.dist)[:, 0]
    # Beyond the picture the numbers of a lens may even turn back
    over = (lands >= _corner(camera)) | (np.gradient(lands) <= 0)
    return {"size": list(camera.size), "K": camera.K.tolist(), "T": camera.T_world_cam.tolist(),
            "dist": camera.dist[[0, 1, 4]].tolist(), "reach": float(came[over.argmax()] if over.any() else FARTHEST)}  # fmt: skip


def _corner(camera: Camera) -> float:
    """How far from the axis the farthest corner of the picture is, in focal lengths."""
    corners = np.array([[x, y] for x in (0, camera.size[0]) for y in (0, camera.size[1])]) - camera.K[:2, 2]
    return float(np.linalg.norm(corners / np.diag(camera.K)[:2], axis=1).max())


def bend(camera: Camera) -> list[float]:
    """[a1, a2, a3, a4]: a ray that lands r focal lengths beside the axis came in at the angle a1 r + a2 r^2 + ..., rad. Empty for a
    straight lens."""
    if not np.any(camera.dist):
        return []
    f = camera.K[0, 0]
    if abs(camera.K[1, 1] / f - 1) > 1e-6:
        raise Refused("lens_distortion", "a bent lens cannot be drawn on pixels that are not square")
    lands = np.linspace(0, _corner(camera), 500)
    came = lands.copy()
    for _ in range(50):
        came = lands * came / np.maximum(geom.distort(np.stack([came, 0 * came], -1), camera.dist)[:, 0], 1e-12)
    powers = lands[:, None] ** np.arange(1, 5)
    made = np.linalg.lstsq(powers, np.arctan(came), rcond=None)[0]
    if (off := f * np.abs(powers @ made - np.arctan(came)).max()) > MISSED:
        raise Refused("lens_distortion", f"{camera.dist}: the lens can only be drawn to {off:.2f} px")
    return made.tolist()


def lamp(light: Light, textures: Path | None) -> dict[str, Any]:
    """A light as `inside.py` takes it."""
    numbers = {k: np.asarray(getattr(light, k), float).tolist() for k in ("radiance", "pos", "quat", "size")}
    if light.picture and textures is None:
        raise Refused("no_textures", f"{light.picture} is named, but the look has no textures")
    return {"kind": light.kind, **numbers, "picture": light.picture and str(Path(textures).resolve() / light.picture)}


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
    made = plain(m) | strength
    for name in ("worn", "inner"):  # what shows where it has come off, and on its other side
        if other := getattr(m, name):
            if other not in look.materials:
                raise Refused("no_material", f"nothing says what {other} looks like")
            made[name] = _material(dataclasses.replace(look.materials[other], worn="", inner=""), look, role)
    if strength:  # what the camera sees of it is the light that falls on it, so any colour does
        return {**made, "base_color": [0.5] * 3}
    if not m.base_color_texture:
        return {**made, "base_color": list(map(float, m.base_color))}
    if look.textures is None:
        raise Refused("no_textures", f"{m.base_color_texture} is named, but the look has no textures")
    file = Path(look.textures).resolve() / m.base_color_texture
    if role == "support":  # nobody says how the picture lies on it; its mean is enough for the light it throws back
        return {**made, "base_color": geom.srgb_to_linear(media.read_image(file) / 255).mean((0, 1)).tolist()}
    own = file.with_name(f"{file.stem}.glow{file.suffix}")  # light it gives off by itself, on the same mesh
    return {**made, "texture": str(file)} | ({"own": str(own)} if own.exists() else {})


def plain(m: Material) -> dict[str, Any]:
    """What `inside.py` wants to know of every material, whatever its colour is."""
    names = ("roughness", "ior", "metallic", "coat", "coat_roughness", "through", "clear", "glow")
    return {name: getattr(m, name) for name in names}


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


def _table(corners: list[list[float]]) -> meshes.Part:
    """The table top with its outline, (x, y) counter-clockwise seen from above."""
    vertices = np.column_stack([np.asarray(corners, float), np.zeros(len(corners))])
    faces = np.array([[0, i, i + 1] for i in range(1, len(corners) - 1)])
    return meshes.Part(vertices, faces, np.broadcast_to([0.0, 0.0, 1.0], (len(faces), 3, 3)).copy(), None)


def _box(points: np.ndarray) -> np.ndarray:
    low, high = points.min(0), points.max(0)
    return np.where(np.indices((2, 2, 2)).reshape(3, -1).T, high, low)


# --- where things are ----------------------------------------------------------------------------------


def _poses(scene: Scene, motion: Motion, t: float, p: CameraProfile) -> Poses:
    """All poses while the shutter is open for any row; one pose for what stands still."""
    times = t + (p.shutter_s + p.readout_s) * (np.arange(STEPS + 1) / STEPS - 0.5)
    poses = dict(scene.still)
    for body in {part["body"] for part in scene.parts if not part["plate"] and not part["soft"]}:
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


def _bends(scene: Scene, motion: Motion, t: float, p: CameraProfile) -> Bends:
    """Where the drawn vertices of the soft things are while the shutter is open: at one moment when nothing moves, else at so
    many that twice as many would find them on straight lines."""
    window = p.shutter_s + p.readout_s
    eye, ahead = scene.camera.T()[:3, 3], scene.camera.T()[:3, 2]
    bends = {}
    for body in sorted({part["body"] for part in scene.parts if part["soft"]}):

        def places(share: np.ndarray, body: str = body) -> np.ndarray:
            return motion.surface(scene.assets, body, t + window * share)

        middle = places(np.zeros(1))
        near = max(float(((middle - eye) @ ahead).min()), 0.05)
        least = STRAIGHT * near / scene.camera.K[0, 0]  # m
        ends = places(np.array([-0.5, 0.5])) if window else middle
        picked = middle
        if np.linalg.norm(ends - middle, axis=-1).max() > least:
            picked = np.concatenate([ends[:1], middle, ends[1:]])
            while len(picked) <= STEPS:
                count = len(picked) - 1
                between = places((np.arange(count) + 0.5) / count - 0.5)
                off = np.linalg.norm((picked[1:] + picked[:-1]) / 2 - between, axis=-1).max()
                if off < least:
                    break
                both = np.empty((2 * count + 1, *picked.shape[1:]))
                both[::2], both[1::2] = picked, between
                picked = both
        for part in scene.parts:
            if part["body"] == body:
                bends[part["name"]] = picked[:, part["mesh"].lines]
    return bends


def _crop(
    scene: Scene, poses: Poses, bends: Bends | None = None, moves: Moves | None = None, margin: float = MARGIN
) -> Crop | None:
    """The part of the picture with the things, their mirror images and so much of the floor around them."""
    points = []
    around = np.array([[x, y, 0.0] for x in (-margin, margin) for y in (-margin, margin)])
    for part in scene.parts:
        if part["body"] in poses and not part["plate"]:
            pos, quat = poses[part["body"]]
            at = np.einsum("tij,cj->tci", geom.quat_to_mat(quat), scene.corners[part["name"]]) + pos[:, None]
            at = at.reshape(-1, 3)
            points += [at, at * [1, 1, -1], ((at * [1, 1, 0])[:, None] + around).reshape(-1, 3)]
    for places in (*(bends or {}).values(), *(move["places"] for move in (moves or {}).values())):
        at = _box(places.reshape(-1, 3))
        points += [at, at * [1, 1, -1], ((at * [1, 1, 0])[:, None] + around).reshape(-1, 3)]
    if not points:
        return None
    pixels, depth = scene.camera.project(np.concatenate(points))
    if depth.min() < 0.01 or np.isnan(pixels).any():  # beside or behind the camera, or beyond what its lens can see
        return (0, 0, *scene.camera.size)
    x0, y0 = np.clip(np.floor(pixels.min(0)) - FEATHER, 0, scene.camera.size).astype(int)
    x1, y1 = np.clip(np.ceil(pixels.max(0)) + FEATHER, 0, scene.camera.size).astype(int)
    return (int(x0), int(y0), int(x1), int(y1)) if x1 - x0 > 1 and y1 - y0 > 1 else None


# --- drawing -------------------------------------------------------------------------------------------


@dataclass
class Bare:
    """The surfaces without the things. The two lights are clean; all else is free of noise from the start, and the same
    for all lamps."""

    scattered: np.ndarray  # (H, W, 3) light that a white surface would scatter
    mirrored: np.ndarray  # (H, W, 3) light that a perfect mirror as rough as the surface would throw back
    color: np.ndarray  # (H, W, 3) share of `scattered` that the surface does scatter
    mirror: np.ndarray  # (H, W, 3) share of `mirrored` that it does throw back
    rest: np.ndarray  # (H, W, 3) light it gives off by itself
    normal: np.ndarray  # (H, W, 3)
    surface: np.ndarray  # (H, W) share of the pixel that shows a surface
    shows: np.ndarray  # (H, W) which surface, counted from 1; 0: none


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
        plate = str(self.store("plate", scene.plate))
        materials = {p["name"]: self._with_files(p["material"]) for p in scene.parts}
        materials |= {name: {**m, "glows": plate} for name, m in materials.items() if "strength" in m}
        for name, pictures in (scene.paint or {}).items():
            files = {kind: str(self.store(kind, picture)) for kind, picture in pictures.items()}
            materials[name] = materials[name] | files
        shape = _digest(
            scene.optics,
            scene.projector,
            [[p[k] for k in ("name", "body", "plate", "soft", "mesh")] for p in scene.parts],
        )
        if shape != self.shape:
            parts = [{**p, "mesh": str(self._mesh(p["mesh"])), "material": materials[p["name"]]} for p in scene.parts]
            lamps = self._with_pictures(scene.lamps)
            self.blender.ask("scene", camera=scene.optics, plate=scene.projector, parts=parts, lamps=lamps)
            self.shape, self.painted, self.lit_by = shape, dict(materials), (scene.lamps, 1.0)
        self._paint(materials)
        ground = _digest(shape, {p["name"]: materials[p["name"]] for p in scene.parts if p["plate"]})
        if ground != self.ground:
            self.ground = ground
            self.bare.clear()

    def _with_files(self, material: Any) -> Any:
        """A material, or a list of them, with copies of its textures and of those of the materials inside it."""
        if isinstance(material, list):
            return [self._with_files(one) for one in material]
        files = {k: self._texture(material[k]) for k in ("texture", "own") if k in material}
        return {**material, **files, **{k: self._with_files(material[k]) for k in ("worn", "inner") if k in material}}

    def _paint(self, materials: dict[str, dict[str, Any]]) -> None:
        new = {name: m for name, m in materials.items() if self.painted.get(name) != m}
        if new:
            self.blender.ask("paint", materials=new)
            self.painted |= new
            self.lit_by = None  # a new glow starts at its full strength

    def shine(self, lamps: list[dict[str, Any]], glow: float) -> None:
        if self.lit_by != (lamps, glow):
            self.blender.ask("lamps", lamps=self._with_pictures(lamps), glow=glow)
        self.lit_by = (lamps, glow)

    def _with_pictures(self, lamps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The lamps with copies of their pictures: Blender's side writes beside a picture what it reads instead."""
        return [{**one, "picture": self._texture(one["picture"])} if one["picture"] else one for one in lamps]

    def picture(
        self, scene: Scene, lamps: list, glow: float, moment: Moment, crop: Crop | None, effort: Effort, seed: int,
        things_only: bool = False,
    ) -> Layers:  # fmt: skip
        self.shine(lamps, glow)
        width, height = scene.camera.size
        color, alpha = np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32)
        if crop:
            here = np.s_[crop[1] : crop[3], crop[0] : crop[2]]
            wanted = {"things": effort.samples} | ({} if things_only else {"with": effort.around})
            arrays = self.draw(wanted, crop, seed, moment, quick=effort.quick)
            drawn = arrays["things/Combined"]
            color[here], alpha[here] = drawn[..., :3], np.clip(drawn[..., 3], 0, 1)
        if things_only:
            return Layers(color, alpha, *np.zeros((4, height, width, 3), np.float32))
        bare = self.bare_light(scene, effort.around)
        light = bare.scattered.copy(), bare.mirrored.copy()
        if crop:
            seen = np.clip(arrays["with/Combined"][..., 3] / np.maximum(bare.surface[here], 1e-3), 0, 1)
            # Beyond the end of a table there is nothing whose light could change, only what the denoiser made of nothing.
            weight = _feather(crop, scene.camera.size) * np.clip(2 * bare.surface[here] - 1, 0, 1)[..., None]
            for whole, now in zip(light, _light(arrays, "with")):
                now = clean(_filled(now * seen[..., None], seen), bare.normal[here], bare.surface[here], effort.quick)
                whole[here] += weight * (now - whole[here])
        lit, open_ = (x * bare.color + bare.rest if scene.paint else x for x in (light[0], bare.scattered.copy()))
        return Layers(color, alpha, lit, open_, bare.mirrored * bare.mirror, light[1] * bare.mirror)

    def bare_light(self, scene: Scene, samples: int) -> Bare:
        """The surfaces alone, under the lamps that shine now."""
        key = _digest(self.lit_by, samples)
        if key not in self.bare:
            whole = (0, 0, *scene.camera.size)
            arrays = self.draw({"without": samples}, whole, 0, Moment(scene.still))
            normal, surface = arrays["without/Normal"], arrays["without/Combined"][..., 3]
            light = [clean(x, normal, surface) for x in _light(arrays, "without")]
            if self.bare:  # the same surfaces under other lamps
                self.bare[key] = dataclasses.replace(
                    next(iter(self.bare.values())), scattered=light[0], mirrored=light[1]
                )
            else:
                if scene.paint and scene.optics["focus_m"]:  # the plate, and so the paint, was out of focus already
                    arrays = self.draw({"without": 4}, whole, 0, Moment(scene.still), pinhole=True)
                shares = (arrays[f"without/{name}"] for name in ("Diffuse Color", "Glossy Color", "Emission"))
                shows = arrays["without/Object Index"][..., 0].round().astype(np.uint8)
                self.bare[key] = Bare(*light, *shares, normal, surface, shows)
            if len(self.bare) > KEPT:
                del self.bare[next(iter(self.bare))]
        return self.bare[key]

    def draw(
        self, samples: dict[str, int], crop: Crop, seed: int, moment: Moment, pinhole: bool = False, quick: bool = False
    ) -> dict[str, np.ndarray]:
        """The passes of view layers, each with so many rays per pixel, see `inside.py`."""
        self.count += 1
        out = self.blender.folder / f"picture{self.count}"
        plain = {body: [pos.tolist(), quat.tolist()] for body, (pos, quat) in moment.poses.items()}
        what = {"out": str(out), "samples": samples, "crop": list(crop), "seed": seed}
        caches = {}
        for number, (part, places) in enumerate(moment.bends.items()):
            file = out.with_name(f"{out.name}-{number}.pc2")
            _write_cache(file, places)
            caches[part] = [str(file), len(places)]
        moved = {part: str(out.with_name(f"{out.name}-{part}.npz")) for part in moment.moves}
        for part, file in moved.items():
            np.savez(file, **moment.moves[part])
        took = self.blender.ask("draw", **what, poses=plain, bends=caches, moves=moved, pinhole=pinhole, quick=quick)
        for file in (*(cache for cache, _ in caches.values()), *moved.values()):
            Path(file).unlink()
        self.took.append({"samples": samples, "pixels": (crop[2] - crop[0]) * (crop[3] - crop[1]), **took})
        file = out.with_suffix(".npz")
        with np.load(file) as arrays:
            found = {name: arrays[name] for name in arrays.files}
        file.unlink()
        return found

    def store(self, kind: str, array: np.ndarray) -> Path:
        path = self.blender.folder / f"{kind}-{_digest(array)}.npy"
        if not path.exists():
            np.save(path, np.asarray(array, np.float32))
        return path

    def _texture(self, file: str) -> str:
        """A copy named after its content: Cycles keeps a picture by its name, also when the file is written again."""
        content = Path(file).read_bytes()
        path = self.blender.folder / f"texture-{hashlib.sha256(content).hexdigest()[:16]}{Path(file).suffix}"
        if not path.exists():
            path.write_bytes(content)
        return str(path)

    def _mesh(self, part: meshes.Part) -> Path:
        path = self.blender.folder / f"mesh-{_digest(part)}.npz"
        if not path.exists():
            np.savez(path, **{k: v for k, v in vars(part).items() if v is not None})
        return path


def _write_cache(path: Path, places: np.ndarray) -> None:
    """(T, V, 3) as a PC2 file, which Blender's Mesh Cache modifier plays."""
    moments, vertices = places.shape[:2]
    with path.open("wb") as file:
        file.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, vertices, 0.0, 1.0, moments))
        file.write(np.ascontiguousarray(places, "<f4").tobytes())


def _light(arrays: dict[str, np.ndarray], name: str) -> list[np.ndarray]:
    """What the surfaces scatter and what they mirror, without the share that their material makes of it, as the mean over
    the part of the pixel that shows them. Both with their noise."""
    return [arrays[f"{name}/{kind} Direct"] + arrays[f"{name}/{kind} Indirect"] for kind in ("Diffuse", "Glossy")]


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
