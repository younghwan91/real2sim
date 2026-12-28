"""A crash as the camera of the film would have seen it: the car in its skin, on its way through a course, over the plate of the hall.

    worn = real2sim.car.look.Worn(skin, course)
    now = crash_layers(worn, impact, camera, look, t)       # contract.look.Layers; t in s after the first touch
    picture = contract.look.finish(now, look, seed)

The floor, z = 0, and what the car runs into stand in the plate as they were filmed, and take the car's shadow and mirror image. Their materials
are `support` and `obstacle`, those of the skin `car/<group>`. Who sits in the car is a second skin with a course of its own, in `riders/<group>`.
A camera below the floor looks through glass: nothing of the floor is drawn.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np

from ..contract import Appearance, Camera, Impact, Obstacle, Refused, geom, mesh
from ..contract.look import Layers
from .layers import Effort, Moment, Scene, _crop, _ground, _material, bend, drawn, lamp, optics_of, resized
from .parts import Part

if TYPE_CHECKING:
    from ..car.look import Worn
    from .paint import Paint

REACH = 1.5  # m of floor around the car where its shadow and mirror image still count
SMOOTH = 4  # the light on floor and wall gets so many times fewer rays than the car
CAR, RIDERS = "car", "riders"


def crash_layers(
    worn: Worn,
    impact: Impact,
    camera: Camera,
    look: Appearance,
    t: float,
    *,
    samples: int = 64,
    quick: bool = False,
    size: tuple[int, int] | None = None,
    per_light: bool = False,
    things_only: bool = False,
    paint: Paint | None = None,
    riders: Worn | None = None,
) -> Layers | list[Layers]:
    """The picture `t` s after the first touch. `samples`, `size`, `per_light` and `things_only` as in `layers`. `quick`: with a denoiser in a
    hurry. `paint`: of floor and wall, see `floor_paint`; without it the car mirrors them in the one colour of their material. Runs in the
    image `render`."""
    eye, p = camera if size is None else resized(camera, size), look.camera
    moving = {CAR: worn} | ({RIDERS: riders} if riders else {})
    scene = _hall_with(moving, impact, eye, look, paint)
    moves = {name: _moved(its, t, p.shutter_s) for name, its in moving.items()}
    crop = _crop(scene, {}, moves=moves, margin=REACH)
    # One seed for all pictures: the light that stands still on floor and wall must not boil
    effort = Effort(samples, max(samples // SMOOTH, 8), quick)
    return drawn(scene, Moment(scene.still, moves=moves), crop, effort, 0, per_light, things_only)


def floor_paint(worn: Worn, impact: Impact, camera: Camera, look: Appearance, *, samples: int = 64) -> Paint | None:
    """What floor and wall are painted with, so that they look under the lamps as in the plate: then the car mirrors the floor that was there.
    `camera` is that of the plate. None: nothing of the floor is seen."""
    from .paint import painted

    if look.plate is None or through_the_floor(camera):
        return None
    return painted(
        lambda paint: _hall_with({CAR: worn}, impact, camera, look, paint), camera, look, max(samples // SMOOTH, 8)
    )[0]


def _hall_with(moving: dict[str, Worn], impact: Impact, eye: Camera, look: Appearance, paint: Paint | None) -> Scene:
    dressed = {name: _dressed(name, worn, look) for name, worn in moving.items()}
    surfaces = {"obstacle": (_solid(impact.obstacle), np.asarray(impact.obstacle.T_world, float))}
    if not through_the_floor(eye):
        surfaces["support"] = _ground(eye), np.eye(4)
    painted_as = {name: (*its, _look_of(name, look)) for name, its in surfaces.items()}
    p, lamps = look.camera, [lamp(light, look.textures) for light in look.lights]
    return scene_of(eye, dressed, painted_as, lamps, p.shutter_s, (p.focus_m, p.aperture_m), paint)


def through_the_floor(camera: Camera) -> bool:
    return camera.T()[2, 3] < 0


def scene_of(
    camera: Camera,
    moving: dict[str, tuple[Part, list[dict[str, Any]]]],
    surfaces: dict[str, tuple[Part, np.ndarray, dict[str, Any]]],
    lamps: list[dict[str, Any]],
    shutter_s: float,
    focus: tuple[float | None, float] = (None, 0.0),
    paint: Paint | None = None,
) -> Scene:
    """Meshes whose every vertex moves, each with its materials, and what stands still: its shape, its pose (4, 4) and its material, or `paint`."""
    parts = [
        {"name": name, "body": name, "plate": False, "soft": False, "mesh": shape, "material": materials}
        for name, (shape, materials) in moving.items()
    ]
    still = {}
    for name, (shape, T, material) in surfaces.items():
        parts.append({"name": name, "body": name, "plate": True, "soft": False, "mesh": shape, "material": material})
        still[name] = T[None, :3, 3], geom.mat_to_quat(T[:3, :3])[None]
    optics, (eye, pictures) = optics_of(camera), paint.seen_from(camera) if paint else (camera, None)
    more = {
        "focus_m": focus[0],
        "aperture_m": focus[1],
        "bend": bend(camera),
        "shutter_share": 1.0 if shutter_s else None,
    }
    nothing_glows = np.zeros((1, 1, 3), np.float32)
    return Scene(camera, optics | more, optics_of(eye), parts, {}, lamps, still, nothing_glows, pictures, None)


def solid(obstacle: Obstacle) -> mesh.Mesh:
    """What the car runs into, in its own frame."""
    if obstacle.kind == "pole":
        diameter, height = obstacle.size_m
        return mesh.cylinder(diameter / 2, height).moved([diameter / 2, 0, height / 2])
    return mesh.box(obstacle.size_m).moved([obstacle.size_m[0] / 2, 0, obstacle.size_m[2] / 2])


def part_of(shape: mesh.Mesh) -> Part:
    return Part(shape.vertices, shape.faces, mesh.normals(shape), None)


def _solid(obstacle: Obstacle) -> Part:
    return part_of(solid(obstacle))


def _dressed(name: str, worn: Worn, look: Appearance) -> tuple[Part, list[dict[str, Any]]]:
    """A skin as `scene_of` takes it, in the materials `<name>/<group>`."""
    return _at_rest(worn), [_look_of(f"{name}/{group}", look) for group in worn.skin.groups]


def _look_of(name: str, look: Appearance) -> dict[str, Any]:
    material = look.materials.get(name) or look.materials.get(name.partition("/")[0])
    if material is None:
        raise Refused("no_material", f"nothing says what {name} looks like")
    return _material(material, look, "support" if name == "support" else "dynamic")


@functools.lru_cache(4)
def _at_rest(worn: Worn) -> Part:
    """The mesh, for as long as the same car and riders are drawn. Its normals come from the moved mesh, picture by picture."""
    skin = worn.skin
    uv = skin.uv[skin.faces].astype(np.float32)
    return Part(skin.rest, skin.faces, None, uv, index=skin.group, rest=skin.rest)


def _moved(worn: Worn, t: float, shutter_s: float) -> dict[str, np.ndarray]:
    opens, places, closes = worn.surface(t + shutter_s * np.array([-0.5, 0.0, 0.5]))
    faces = np.where(worn.there(t)[:, None], worn.skin.faces, worn.skin.faces[:, :1])
    # Paint that trembles while the shutter is open mirrors the mean of it
    normals = worn.normals((opens + 2 * places + closes) / 4)
    return {"places": places, "way": closes - opens, "faces": faces.astype(np.int32).ravel(), "wear": worn.wear(t),
            "normals": normals}  # fmt: skip
