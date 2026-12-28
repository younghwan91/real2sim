"""A crash as the camera of the film would have seen it: the car in its skin, on its way through a course, over the plate of the hall.

    worn = real2sim.car.look.Worn(skin, course)
    now = crash_layers(worn, impact, camera, look, t)       # contract.look.Layers; t in s after the first touch
    picture = contract.look.finish(now, look, seed)

The floor, z = 0, and what the car runs into stand in the plate as they were filmed, and take the car's shadow and mirror image. Their materials
are `support` and `obstacle`, those of the skin `car/<group>`. A camera below the floor looks through glass: nothing of the floor is drawn.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import numpy as np

from ..contract import Appearance, Camera, Impact, Obstacle, Refused, geom, mesh
from ..contract.look import Layers, lens
from .layers import Effort, Moment, Scene, _crop, _ground, _material, bend, drawn, lamp, optics_of, resized
from .parts import Part

if TYPE_CHECKING:
    from ..car.look import Worn

REACH = 1.5  # m of floor around the car where its shadow and mirror image still count
SMOOTH = 4  # the light on floor and wall gets so many times fewer rays than the car
CAR = "car"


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
) -> Layers | list[Layers]:
    """The picture `t` s after the first touch. `samples`, `size`, `per_light` and `things_only` as in `layers`. `quick`: with a denoiser in a
    hurry. Runs in the image `render`."""
    skin, eye = worn.skin, camera if size is None else resized(camera, size)
    materials = [_look_of(f"{CAR}/{group}", look) for group in skin.groups]
    surfaces = {"obstacle": (_solid(impact.obstacle), np.asarray(impact.obstacle.T_world, float))}
    if not through_the_floor(eye):
        surfaces["support"] = _ground(eye), np.eye(4)
    plate = (
        np.zeros((*eye.size[::-1], 3), np.float32)
        if look.plate is None
        else look.plate / lens(look.camera, look.plate.shape[:2])
    )
    lamps = [lamp(light, look.textures) for light in look.lights]
    p = look.camera
    scene = scene_of(eye, (_at_rest(worn), materials), {name: (*its, _look_of(name, look)) for name, its in surfaces.items()},
                     lamps, p.shutter_s, (p.focus_m, p.aperture_m), plate)  # fmt: skip
    moves = {CAR: _moved(worn, t, p.shutter_s)}
    crop = _crop(scene, {}, moves=moves, margin=REACH)
    # One seed for all pictures: the light that stands still on floor and wall must not boil
    effort = Effort(samples, max(samples // SMOOTH, 8), quick)
    return drawn(scene, Moment(scene.still, moves=moves), crop, effort, 0, per_light, things_only)


def through_the_floor(camera: Camera) -> bool:
    return camera.T()[2, 3] < 0


def scene_of(
    camera: Camera,
    car: tuple[Part, list[dict[str, Any]]],
    surfaces: dict[str, tuple[Part, np.ndarray, dict[str, Any]]],
    lamps: list[dict[str, Any]],
    shutter_s: float,
    focus: tuple[float | None, float] = (None, 0.0),
    plate: np.ndarray | None = None,
) -> Scene:
    """A car whose every vertex moves, with its materials, and what stands still: its shape, its pose (4, 4) and its material."""
    parts = [{"name": CAR, "body": CAR, "plate": False, "soft": False, "mesh": car[0], "material": car[1]}]
    still = {}
    for name, (shape, T, material) in surfaces.items():
        parts.append({"name": name, "body": name, "plate": True, "soft": False, "mesh": shape, "material": material})
        still[name] = T[None, :3, 3], geom.mat_to_quat(T[:3, :3])[None]
    optics = optics_of(camera)
    more = {
        "focus_m": focus[0],
        "aperture_m": focus[1],
        "bend": bend(camera),
        "shutter_share": 1.0 if shutter_s else None,
    }
    light = np.zeros((1, 1, 3), np.float32) if plate is None else plate.astype(np.float32)
    return Scene(camera, optics | more, optics, parts, {}, lamps, still, light, None, None)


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


def _look_of(name: str, look: Appearance) -> dict[str, Any]:
    material = look.materials.get(name) or look.materials.get(name.partition("/")[0])
    if material is None:
        raise Refused("no_material", f"nothing says what {name} looks like")
    return _material(material, look, "support" if name == "support" else "dynamic")


@functools.lru_cache(2)
def _at_rest(worn: Worn) -> Part:
    """The mesh, for as long as the same car is drawn. Its normals come from the moved mesh, picture by picture."""
    skin = worn.skin
    uv = skin.uv[skin.faces].astype(np.float32)
    return Part(skin.rest, skin.faces, None, uv, index=skin.group, rest=skin.rest)


def _moved(worn: Worn, t: float, shutter_s: float) -> dict[str, np.ndarray]:
    opens, places, closes = worn.surface(t + shutter_s * np.array([-0.5, 0.0, 0.5]))
    faces = np.where(worn.there(t)[:, None], worn.skin.faces, worn.skin.faces[:, :1])
    return {"places": places, "way": closes - opens, "faces": faces.astype(np.int32).ravel(), "wear": worn.wear(t)}
