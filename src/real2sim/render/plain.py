"""A computed crash as a film within minutes: the car in plain colours in a plain hall, seen by the camera of the film. Not a pixel of the film
is used, so it needs neither a plate nor the paint of the car.

    drawing = Plain(structure, course, impact, camera, dress="car", exposure_s=0.001, samples=16)
    picture = drawing.at(0.045)      # (H, W, 3) uint8, 0.045 s after the first touch

`car` is painted as the laboratory did it, the parts below in the colours that tell them apart in the film from the pit. In `strain` every sheet
has the colour of its plastic strain, and the outer panels are ghosts.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from ..contract import Camera, Course, Impact, Material, Obstacle, Structure, geom, mesh
from .layers import Scene, _optics, bend, plain, studio
from .parts import Part

CREASE = np.deg2rad(
    35
)  # an edge that is bent by more than this at the start is an edge, not a facet of something round
LOOKS = {
    "paint": Material([0.30, 0.004, 0.012], roughness=0.35, coat=1.0),
    "glass": Material(clear=[0.80, 0.86, 0.85], roughness=0.0),
    "lamp": Material([0.60, 0.62, 0.62], roughness=0.15, coat=1.0),
    "rubber": Material([0.014, 0.014, 0.015], roughness=0.7),
    "wheel": Material([0.030, 0.030, 0.032], roughness=0.35, coat=0.3),
    "plastic": Material([0.045, 0.045, 0.048], roughness=0.5),
    "bare": Material([0.50, 0.52, 0.53], roughness=0.4),
    "engine": Material([0.30, 0.31, 0.32], roughness=0.4),
    "seat": Material([0.20, 0.18, 0.16], roughness=0.9),
    "trim": Material([0.060, 0.058, 0.056], roughness=0.6),
    "vinyl": Material([0.35, 0.17, 0.08], roughness=0.5),
    "cloth": Material([0.02, 0.05, 0.20], roughness=0.9),
    "bag": Material([0.62, 0.55, 0.48], roughness=0.9),
    "belt": Material([0.05, 0.05, 0.05], roughness=0.7),
}
# What the laboratory painted for its cameras in the pit: words of the makers for the parts, and the colour. The first that fits counts
PIT = (
    (r"engine(cover|oilpan)", [0.008, 0.030, 0.28]),
    (r"enginetransmission", [0.42, 0.07, 0.012]),
    (r"subf?rame(bottom|top)", [0.38, 0.22, 0.10]),
    (r"aarm.*|suspensionrear(axel|arm.).*|rearsuspensiondrum.*", [0.52, 0.27, 0.02]),
    (r"gastank", [0.42, 0.008, 0.015]),
    (r"floorsuppo?rt[23].*|rail(inner|outer).*|floorrearrail.*", [0.008, 0.11, 0.06]),
)
SCALE = (  # plastic strain and its colour, linear
    (0.00, [0.45, 0.47, 0.50]),
    (0.02, [0.45, 0.47, 0.50]),
    (0.06, [0.85, 0.68, 0.16]),
    (0.18, [0.80, 0.20, 0.03]),
    (0.40, [0.38, 0.01, 0.06]),
    (0.80, [0.06, 0.00, 0.08]),
)
GHOST = 0.10  # how much of an outer panel is there when the parts below it are to be seen
FLOOR, WALL = Material([0.30, 0.31, 0.30], roughness=0.25), Material([0.62, 0.62, 0.60], roughness=0.7)
EXPOSURE = 1.0


class Plain:
    """One crash, one camera, one dress. The Blender process keeps the scene, a picture only moves the vertices."""

    def __init__(
        self,
        structure: Structure,
        course: Course,
        impact: Impact,
        camera: Camera,
        *,
        dress: str,
        exposure_s: float,
        samples: int,
    ) -> None:
        if dress not in ("car", "strain"):
            raise ValueError(f"dress is car or strain, not {dress}")
        self.course, self.exposure_s, self.samples = course, exposure_s, samples
        self.faces, part, self.shell = _faces(structure)
        materials, index = _painted(structure, part) if dress == "car" else _by_strain(structure, part)
        car = Part(course.nodes(0.0), self.faces, None, None, index=index, crease=CREASE)
        below = camera.T()[2, 3] < 0  # through a floor of glass
        lamps = [x | {"picture": str(studio().store("board", x.pop("board"))), "seen": True} if "board" in x else x
                 for x in _lamps(impact, below, dress)]  # fmt: skip
        self.scene = _scene(camera, {"car": (car, materials)}, _hall(impact.obstacle, below), lamps, exposure_s)

    def at(self, t: float) -> np.ndarray:
        room, scene = studio(), self.scene
        room.load(scene)
        room.shine(scene.lamps, 1.0)
        whole = (0, 0, *scene.camera.size)
        drawn = room._draw(["whole"], whole, self.samples, 0, scene.still, moves={"car": self._moved(t)})
        light = drawn["whole/Combined"][..., :3]
        return np.round(255 * np.clip(geom.linear_to_srgb(EXPOSURE * np.maximum(light, 0)), 0, 1)).astype(np.uint8)

    def _moved(self, t: float) -> dict[str, np.ndarray]:
        opens, places, closes = self.course.nodes(t + self.exposure_s * np.array([-0.5, 0.0, 0.5]))
        known = np.maximum(self.shell, 0)
        strain = np.where(self.shell < 0, 0, self.course.strained(t)[known]).astype(np.float32)
        there = (self.shell < 0) | (self.course.gone[known] > t)
        corners = np.where(there[:, None], self.faces, self.faces[:, :1])
        real = np.c_[np.ones((len(corners), 3), bool), self.faces[:, 2] != self.faces[:, 3]]
        return {"places": places, "way": closes - opens, "faces": corners[real].astype(np.int32), "value": strain}


def _faces(structure: Structure) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(M, 4) corners, (M,) rows of the parts, and (M,) rows of the shells, -1 for a side of a solid. Of sheets that share their nodes, such
    as the layers of a windshield, one is enough."""
    faces, part = structure.faces()
    shell = np.arange(len(faces))
    shell[len(structure.shells) :] = -1
    once = np.sort(np.unique(np.sort(faces, 1), axis=0, return_index=True)[1])
    return faces[once], part[once], shell[once]


def _painted(structure: Structure, part: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
    """The materials, and the number of one for every face, given the `part` (M,) that each belongs to."""
    materials, number = [plain(m) | {"base_color": m.base_color} for m in LOOKS.values()], []
    for _, color in PIT:
        materials.append(plain(LOOKS["bare"]) | {"base_color": color})
    for its in structure.parts:
        fits = [k for k, (pattern, _) in enumerate(PIT) if re.fullmatch(pattern, its.name.lower())]
        number.append(len(LOOKS) + fits[0] if fits else list(LOOKS).index(its.look))
    return materials, np.array(number)[part]


def _by_strain(structure: Structure, part: np.ndarray) -> tuple[list[dict[str, Any]], np.ndarray]:
    dull = plain(Material(roughness=0.6)) | {"scale": SCALE}
    ghosts = np.zeros(len(structure.parts), int)
    ghosts[
        structure.rows(*(name for name in ("outer panels", "glass", "seats", "dashboard") if name in structure.groups))
    ] = 1
    return [dull, dull | {"cover": GHOST}], ghosts[part]


# --- the hall ----------------------------------------------------------------------------------------


def _hall(obstacle: Obstacle, below: bool) -> dict[str, tuple[mesh.Mesh, Material, np.ndarray]]:
    """What stands still: the mesh, its material and its pose (4, 4)."""
    T = np.asarray(obstacle.T_world, float)
    if obstacle.kind == "pole":
        diameter, height = obstacle.size_m
        shape = mesh.cylinder(diameter / 2, height).moved([diameter / 2, 0, height / 2])
    else:
        shape = mesh.box(obstacle.size_m).moved([obstacle.size_m[0] / 2, 0, obstacle.size_m[2] / 2])
    made = {"obstacle": (shape, WALL, T)}
    if not below:
        made["floor"] = (mesh.box([40, 40, 0.1]).moved([0, 0, -0.05]), FLOOR, T)
    return made


def _lamps(impact: Impact, below: bool, dress: str) -> list[dict[str, Any]]:
    """Two banks of small lamps, left and right above the way of the car, and two soft ones in the pit. For the colours of the strain light
    from everywhere, which makes no glare."""
    if dress == "strain":
        return [_lamp("world", [0.95, 0.95, 0.95])]
    ahead, middle = np.asarray(impact.T_world_car)[:3, 0], np.asarray(impact.T_world_car)[:3, 3]
    aside, above = np.asarray(impact.T_world_car)[:3, 1], np.array([0.0, 0.0, 1.0])
    made = [_lamp("world", [0.10, 0.11, 0.11])]
    for side in (-1, 1):
        at = middle - 1.8 * ahead + 4.2 * side * aside + 3.0 * above
        made.append(_bank(at, middle - 1.8 * ahead + 0.8 * above, ahead, (7.0, 1.5), (4, 14), 26.0))
        if below:
            at = middle - 1.2 * ahead + 1.6 * side * aside - 2.6 * above
            made.append(_bank(at, middle - 1.2 * ahead, ahead, (3.0, 0.5), (1, 1), 14.0))
    return made


def _bank(
    at: np.ndarray,
    toward: np.ndarray,
    along: np.ndarray,
    size: tuple[float, float],
    lamps: tuple[int, int],
    light: float,
) -> dict[str, Any]:
    """Rows and columns of `lamps` on a dark board of this `size`, whose long side lies `along` and which faces `toward`."""
    back = (at - toward) / np.linalg.norm(at - toward)
    right = along - (along @ back) * back
    right /= np.linalg.norm(right)
    turn = geom.mat_to_quat(np.stack([right, np.cross(back, right), back], 1))
    high, wide = (24, 16) if max(lamps) > 1 else (1, 1)
    cell = np.zeros((high, wide), np.float32)
    cell[high // 5 : high - high // 5, wide // 8 : wide - wide // 8] = 1.0
    board = np.tile(cell, lamps)[..., None] * np.float32([0.86, 1.0, 1.0])
    return _lamp("area", [light] * 3, at.tolist(), turn.tolist(), list(size)) | {"board": board}


def _lamp(
    kind: str, radiance: list[float], pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0), size=(1.0, 1.0)
) -> dict[str, Any]:
    return {"kind": kind, "radiance": radiance, "pos": list(pos), "quat": list(quat), "size": list(size), "picture": ""}


def _scene(
    camera: Camera,
    moved: dict[str, tuple[Part, list[dict[str, Any]]]],
    surfaces: dict[str, tuple[mesh.Mesh, Material, np.ndarray]],
    lamps: list[dict[str, Any]],
    exposure_s: float,
) -> Scene:
    optics = _optics(camera)
    parts = [{"name": name, "body": name, "plate": False, "soft": False, "mesh": shape, "material": materials}
             for name, (shape, materials) in moved.items()]  # fmt: skip
    still = {}
    for name, (shape, material, T) in surfaces.items():
        solid = Part(shape.vertices, shape.faces, mesh.normals(shape), None)
        parts.append({"name": name, "body": name, "plate": True, "soft": False, "mesh": solid,
                      "material": plain(material) | {"base_color": material.base_color}})  # fmt: skip
        still[name] = T[None, :3, 3], geom.mat_to_quat(T[:3, :3])[None]
    more = {"focus_m": None, "aperture_m": 0.0, "bend": bend(camera), "shutter_share": 1.0 if exposure_s else None}
    return Scene(camera, optics | more, optics, parts, {}, lamps, still, np.zeros((1, 1, 3), np.float32), None, None)
