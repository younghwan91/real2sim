"""A computed crash as a film within minutes: the car in plain colours in a plain hall, seen by the camera of the film. Not a pixel of the film
is used, so it needs neither a plate nor the paint of the car.

    drawing = Plain(structure, course, impact, camera, dress="car", exposure_s=0.001, samples=16)
    picture = drawing.at(0.045)      # (H, W, 3) uint8, 0.045 s after the first touch

`car` is painted as the laboratory did it, the parts below in the colours that tell them apart in the film from the pit. In `strain` every sheet
has the colour of its plastic strain, and the outer panels are ghosts.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np

from ..contract import Camera, Course, Impact, Material, Obstacle, Structure, geom, mesh
from .layers import Moment, Scene, _optics, bend, plain, studio
from .parts import Part

CREASE = np.deg2rad(
    35
)  # an edge that is bent by more than this at the start is an edge, not a facet of something round
LOOKS = {
    "paint": Material([0.17, 0.002, 0.007], roughness=0.35, coat=1.0),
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
GREEN, BLUE, ORANGE = [0.008, 0.085, 0.050], [0.008, 0.028, 0.25], [0.42, 0.065, 0.012]
Where = Callable[[np.ndarray], np.ndarray]  # (M, 3) m, middles of faces in the car's own frame -> (M,) bool
# What the laboratory painted for its cameras in the pit: the makers' words for the parts, which of their faces, the colour. The last that fits
# counts. The long rails are ridges of the floor beside the tunnel
PIT: tuple[tuple[str, Where, list[float]], ...] = (
    (r"engine(cover|oilpan|transmission)", lambda at: at[:, 1] < 0.06, BLUE),
    (r"engine(cover|oilpan|transmission)", lambda at: at[:, 1] >= 0.06, ORANGE),
    (r"subf?rame(bottom|top)", lambda at: at[:, 2] < 9, [0.36, 0.20, 0.11]),
    (r"aarm.*|suspensionrear(axel|arm.).*|rearsuspensiondrum.*", lambda at: at[:, 2] < 9, [0.40, 0.25, 0.02]),
    (r"gastank", lambda at: at[:, 2] < 9, [0.45, 0.008, 0.015]),
    (r"floor(tunnel|support3l?)", lambda at: (abs(abs(at[:, 1]) - 0.205) < 0.045) & (at[:, 2] < 0.205), GREEN),
    (r"floor(left|right)support2", lambda at: at[:, 2] < 0.205, GREEN),
)
SCALE = (  # plastic strain and its colour, linear. One scale for all films, or nobody could compare them
    (0.00, [0.33, 0.35, 0.38]),
    (0.02, [0.33, 0.35, 0.38]),
    (0.05, [0.85, 0.62, 0.10]),
    (0.15, [0.80, 0.16, 0.02]),
    (0.35, [0.40, 0.004, 0.05]),
    (0.70, [0.07, 0.00, 0.09]),
)
GHOSTS = ("paint", "glass", "lamp", "plastic", "seat", "trim", "vinyl", "cloth", "bag", "belt")  # what hides the steel
GHOST = 0.08  # how much of a ghost is there in the end
FADE = (-0.018, -0.007)  # s after the first touch, in which the ghosts fade: about half a second when 0.13 s last 6 s
FLOOR, WALL = Material([0.30, 0.31, 0.30], roughness=0.25), Material([0.62, 0.62, 0.60], roughness=0.7)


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
        self.course, self.dress, self.exposure_s, self.samples = course, dress, exposure_s, samples
        self.faces, part, self.shell = _faces(structure)
        self.materials, index = _painted(structure, self.faces, part, dress == "strain")
        car = Part(course.nodes(0.0), self.faces, None, None, index=index, crease=CREASE)
        below = camera.T()[2, 3] < 0  # through a floor of glass
        lamps = [x | {"picture": str(studio().store("board", x.pop("board"))), "seen": True} if "board" in x else x
                 for x in _lamps(impact, below)]  # fmt: skip
        self.scene = _scene(camera, {"car": (car, self.materials)}, _hall(impact.obstacle, below), lamps, exposure_s)

    def at(self, t: float) -> np.ndarray:
        room, scene = studio(), self.scene
        scene.parts[0]["material"] = self._faded(t)
        room.load(scene)
        room.shine(scene.lamps, 1.0)
        whole = (0, 0, *scene.camera.size)
        drawn = room.draw(
            ["whole"], whole, self.samples, 0, Moment(scene.still, moves={"car": self._moved(t)}), quick=True
        )
        light = np.maximum(drawn["whole/Combined"][..., :3], 0)
        return np.round(255 * np.clip(geom.linear_to_srgb(light), 0, 1)).astype(np.uint8)

    def _faded(self, t: float) -> list[dict[str, Any]]:
        """The car's materials at this time: what hides the steel disappears step by step, when it is the steel that one wants to see."""
        if self.dress != "strain":
            return self.materials
        share = np.clip((t - FADE[0]) / (FADE[1] - FADE[0]), 0, 1)
        cover = float(1 + (GHOST - 1) * share)
        ghosts = {list(LOOKS).index(look) for look in GHOSTS}
        return [m | {"cover": cover} if number in ghosts else m for number, m in enumerate(self.materials)]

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


def _painted(
    structure: Structure, faces: np.ndarray, part: np.ndarray, by_strain: bool
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """The materials: those of `LOOKS` in their order, then the colours of the pit, or the scale of the strain. And for every face, given the
    `part` (M,) that it belongs to, the number of its material."""
    materials = [plain(m) | {"base_color": m.base_color} for m in LOOKS.values()]
    index = np.array([list(LOOKS).index(its.look) for its in structure.parts])[part]
    dull = LOOKS["bare"]
    if by_strain:
        steel = np.isin(index, [list(LOOKS).index(look) for look in ("bare", "engine")])
        index[steel] = len(materials)
        return [*materials, plain(dull) | {"roughness": 0.6, "scale": SCALE}], index
    middle, names = structure.nodes[faces].mean(1), [its.name.lower() for its in structure.parts]
    for pattern, where, color in PIT:
        its = np.array([bool(re.fullmatch(pattern, name)) for name in names])[part]
        index[its & where(middle)] = len(materials)
        materials.append(plain(dull) | {"base_color": color})
    return materials, index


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


def _lamps(impact: Impact, below: bool) -> list[dict[str, Any]]:
    """Two banks of small lamps, left and right above the way of the car, and two soft ones in the pit."""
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
