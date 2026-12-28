"""What modules hand to each other.

Every artifact is a directory: `<type>.json` holds the metadata and scalars, `arrays.npz` the numeric
arrays, and files (meshes, images, videos) sit next to them with relative paths. A module gets such
directories, reads them with `Type.load(dir)`, and writes its own with `value.save(dir)`.

`check()` lists what is wrong with a value. `save` refuses an invalid value and `load` checks again,
so a broken artifact stops at the module that made it. The JSON file is written last: a directory
without it is not an artifact.

Object ids are lower-case words joined by single underscores and name the same thing in every artifact of a
run. Units, frames and the camera model are in `geom.py`. All pixel quantities (masks, K, plate, renders) are
on the clip's working grid `Clip.size`. The time of a frame is the middle of its exposure.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args, get_origin, get_type_hints
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from . import geom, media, mesh

SPEC = "r2s/1"
_ID = r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*"  # no double underscore: it separates the two ids of a pair
OBJECT_ID = re.compile(_ID)
Role = Literal["dynamic", "driver", "static", "background", "drawn"]


class ArtifactError(ValueError):
    """An artifact breaks the contract."""


# --- storage ---------------------------------------------------------------------------------------


def _array(**kw: Any) -> Any:
    """One ndarray, stored in arrays.npz under the field name."""
    return field(metadata={"store": "array"}, **kw)


def _motion(**kw: Any) -> Any:
    """One ndarray of whole numbers whose rows follow each other in time. It is stored under `<field>.steps` as the second differences of
    its rows, which take less than half the space, in the arithmetic of its own type, so that every number comes back."""
    return field(metadata={"store": "array", "motion": True}, **kw)


def _arrays(**kw: Any) -> Any:
    """{object id: ndarray}, stored as `<field>/<id>`."""
    return field(metadata={"store": "arrays"}, default_factory=dict, **kw)


def _file(**kw: Any) -> Any:
    """Path of a file or directory, copied into the artifact on save."""
    return field(metadata={"store": "file"}, **kw)


def _later(**kw: Any) -> Any:
    """A field that the first artifacts did not have. While it holds its default it is left out of the file, so that what
    does not need it stays as it was, byte for byte, and code from before the field still reads it."""
    return field(metadata={"later": True} | kw.pop("metadata", {}), **kw)


def _unused(f: dataclasses.Field, value: Any) -> bool:
    default = f.default_factory() if f.default is dataclasses.MISSING and "later" in f.metadata else f.default
    return "later" in f.metadata and value == default


def _differences(rows: np.ndarray) -> np.ndarray:
    return np.diff(rows, axis=0, prepend=np.zeros_like(rows[:1]))


def _sums(rows: np.ndarray) -> np.ndarray:
    return np.cumsum(rows, axis=0, dtype=rows.dtype)


def _plain(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        said = ((f, getattr(value, f.name)) for f in dataclasses.fields(value))
        return {f.name: _plain(v) for f, v in said if not _unused(f, v)}
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


@dataclass
class Artifact:
    TYPE: ClassVar[str] = ""

    def check(self) -> list[str]:
        return []

    def problems(self) -> list[str]:
        return _choices(self) or self.check()

    def save(self, directory: str | Path) -> Path:
        problems = self.problems()
        if problems:
            raise ArtifactError(f"{self.TYPE}: " + "; ".join(problems))
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        header = directory / f"{self.TYPE}.json"
        header.unlink(missing_ok=True)
        meta: dict[str, Any] = {"type": self.TYPE, "spec": SPEC}
        arrays: dict[str, np.ndarray] = {}
        for f in dataclasses.fields(self):
            value = getattr(self, f.name)
            store = f.metadata.get("store")
            if _unused(f, value):
                continue
            if store == "array":
                if value is not None and "motion" in f.metadata:
                    arrays[f"{f.name}.steps"] = _differences(_differences(np.asarray(value)))
                elif value is not None:
                    arrays[f.name] = np.asarray(value)
            elif store == "arrays":
                arrays.update({f"{f.name}/{key}": np.asarray(v) for key, v in value.items()})
            elif store == "file":
                meta[f.name] = None if value is None else _copy_in(Path(value), directory)
            else:
                meta[f.name] = _plain(value)
                try:
                    json.dumps(meta[f.name], allow_nan=False)
                except ValueError as error:
                    raise ArtifactError(f"{self.TYPE}: {f.name} holds an infinite or undefined number") from error
        if arrays:
            np.savez_compressed(directory / "arrays.npz", allow_pickle=False, **arrays)
        else:
            (directory / "arrays.npz").unlink(missing_ok=True)
        meta["arrays"] = sorted(arrays)
        header.write_text(json.dumps(meta, indent=1, allow_nan=False) + "\n")
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> Any:
        directory = Path(directory)
        meta = json.loads((directory / f"{cls.TYPE}.json").read_text())
        if meta.pop("spec") != SPEC or meta.pop("type") != cls.TYPE:
            raise ArtifactError(f"{directory}: not a {cls.TYPE} of spec {SPEC}")
        packed: dict[str, np.ndarray] = {}
        names = meta.pop("arrays")
        if names:
            with np.load(directory / "arrays.npz", allow_pickle=False) as z:
                packed = {k: z[k] for k in z.files}
        if sorted(packed) != names:
            raise ArtifactError(f"{directory}: arrays.npz does not belong to this {cls.TYPE}.json")
        unknown = set(meta) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ArtifactError(f"{directory}: unknown fields {sorted(unknown)}")
        kwargs: dict[str, Any] = {}
        for f in dataclasses.fields(cls):
            store = f.metadata.get("store")
            if store == "array":
                steps = packed.pop(f"{f.name}.steps", None)
                kwargs[f.name] = packed.get(f.name) if steps is None else _sums(_sums(steps))
            elif store == "arrays":
                prefix = f"{f.name}/"
                kwargs[f.name] = {k[len(prefix) :]: v for k, v in packed.items() if k.startswith(prefix)}
            elif store == "file":
                kwargs[f.name] = None if meta.get(f.name) is None else directory / meta[f.name]
            elif f.name in meta:
                value = cls._restore(f.name, meta[f.name])
                kwargs[f.name] = tuple(value) if str(f.type).startswith("tuple") else value
        value = cls(**kwargs)
        problems = value.problems()
        if problems:
            raise ArtifactError(f"{directory}: " + "; ".join(problems))
        return value

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        """Turn plain JSON back into the field's type. Overridden where a field holds dataclasses."""
        return value


def _choices(value: Any, where: str = "") -> list[str]:
    """Fields typed `Literal[...]` that hold something else, in `value` and the dataclasses inside it."""
    p: list[str] = []
    for name, hint in get_type_hints(type(value)).items():
        if get_origin(hint) is ClassVar:
            continue
        item = getattr(value, name)
        if get_origin(hint) is Literal and item not in get_args(hint):
            p.append(f"{where}{name} is {item!r}, expected one of {get_args(hint)}")
        inner = item.values() if isinstance(item, dict) else item if isinstance(item, list) else [item]
        for i, part in enumerate(inner):
            if dataclasses.is_dataclass(part):
                p += _choices(part, f"{where}{name}[{getattr(part, 'id', i)}].")
    return p


def _copy_in(source: Path, directory: Path) -> str:
    """Copy next to the target first and swap, so that nothing of an earlier save stays behind."""
    target = directory / source.name
    if source.resolve() != target.resolve():
        part = directory / f".{source.name}.part"
        if source.is_dir():
            shutil.copytree(source, part)
            if target.exists():
                shutil.rmtree(target)
        else:
            shutil.copy2(source, part)
        for path in [part, *part.rglob("*")]:  # a copy of a finished, read-only artifact must stay editable
            path.chmod(path.stat().st_mode | 0o200)
        os.replace(part, target)
    return target.name


def _shape(problems: list[str], name: str, value: np.ndarray | None, *want: int | None) -> bool:
    if value is None or np.ndim(value) != len(want) or any(w not in (None, s) for s, w in zip(np.shape(value), want)):
        problems.append(f"{name} has shape {np.shape(value)}, expected {want}")
        return False
    return True


def _finite(problems: list[str], name: str, value: np.ndarray | None, *want: int | None) -> bool:
    if not _shape(problems, name, value, *want):
        return False
    if not np.isfinite(value).all():
        problems.append(f"{name} is not finite")
        return False
    return True


def _unit(problems: list[str], name: str, quat: np.ndarray) -> None:
    if len(quat) and np.abs(np.linalg.norm(quat, axis=-1) - 1).max() > 1e-3:
        problems.append(f"{name} is not a unit quaternion")


def _increasing(problems: list[str], name: str, t: np.ndarray | None, least: int = 2) -> bool:
    if not _finite(problems, name, t, None):
        return False
    if len(t) < least or np.any(np.diff(t) <= 0):
        problems.append(f"{name} must increase and have at least {least} entries")
        return False
    return True


def _ids(problems: list[str], ids: Any) -> None:
    ids = list(ids)
    problems += [f"bad object id {i!r}" for i in ids if not OBJECT_ID.fullmatch(i)]
    problems += [f"object id {i} appears twice" for i in sorted(set(ids)) if ids.count(i) > 1]


def _frame_numbers(problems: list[str], frames: np.ndarray | None) -> bool:
    if not _shape(problems, "frames", frames, None):
        return False
    if frames.dtype.kind not in "iu" or np.any(np.diff(frames.astype(np.int64)) <= 0) or np.any(frames < 0):
        problems.append("frames must be increasing clip frame numbers")
        return False
    return True


def _exists(problems: list[str], name: str, path: Path | None) -> bool:
    if path is None or not Path(path).exists():
        problems.append(f"{name} is missing ({path})")
        return False
    return True


# --- S0 --------------------------------------------------------------------------------------------


@dataclass
class Clip(Artifact):
    """A video segment and its clock. The original file is kept; `read` decodes it on the working grid."""

    TYPE: ClassVar[str] = "clip"
    video: Path = _file()
    size: tuple[int, int] = (1280, 720)  # working (width, height)
    t: np.ndarray = _array(default=None)  # (F,) s, t[0] == 0, middle of the exposure of each frame of the segment
    first_frame: int = 0  # index in the file of frame 0 of the segment
    view: str = "main"
    static_camera: bool | None = None  # None: nobody checked
    exposure_s: float | None = None  # shutter time, when the file or the owner says it
    readout_s: float | None = None  # rolling shutter, first to last row, see `geom.row_time`; None: unknown
    holdout: bool = False  # kept back for scoring; see the hold-out rule in docs/contract.md
    source: dict = field(default_factory=dict)  # url, licence, sha256

    def __len__(self) -> int:
        return len(self.t)

    @property
    def fps(self) -> float:
        return float((len(self.t) - 1) / (self.t[-1] - self.t[0]))

    def read(self, start: int = 0, stop: int | None = None, step: int = 1, size=None) -> np.ndarray:
        """(N, H, W, 3) uint8 RGB, display-referred, read-only. start, stop and step slice the segment."""
        picks = range(len(self))[start:stop:step]
        first, end = (self.first_frame + i for i in (picks.start, picks.stop))
        frames = media.read_video(self.video, tuple(size or self.size), first, end, step)
        if len(frames) != len(picks):
            raise ArtifactError(f"{self.video} ends before the segment does")
        return frames

    def check(self) -> list[str]:
        p: list[str] = []
        _exists(p, "video", self.video)
        if _increasing(p, "t", self.t) and self.t[0] != 0:
            p.append("t must start at 0")
        if any(s % 2 for s in self.size):
            p.append(f"size {self.size} must be even")
        return p


# --- S1 --------------------------------------------------------------------------------------------


@dataclass
class Camera(Artifact):
    """One calibrated camera. World = z-up frame whose z = 0 plane is the main support surface."""

    TYPE: ClassVar[str] = "camera"
    size: tuple[int, int] = (1280, 720)
    K: np.ndarray = _array(default=None)  # (3, 3) px
    T_world_cam: np.ndarray = _array(default=None)  # (4, 4) static, or (F, 4, 4)
    t: np.ndarray = _array(default=None)  # (F,) s, `Clip.t`: when each picture is taken (middle of the exposure)
    dist: np.ndarray = _array(default_factory=lambda: np.zeros(5))  # k1 k2 p1 p2 k3 (OpenCV)
    metric: bool = False  # True: world lengths are metres; False: known up to one factor
    scale_sigma: float = 1.0  # relative 1-sigma of that factor, shared by camera, assets and poses, see `rescale`
    scale_anchor: str = "none"  # none | gravity | robot | known_size | marker | model
    residual_px: float | None = None  # RMS reprojection error the module measured; None: only a first guess
    # NPZ file with the shape of what one still picture shows: `xyz` (h, w, 3) m in the camera's axes (x right, y down, z
    # forward) on a raster over the whole picture, `confidence` (h, w) 0..1
    points: Path | None = _later(default=None, metadata={"store": "file"})

    def T(self, frame: int = 0) -> np.ndarray:
        return self.T_world_cam if self.T_world_cam.ndim == 2 else self.T_world_cam[frame]

    def project(self, points_world: np.ndarray, frame: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return geom.project(points_world, self.K, self.T(frame), self.dist)

    def check(self) -> list[str]:
        p: list[str] = []
        if _finite(p, "K", self.K, 3, 3) and not (self.K[0, 0] > 0 and self.K[1, 1] > 0):
            p.append("K needs positive focal lengths")
        _finite(p, "dist", self.dist, 5)
        _increasing(p, "t", self.t)
        T = np.asarray(self.T_world_cam)
        if _finite(p, "T_world_cam", T, *((4, 4) if T.ndim == 2 else (len(np.atleast_1d(self.t)), 4, 4))):
            R = T[..., :3, :3]
            rigid = np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-5) and np.all(np.linalg.det(R) > 0)
            if not rigid or not np.allclose(T[..., 3, :], [0, 0, 0, 1]):
                p.append("T_world_cam is not a rigid transform")
        if self.residual_px is not None and not (np.isfinite(self.residual_px) and self.residual_px >= 0):
            p.append(f"residual_px is {self.residual_px}; a guess has None")
        if self.metric != (self.scale_anchor != "none"):
            p.append("a camera is metric exactly when it names its scale anchor")
        if self.points is not None:
            _exists(p, "points", self.points)
        return p


# --- S2 --------------------------------------------------------------------------------------------


@dataclass
class ObjectInfo:
    id: str
    label: str  # what it is, in words
    role: Role  # dynamic: physics moves it; driver: something outside the scene moves it; static: it is touched and
    # never moves; background: never touched; drawn: never simulated, it is drawn along the rope of the same id
    role_source: Literal["owner", "motion", "default"] = (
        "default"  # who says so: the recipe, the measured motion, nobody
    )
    evidence: str = ""  # one line, e.g. "turns before anything touches it, its rate does not change at contacts"


@dataclass
class Masks(Artifact):
    """Which pixels show which object. `frames` lists the clip frames that were segmented."""

    TYPE: ClassVar[str] = "masks"
    objects: list[ObjectInfo] = field(default_factory=list)
    size: tuple[int, int] = (1280, 720)
    frames: np.ndarray = _array(default=None)  # (M,) int
    bits: dict[str, np.ndarray] = _arrays()  # id -> np.packbits(mask, axis=-1), see `pack`

    @staticmethod
    def pack(mask: np.ndarray) -> np.ndarray:
        return np.packbits(np.asarray(mask, dtype=bool), axis=-1)

    def mask(self, object_id: str) -> np.ndarray:
        """(M, H, W) bool, visible pixels only."""
        return np.unpackbits(self.bits[object_id], axis=-1, count=self.size[0]).astype(bool)

    def ids(self, *roles: Role) -> list[str]:
        return [o.id for o in self.objects if not roles or o.role in roles]

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        return [ObjectInfo(**o) for o in value] if name == "objects" else value

    def check(self) -> list[str]:
        p: list[str] = []
        _ids(p, [o.id for o in self.objects])
        p += [f"bits/{i} belongs to no object" for i in set(self.bits) - set(self.ids())]
        if _frame_numbers(p, self.frames):
            for i in self.ids():
                if i not in self.bits:
                    p.append(f"{i} has no masks")
                else:
                    _shape(p, f"bits/{i}", self.bits[i], len(self.frames), self.size[1], (self.size[0] + 7) // 8)
        return p


# --- S3 --------------------------------------------------------------------------------------------


@dataclass
class Shape:
    """Collision shape in the asset frame.

    size: box = full edge lengths (x, y, z); sphere = (radius,); cylinder and capsule = (radius, length along z,
    without the caps); convex = () with `mesh` naming an OBJ file in `meshes/`. `rounding` is the radius of a
    box's rounded edges (0 = sharp).
    """

    kind: Literal["box", "sphere", "cylinder", "capsule", "convex"]
    size: list[float] = field(default_factory=list)
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    mesh: str | None = None
    rounding: float = 0.0

    def check(self) -> list[str]:
        numbers = {"box": 3, "sphere": 1, "cylinder": 2, "capsule": 2, "convex": 0}.get(self.kind)
        if numbers is None or len(self.size) != numbers or not all(s > 0 for s in self.size):
            return [f"{self.kind} with size {self.size}"]
        if (self.kind == "convex") != (self.mesh is not None):
            return ["`mesh` belongs to a convex shape and only to that"]
        return []


@dataclass
class Soft:
    """What a thing that bends is made of. Its shape is a table of nodes and a table of cells between them, kept under the
    thing's id in `Assets` and in `Scene`: a cell of a solid has four nodes, of a sheet three, of a strand two."""

    kind: Literal["solid", "sheet", "strand"]
    thickness: float = 0.0  # m, of a sheet; of a strand its diameter; of a solid its cover, 0: it has none
    material: str = ""  # things of one material share `/materials/<material>:...`; empty = the thing's own id
    patches: dict[str, list[int]] = field(default_factory=dict)  # named sets of nodes, e.g. where a rope holds it
    # The cover of a solid is `tied` to the nodes of its surface, or `loose`: a cloth of its own that only touches the filling
    cover: Literal["tied", "loose"] = _later(default="tied")
    # share by which the seam of a loose cover is sewn shorter than the edges of its two panels, see `mesh.seam`
    gathered: float = _later(default=0.0)

    def volumes(self, nodes: np.ndarray, cells: np.ndarray) -> np.ndarray:
        """(..., C) m^3 of every cell. At t0, times the density, this is its mass: a pillow weighs the same whatever its
        stiffness is."""
        across = {"solid": 1.0, "sheet": self.thickness, "strand": np.pi / 4 * self.thickness**2}
        return mesh.sizes(nodes, cells) * across[self.kind]

    def check(self, nodes: np.ndarray, cells: np.ndarray) -> list[str]:
        p: list[str] = []
        corners = {"solid": 4, "sheet": 3, "strand": 2}[self.kind]
        if not (_finite(p, "nodes", nodes, None, 3) and _shape(p, "cells", cells, None, corners)):
            return p
        if cells.dtype.kind not in "iu" or not np.array_equal(np.unique(cells), np.arange(len(nodes))):
            return ["cells must be numbers of nodes, and every node belongs to a cell"]
        size = mesh.sizes(nodes, cells)
        if turned := int((size <= 1e-6 * np.abs(size).mean()).sum()):
            p.append(f"{turned} of {len(cells)} cells are flat or turned inside out")
        if self.kind == "sheet":
            edges = np.concatenate([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]])
            if len(np.unique(edges, axis=0)) < len(edges):
                p.append("neighbouring triangles of a sheet must face the same way")
        if not (self.thickness > 0 if self.kind != "solid" else self.thickness >= 0):
            p.append(f"a {self.kind} with a thickness of {self.thickness} m")
        if self.material and not OBJECT_ID.fullmatch(self.material):
            p.append(f"bad material name {self.material!r}")
        if self.cover == "loose" and not (self.kind == "solid" and self.thickness > 0):
            p.append("only a solid has a loose cover, and it needs a thickness")
        if not 0 <= self.gathered < 0.5 or (self.gathered and self.cover != "loose"):
            p.append(f"gathered {self.gathered} is a share below 0.5 of the seam of a loose cover")
        for name, patch in self.patches.items():
            if not OBJECT_ID.fullmatch(name) or not patch or not set(patch) <= set(range(len(nodes))):
                p.append(f"patch {name!r} must be a name for some of the {len(nodes)} nodes")
        return p


@dataclass
class Asset:
    """One object's geometry. The asset frame's origin is the centre of mass at uniform density.

    A `background` object is only there to be reflected or to cast light and shadow: its mesh is in world
    coordinates, it has no pose, no collision shape and no place in `Scene` or `Rollout`.

    A `drawn` one is a strap or a cable: its mesh starts at the origin, where the rope of the same id holds its body, and
    goes up along +z to the rope's upper end; x and y are the world's while it hangs straight down, see `Rollout.at`.

    A soft one is `dynamic` and has no collision shape: its cells are what touches.
    """

    id: str
    role: Role
    collision: list[Shape]
    visual: str  # OBJ file name in `meshes/`: metres, asset frame, triangles, no axis swap, with UVs (one chart per
    # flat face, charts do not overlap); `usemtl <group>` where parts need different materials
    volume: float  # m^3, of the solid
    inertia: list[float]  # (3,) principal moments / mass, m^2, uniform density
    inertia_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    symmetry: Literal["none", "box", "axis_z", "sphere"] = "none"  # rotations that change neither shape nor look;
    # box: `geom.box_turns` of its edge lengths
    surface: str = ""  # objects with the same surface share contact values; empty = the object's own id
    texture: str | None = None  # PNG in `meshes/` on the OBJ's UVs, as photographed, light still in it
    method: str = ""
    soft: Soft | None = _later(default=None)  # None: a rigid thing


@dataclass
class Assets(Artifact):
    """The things of a scene, each in its own frame. For every soft one: its body as nodes and cells, in the shape in which
    it is seen before anything moves, already bent by its own weight, and how the drawn mesh hangs on it.

    What is seen, the drawn mesh and every followed place, hangs on the outermost body, see `outside`: the cloth of a loose
    cover, otherwise the nodes themselves."""

    TYPE: ClassVar[str] = "assets"
    items: list[Asset] = field(default_factory=list)
    meshes: Path | None = _file(default=None)  # directory named `meshes`
    metric: bool = False  # as `Camera.metric`
    size_sigma: float = 0.02  # relative 1-sigma of the sizes, without the camera's scale error
    nodes: dict[str, np.ndarray] = _arrays()  # (N, 3) m, asset frame
    cells: dict[str, np.ndarray] = _arrays()  # (C, 4 | 3 | 2) int, see `Soft`; `mesh.surface` gives the outer triangles
    # On which nodes of `outside` the vertex of the i-th `v` line of `visual` hangs, and their shares in it, see `mesh.hang`
    follow_nodes: dict[str, np.ndarray] = _arrays()  # (V, K) int
    follow_weights: dict[str, np.ndarray] = _arrays()  # (V, K) every row has the sum 1, single shares may be below 0
    # The cloth of every loose cover: two panels cut alike and sewn together along their edge. Without `cover_flat` its
    # unloaded shape is the one that is seen
    cover_nodes: dict[str, np.ndarray] = _arrays()  # (M, 3) m, asset frame, as it is seen at t0
    cover_faces: dict[str, np.ndarray] = _arrays()  # (G, 3) int, counter-clockwise seen from outside
    # (M, 2) m, where each node lies on its flat panel as it was cut. Both panels are laid out as seen from above, so a node
    # of the seam has one place, and the triangles of the lower panel are turned
    cover_flat: dict[str, np.ndarray] = _arrays()
    # corners (x, y) m of the table top, world, counter-clockwise seen from above; empty: it has no end
    support: list[list[float]] = _later(default_factory=list)

    def get(self, object_id: str) -> Asset:
        return {a.id: a for a in self.items}[object_id]

    def visual_path(self, object_id: str) -> Path:
        return Path(self.meshes) / self.get(object_id).visual

    def mesh_sha256(self, object_id: str) -> str:
        """Of its visual mesh, texture coordinates included."""
        return hashlib.sha256(self.visual_path(object_id).read_bytes()).hexdigest()

    def outside(self, object_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Nodes (N, 3) and cells of the body on which everything hangs that is seen of a soft thing: the cloth of its loose
        cover, or the thing itself. `Rollout.outside` has the same nodes later."""
        if object_id in self.cover_nodes:
            return self.cover_nodes[object_id], self.cover_faces[object_id]
        return self.nodes[object_id], self.cells[object_id]

    def drawn(self, object_id: str, nodes: np.ndarray) -> np.ndarray:
        """(..., V, 3) the vertices of a soft thing's visual mesh, in their order, when the nodes of `outside` are at `nodes`
        (..., N, 3)."""
        if np.shape(nodes)[-2] != (known := len(self.outside(object_id)[0])):
            raise ArtifactError(f"what is seen of {object_id} hangs on {known} nodes, not on {np.shape(nodes)[-2]}")
        return mesh.carry(nodes, self.follow_nodes[object_id], self.follow_weights[object_id])

    def tie(self, object_id: str, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Nodes of `outside` and shares, both (P, K), for places (P, 3) m, asset frame, on the drawn mesh of a soft thing: they
        go where it goes. For `Tracks`; a place beside the mesh gets the nearest one on it."""
        seen = mesh.read_obj(self.visual_path(object_id))
        corners, shares = mesh.lay(points, seen.vertices, seen.faces)
        which, weights = self.follow_nodes[object_id][corners], self.follow_weights[object_id][corners]
        return which.reshape(len(which), -1), (shares[..., None] * weights).reshape(len(which), -1)

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        if name != "items":
            return value
        made = [Asset(**{**a, "collision": [Shape(**s) for s in a["collision"]]}) for a in value]
        return [dataclasses.replace(a, soft=Soft(**a.soft)) if a.soft else a for a in made]

    def check(self) -> list[str]:
        p: list[str] = []
        _ids(p, [a.id for a in self.items])
        if self.items and not _exists(p, "meshes", self.meshes):
            return p
        for a in self.items:
            p += [f"{a.id}: {problem}" for s in a.collision for problem in s.check()]
            if a.id in ("support", "world") or not OBJECT_ID.fullmatch(a.surface or a.id):
                p.append(f"{a.id}: reserved id, or bad surface name {a.surface!r}")
            if a.role not in ("background", "drawn") and not a.collision and not a.soft:
                p.append(f"{a.id} has no collision shape")
            if a.soft and (a.role != "dynamic" or a.collision):
                p.append(f"{a.id}: a soft thing is dynamic, and its cells are its only shape")
            if a.role == "dynamic" and not a.soft and not (a.volume > 0 and len(a.inertia) == 3 and min(a.inertia) > 0):
                p.append(f"{a.id} needs a volume and an inertia")
            names = [a.visual] + [s.mesh for s in a.collision if s.kind == "convex"]
            names += [a.texture] if a.texture else []
            missing = [n for n in names if not n or not (Path(self.meshes) / n).exists()]
            p += [f"{a.id}: {n} is missing" for n in missing]
            if not missing and not _has_uv(Path(self.meshes) / a.visual):
                p.append(f"{a.id}: {a.visual} has no texture coordinates")
        soft = {a.id for a in self.items if a.soft}
        tables = ("nodes", "cells", "follow_nodes", "follow_weights")
        if odd := [name for name in tables if set(getattr(self, name)) != soft]:
            p.append(f"{', '.join(odd)} must cover exactly the soft things {sorted(soft)}")
        loose = {a.id for a in self.items if a.soft and a.soft.cover == "loose"}
        _cloths(
            p, loose, self.cover_nodes, self.cover_faces, self.cover_flat, {a.id: a.soft for a in self.items if a.soft}
        )
        if not p:
            p += [f"{a.id}: {problem}" for a in self.items if a.soft for problem in self._bends(a)]
        _outline(p, self.support)
        return p

    def _bends(self, a: Asset) -> list[str]:
        """What is wrong with a soft thing's body and with the drawn mesh on it."""
        nodes, cells, on, weights = (t[a.id] for t in (self.nodes, self.cells, self.follow_nodes, self.follow_weights))
        if p := a.soft.check(nodes, cells):
            return p
        volume, off = a.soft.volumes(nodes, cells).sum(), np.linalg.norm(mesh.middle(nodes, cells))
        if abs(a.volume / volume - 1) > 0.01:
            p.append(f"volume is {a.volume:.4g} m^3, that of the cells is {volume:.4g}")
        if off > 0.005:
            p.append(f"the centre of mass lies {off:.3f} m beside the origin of the asset frame")
        drawn = _vertices(Path(self.meshes) / a.visual)
        if not (_shape(p, "follow_nodes", on, len(drawn), None) and _finite(p, "follow_weights", weights, *on.shape)):
            return p
        carrier = self.outside(a.id)[0]
        if on.dtype.kind not in "iu" or not ((on >= 0) & (on < len(carrier))).all():
            p.append(f"follow_nodes must be numbers of the {len(carrier)} nodes of `outside`")
        elif np.abs(weights.sum(1) - 1).max() > 1e-4:
            p.append("every row of follow_weights must add up to 1")
        elif (beside := np.linalg.norm(self.drawn(a.id, carrier) - drawn, axis=1).max()) > 1e-3:
            p.append(f"the drawn mesh hangs up to {1e3 * beside:.1f} mm beside the vertices of {a.visual}")
        return p


def _has_uv(obj: Path) -> bool:
    with obj.open() as lines:
        return any(line.startswith("vt ") for line in lines)


def _vertices(obj: Path) -> np.ndarray:
    with obj.open() as lines:
        return np.array([line.split()[1:4] for line in lines if line.startswith("v ")], float).reshape(-1, 3)


def _cloths(
    problems: list[str],
    loose: set[str],
    nodes: dict[str, np.ndarray],
    faces: dict[str, np.ndarray],
    flat: dict[str, np.ndarray],
    soft: dict[str, Soft],
) -> None:
    """The cloth of loose covers, in `Assets` and in `Scene`."""
    if not set(flat) <= set(nodes) == set(faces) == loose:
        problems.append(f"nodes and faces of a cloth belong to every loose cover and to no other: {sorted(loose)}")
        return
    problems += [f"{i}: gathers need cover_flat" for i in sorted(loose - set(flat)) if soft[i].gathered]
    for i, x in nodes.items():
        f, p = faces[i], []
        if _finite(p, "cover_nodes", x, None, 3) and _shape(p, "cover_faces", f, None, 3):
            edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
            if f.dtype.kind not in "iu" or not np.array_equal(np.unique(f), np.arange(len(x))):
                p.append("cover_faces must be numbers of nodes, and every node belongs to a triangle")
            elif len(np.unique(edges, axis=0)) < len(edges) or np.linalg.det(x[f]).sum() <= 0:
                p.append("the triangles of the cloth must all look outwards")
            elif i in flat and _finite(p, "cover_flat", flat[i], len(x), 2):
                area = np.abs(mesh.turned(flat[i], f))
                if area.min() <= 1e-6 * area.mean():
                    p.append("cover_flat leaves triangles without an area")
                else:
                    try:
                        mesh.seam(f, flat[i])
                    except ValueError as error:
                        p.append(str(error))
        problems += [f"{i}: {problem}" for problem in p]


def _outline(problems: list[str], corners: list[list[float]]) -> None:
    """The table top: a convex shape, so that every engine can build it from planes or as one block."""
    x = np.asarray(corners, float)
    if len(x) and _finite(problems, "support", x, None, 2):
        ahead = np.roll(x, -1, 0) - x
        after = np.roll(ahead, -1, 0)
        if len(x) < 3 or (ahead[:, 0] * after[:, 1] - ahead[:, 1] * after[:, 0]).min() <= 0:
            problems.append("support needs at least three corners, counter-clockwise around a convex table top")


# --- S2, second half ------------------------------------------------------------------------------


POSE_STATES = ("tracked", "hidden", "out_of_frame", "lost")


@dataclass
class Poses(Artifact):
    """Measured 6-DoF motion of the objects in the real clip. Rows that were not measured are NaN.

    One camera knows a position far better across the ray than along it, and may know a tilt but not a spin. `info` says
    so: with r = (measured - x) as 3 metres and 3 radians (rotation vector) in world axes at the asset origin,
    r @ info @ r is the squared number of sigmas. Zero in a direction means "not observed".

    A soft thing has the place of its asset frame here as long as nothing has touched it, and NaN from then on: a video
    does not show poses of its nodes. How its surface moves is in `Tracks`.
    """

    TYPE: ClassVar[str] = "poses"
    frames: np.ndarray = _array(default=None)  # (F,) int, clip frames
    t: np.ndarray = _array(default=None)  # (F,) s, `Clip.t` of those frames
    pos: dict[str, np.ndarray] = _arrays()  # (F, 3) m, asset origin in world
    quat: dict[str, np.ndarray] = _arrays()  # (F, 4) wxyz, asset -> world
    info: dict[str, np.ndarray] = _arrays()  # (F, 6, 6) inverse covariance, 1/m^2, 1/(m rad), 1/rad^2
    state: dict[str, np.ndarray] = _arrays()  # (F,) int, index into POSE_STATES
    metric: bool = False  # as `Camera.metric`
    exposure_s: float | None = None  # shutter time that explains the smear, when the module estimated it
    readout_s: float | None = None  # rolling shutter that explains the bend, estimated with it

    def at(self, object_id: str, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pose at clip time t (clamped): a curve through the four nearest frames, because a falling thing turns by
        20 degrees from one frame to the next; a straight line where one of the outer two was not measured, NaN where one
        of the inner two was not."""
        times, pos, quat = self.t, self.pos[object_id], self.quat[object_id]
        straight = _between(times, pos, quat, t)
        if len(times) < 4:
            return straight
        t = np.clip(np.asarray(t, dtype=np.float64), times[0], times[-1])
        i = np.clip(np.searchsorted(times, t, side="right") - 1, 1, len(times) - 3)
        near = i[..., None] + np.arange(-1, 3)
        turn = geom.quat_to_rotvec(geom.quat_mul(quat[near], geom.quat_conj(quat[i])[..., None, :]))
        weight = _curve(times[near], t)[..., None]
        smooth = (weight * pos[near]).sum(-2), geom.quat_mul(geom.rotvec_to_quat((weight * turn).sum(-2)), quat[i])
        inside = (t >= times[i]) & (t <= times[i + 1]) & np.isfinite(smooth[0]).all(-1)
        return tuple(np.where(inside[..., None], a, b) for a, b in zip(smooth, straight))

    def sigma(self, object_id: str) -> np.ndarray:
        """(F, 6) marginal 1-sigma: metres along x, y, z and radians about x, y, z. Very large where not observed."""
        info = self.info[object_id]
        weak = np.diag([1e-6] * 3 + [1e-4] * 3)  # 1 km and 100 rad: keeps unobserved directions invertible
        return np.sqrt(np.diagonal(np.linalg.inv(info + weak), axis1=1, axis2=2))

    def check(self) -> list[str]:
        p: list[str] = []
        _ids(p, self.pos)
        if not (_frame_numbers(p, self.frames) and _increasing(p, "t", self.t) and len(self.t) == len(self.frames)):
            return p or ["t and frames differ in length"]
        n = len(self.t)
        for name, shape in (("pos", (3,)), ("quat", (4,)), ("info", (6, 6)), ("state", ())):
            table = getattr(self, name)
            if set(table) != set(self.pos):
                p.append(f"{name} covers {sorted(table)}, pos covers {sorted(self.pos)}")
            for key, value in table.items():
                _shape(p, f"{name}/{key}", value, n, *shape)
        if p:
            return p
        for i in self.pos:
            measured = np.isfinite(self.pos[i]).all(1)
            if np.any(measured != np.isfinite(self.quat[i]).all(1)):
                p.append(f"{i}: a row needs both position and orientation, or neither")
            else:
                _unit(p, f"quat/{i}", self.quat[i][measured])
            info = self.info[i]
            if not np.isfinite(info).all() or not np.allclose(info, np.swapaxes(info, 1, 2), rtol=1e-3):
                p.append(f"info/{i} must be finite and symmetric; zero means not observed")
            elif np.any(info[~measured]):
                p.append(f"info/{i} must be zero in rows that were not measured")
            if not np.isin(self.state[i], range(len(POSE_STATES))).all() or np.any(measured & (self.state[i] != 0)):
                p.append(f"state/{i}: measured rows are 0 (tracked), others 0..{len(POSE_STATES) - 1}")
        return p


def _between(times: np.ndarray, pos: np.ndarray, quat: np.ndarray, t: Any) -> tuple[np.ndarray, np.ndarray]:
    t = np.clip(np.asarray(t, dtype=np.float64), times[0], times[-1])
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    u = (t - times[i]) / (times[i + 1] - times[i])
    a, b = np.where(u < 1, i, i + 1), np.where(u > 0, i + 1, i)  # at the time of a frame its own row is enough
    return pos[a] + (pos[b] - pos[a]) * u[..., None], geom.slerp(quat[a], quat[b], u)


def _curve(times: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(..., 4) weights of four frames for a time between the middle two: a cubic with the slope of the parabola through
    three neighbours at each of them, exact for constant acceleration."""
    a, b, c, d = np.moveaxis(times, -1, 0)
    step, u = c - b, (t - b) / (c - b)
    zero = np.zeros_like(u)
    at_b = np.stack(
        [-(c - b) / ((b - a) * (c - a)), (c - 2 * b + a) / ((b - a) * (c - b)), (b - a) / ((c - a) * (c - b)), zero], -1
    )
    at_c = np.stack(
        [zero, -(d - c) / ((c - b) * (d - b)), (d - 2 * c + b) / ((c - b) * (d - c)), (c - b) / ((d - b) * (d - c))], -1
    )
    ends = np.stack([zero, 1 + u * u * (2 * u - 3), u * u * (3 - 2 * u), zero], -1)
    return ends + (step * u * (1 - u))[..., None] * ((1 - u)[..., None] * at_b - u[..., None] * at_c)


@dataclass
class Tracks(Artifact):
    """Where marked places on the surface of things are in every picture: measured data, never drawn and never simulated.

    Column n is one place on the thing `objects[object[n]]`, chosen in the row `start[n]` and followed from there to both
    ends of the clip. `sigma` is the error against the very place that was chosen, so it grows on the way; the errors of
    one column drift and are alike in neighbouring frames, so a column is one witness and not F of them. A place behind
    something else may have an estimate: `visible` is False there and `sigma` wide.

    `nodes` and `weights` tie a place to a soft thing, as the drawn mesh hangs on it: `Assets.tie` makes them, `ties` reads
    them, and both speak of the nodes of `Assets.outside`.
    """

    TYPE: ClassVar[str] = "tracks"
    size: tuple[int, int] = (1280, 720)  # `Clip.size`, the grid of `uv`
    objects: list[str] = field(default_factory=list)  # ids
    frames: np.ndarray = _array(default=None)  # (F,) int, clip frames
    t: np.ndarray = _array(default=None)  # (F,) s, `Clip.t` of those frames
    uv: np.ndarray = _array(default=None)  # (F, N, 2) px, NaN where unknown
    visible: np.ndarray = _array(default=None)  # (F, N) bool, seen in this picture and measured there
    sigma: np.ndarray = _array(default=None)  # (F, N) px, 1-sigma of x and of y alike, NaN where unknown
    object: np.ndarray = _array(default=None)  # (N,) int, index into `objects`
    start: np.ndarray = _array(default=None)  # (N,) int, the row in which the place was chosen
    moves: np.ndarray = _array(default=None)  # (N,) bool, it moved in the world while the clip ran
    nodes: np.ndarray | None = _array(
        default=None
    )  # (N, K) int, nodes of the thing's body, see `mesh.hang`; a row of -1:
    # this place is not tied to anything
    weights: np.ndarray | None = _array(default=None)  # (N, K) their shares in it, sum 1, single ones may be below 0
    # object id -> `mesh.digest` of the cells of `Assets.outside`
    bound_to: dict[str, str] = field(default_factory=dict)
    terms: str = _later(default="")  # under which the results of whoever followed them may be used; "" unknown

    def ties(self, object_id: str, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(columns, nodes, weights) of the places tied to this body, for `mesh.carry`. Refuses any other body: there the
        numbers of its nodes mean something else."""
        if self.bound_to.get(object_id) != mesh.digest(cells):
            raise ArtifactError(f"the tracks on {object_id} are tied to another mesh; tie them again")
        columns = np.flatnonzero((self.object == self.objects.index(object_id)) & (self.nodes[:, 0] >= 0))
        return columns, self.nodes[columns], self.weights[columns]

    def check(self) -> list[str]:
        p: list[str] = []
        _ids(p, self.objects)
        if not (
            _frame_numbers(p, self.frames) and _increasing(p, "t", self.t) and _shape(p, "object", self.object, None)
        ):
            return p
        rows, n = len(self.frames), len(self.object)
        for name, *want in (
            ("t", rows), ("uv", rows, n, 2), ("visible", rows, n), ("sigma", rows, n), ("start", n), ("moves", n)
        ):  # fmt: skip
            _shape(p, name, getattr(self, name), *want)
        if p:
            return p
        if self.visible.dtype != bool or self.moves.dtype != bool:
            p.append("visible and moves must be bool")
        for name, end in (("object", len(self.objects)), ("start", rows)):
            index = getattr(self, name)
            if index.dtype.kind not in "iu" or np.any((index < 0) | (index >= end)):
                p.append(f"{name} must be numbers from 0 to {end - 1}")
        if p:
            return p
        known = np.isfinite(self.uv).all(-1)
        if np.any(known != np.isfinite(self.uv).any(-1)) or np.any(known != np.isfinite(self.sigma)):
            p.append("uv and sigma must be known at the same places, or NaN together")
        elif np.any(self.sigma[known] <= 0):
            p.append("sigma must be positive")
        elif not (known & self.visible)[self.start, np.arange(n)].all():
            p.append("a point must be known and visible in its row `start`")
        if np.any(self.visible & ~known):
            p.append("a visible point needs a place")
        elif np.any(((self.uv < 0) | (self.uv > self.size)) & self.visible[..., None]):
            p.append("a visible point lies outside the picture")
        return p + self._untied()

    def _untied(self) -> list[str]:
        """What is wrong with the ties."""
        p: list[str] = []
        if (self.nodes is None) != (self.weights is None):
            return ["nodes and weights belong together"]
        if self.nodes is None:
            return ["bound_to names a body, but nothing is tied"] if self.bound_to else []
        rows = len(self.object)
        if _shape(p, "nodes", self.nodes, rows, None) and _shape(p, "weights", self.weights, *self.nodes.shape):
            tied = (self.nodes >= 0).all(1)
            if self.nodes.dtype.kind not in "iu" or np.any(self.nodes[~tied] != -1):
                p.append("nodes must be numbers of nodes, or -1 in a whole row")
            elif not np.allclose(self.weights[tied].sum(1), 1, atol=1e-4):
                p.append("the weights of a tied place must add up to 1")
            loose = {self.objects[k] for k in np.unique(self.object[tied])} - set(self.bound_to)
            p += [f"bound_to must name the body of {i}" for i in sorted(loose)]
        return p + [f"bound_to[{k!r}] is no sha256" for k, v in self.bound_to.items() if not SHA256.fullmatch(v)]


@dataclass
class Pull(Artifact):
    """What one rope carries, read off the film: a band that is let go gets wider, so its width is a scale. All of it in shares
    of the body's weight, because no picture shows a mass.

    A reading comes from its own `frames` and from the `free` ones before the first contact, and from no others: whoever may
    not look beyond a frame leaves out the readings that end later. `stretch` and `length` come from the `free` frames alone,
    so a scene may start from them.

    `sigma` belongs to each reading alone. Two errors are the same in all of them: one factor on every 1 - share, and one
    number added to every share. `whole_sigma` has all three.
    """

    TYPE: ClassVar[str] = "pull"
    rope: str = ""  # its id, as in `Scene.ropes`
    body: str = ""  # what it holds
    free: tuple[int, int] = (0, 0)  # first and last clip frame in which nothing else holds the body
    stretch: tuple[float, float] = (1.0, 0.0)  # its length then over its length without a load, and the 1-sigma
    length: tuple[float, float] = (0.0, 0.0)  # m, from the body to the hand then, and the 1-sigma
    frames: np.ndarray = _array(default=None)  # (R, 2) int, first and last clip frame of each reading
    share: np.ndarray = _array(default=None)  # (R,) pull of the rope over the body's weight
    lift: np.ndarray = _array(default=None)  # (R,) upward acceleration of the body over g
    sigma: np.ndarray = _array(default=None)  # (R,) 1-sigma of `share`, independent from reading to reading
    factor: float = 0.0  # 1-sigma of the logarithm of the common factor
    shift: float = 0.0  # 1-sigma of the common shift
    lag: float = 0.0  # share: the most by which the rope pulls less than it seems, as rubber does while it gets shorter

    @property
    def rest(self) -> np.ndarray:
        """(R,) what else holds the body, over its weight."""
        return 1 + self.lift - self.share

    @property
    def whole_sigma(self) -> np.ndarray:
        """(R,) 1-sigma of `share` with all that the readings have in common."""
        return np.sqrt(self.sigma**2 + self.shift**2 + (self.factor * (1 - self.share)) ** 2)

    def check(self) -> list[str]:
        p: list[str] = []
        _ids(p, [self.rope, self.body])
        if not 0 <= self.free[0] <= self.free[1]:
            p.append(f"free must be a first and a last frame, not {self.free}")
        if not (self.stretch[0] > 1 and self.length[0] > 0):
            p.append(
                f"no band under a load is {self.length[0]} m long and {self.stretch[0]} times its length without one"
            )
        if min(self.stretch[1], self.length[1], self.factor, self.shift, self.lag) < 0:
            p.append("no sigma and no lag is below 0")
        if not _shape(p, "frames", self.frames, None, 2):
            return p
        first, last = self.frames.T
        if self.frames.dtype.kind not in "iu" or not len(self.frames):
            p.append("frames must be the clip frame numbers of at least one reading")
        elif np.any(first > last) or np.any(first <= np.r_[self.free[1], last[:-1]]):
            p.append("the readings must come one after the other, after the free frames")
        for name in ("share", "lift", "sigma"):
            _finite(p, name, getattr(self, name), len(self.frames))
        if not p and self.sigma.min() <= 0:
            p.append("sigma must be positive")
        return p


def rescale(
    camera: Camera, assets: Assets, poses: Poses, factor: float, sigma: float, anchor: str, meshes: Path
) -> tuple[Camera, Assets, Poses]:
    """The same scene with every length multiplied by `factor`. Camera, assets and poses share one frame, so they
    change together; `meshes` is the directory (named `meshes`) for the scaled OBJ files, and the point map of the camera
    goes beside it."""
    replace = dataclasses.replace
    T = np.array(camera.T_world_cam, dtype=np.float64)
    T[..., :3, 3] *= factor
    meshes.mkdir(parents=True, exist_ok=True)
    for source in sorted(Path(assets.meshes).iterdir()) if assets.meshes else []:
        if source.suffix.lower() == ".obj":
            lines = (_scaled_vertex(line, factor) for line in source.read_text().splitlines())
            (meshes / source.name).write_text("\n".join(lines) + "\n")
        else:
            shutil.copy2(source, meshes / source.name)
    items = [
        replace(
            a,
            collision=[
                replace(
                    s, size=[x * factor for x in s.size], pos=[x * factor for x in s.pos], rounding=s.rounding * factor
                )
                for s in a.collision
            ],
            volume=a.volume * factor**3,
            inertia=[x * factor**2 for x in a.inertia],
            soft=a.soft and replace(a.soft, thickness=a.soft.thickness * factor),
        )
        for a in assets.items
    ]
    points = camera.points and meshes.with_name("points.npz")
    if points:
        with np.load(camera.points) as seen:
            np.savez_compressed(points, **{**seen, "xyz": seen["xyz"] * np.float32(factor)})
    unit = np.diag([1 / factor] * 3 + [1.0] * 3)
    return (
        replace(camera, T_world_cam=T, metric=anchor != "none", scale_sigma=sigma, scale_anchor=anchor, points=points),
        replace(
            assets,
            items=items,
            meshes=meshes,
            metric=anchor != "none",
            nodes={i: x * factor for i, x in assets.nodes.items()},
            cover_nodes={i: x * factor for i, x in assets.cover_nodes.items()},
            cover_flat={i: x * factor for i, x in assets.cover_flat.items()},
            support=[[x * factor for x in corner] for corner in assets.support],
        ),
        replace(
            poses,
            metric=anchor != "none",
            pos={i: p * factor for i, p in poses.pos.items()},
            info={i: unit @ m @ unit for i, m in poses.info.items()},
        ),
    )


def _scaled_vertex(line: str, factor: float) -> str:
    if not line.startswith("v "):
        return line
    x, y, z, *rest = line.split()[1:]  # colours may follow the three coordinates
    return " ".join(["v", *(f"{float(c) * factor:.9g}" for c in (x, y, z)), *rest])


# --- S4 --------------------------------------------------------------------------------------------


@dataclass
class Robot(Artifact):
    """A known robot placed in the world, with the motion and the commands its log or the video gives."""

    TYPE: ClassVar[str] = "robot"
    model: Path = _file(default=None)  # directory named `model` with robot.xml (MJCF) and its meshes
    T_world_base: np.ndarray = _array(default=None)  # (4, 4)
    joints: list[str] = field(default_factory=list)  # MJCF joint names, column order of q and command
    t: np.ndarray = _array(default=None)  # (N,) s, clip time, offset already applied
    q: np.ndarray = _array(default=None)  # (N, J) rad or m
    command: np.ndarray | None = _array(default=None)  # (N, J) what the controller was told; None: not logged
    t_offset_s: float = 0.0  # clip time minus log time
    t_offset_sigma_s: float = 0.0
    q_source: Literal["log", "video"] = "log"
    residual_px: float | None = None  # outline error of the robot drawn over the clip

    def check(self) -> list[str]:
        p: list[str] = []
        if _exists(p, "model", self.model):
            _exists(p, "model/robot.xml", Path(self.model) / "robot.xml")
        _finite(p, "T_world_base", self.T_world_base, 4, 4)
        if _increasing(p, "t", self.t):
            _finite(p, "q", self.q, len(self.t), len(self.joints))
            if self.command is not None:
                _finite(p, "command", self.command, len(self.t), len(self.joints))
        return p


# --- S6, S7 ----------------------------------------------------------------------------------------

Provenance = Literal["measured", "identified", "estimated", "default", "truth"]


@dataclass
class Quantity:
    """One physical number with its uncertainty and where it came from.

    measured: read off the video or a log; identified: fitted by replay and confirmed on held-out data;
    estimated: a model's or table's guess; default: nobody looked; truth: synthetic data.
    """

    value: float
    unit: str
    sigma: float  # 1-sigma; for `log=True` the sigma of ln(value)
    lo: float
    hi: float
    provenance: Provenance
    source: str  # module and evidence, one line
    log: bool = False
    identifiable: bool | None = None  # None: not tested; False: the clip cannot tell, the prior stands
    engine: str | None = (
        None  # the engine whose contact model or soft body this value belongs to, `Rollout.engine` before
    )
    # the @; None: a physical property. A stiffness also belongs to the mesh it was fitted with

    def check(self) -> list[str]:
        if not (np.isfinite(self.value) and self.lo <= self.value <= self.hi and self.sigma >= 0):
            return [f"value {self.value} outside [{self.lo}, {self.hi}] or bad sigma {self.sigma}"]
        if self.log and not self.lo > 0:
            return ["a log quantity needs lo > 0"]
        lo, x, hi = np.log([self.lo, self.value, self.hi]) if self.log else (self.lo, self.value, self.hi)
        if self.provenance == "identified" and (
            self.identifiable is not True or min(x - lo, hi - x) < 1e-3 * (hi - lo)
        ):
            return ["not identified (at a bound, or not shown to be identifiable)"]
        return []


# The only parameters. An engine adapter must apply all of them and refuse any other name.
PARAMETERS = {
    "/pairs/<a>__<b>:friction": "1; the coefficient the contact between surfaces a and b really has (a <= b)",
    "/pairs/<a>__<b>:restitution": "1; rebound speed / approach speed; absent = 0",
    "/pairs/<a>__<b>:rolling": "m; the lever with which the normal force of the contact holds back a thing that rolls, about 0.0005 for "
    "hard things; over the radius it is the usual coefficient of rolling resistance; absent = 0",
    "/tables/support:lean_x": "1; how far the table goes down per metre towards world x: gravity pulls that way by this share; absent = 0",
    "/tables/support:lean_y": "1; the same towards y",
    "/objects/<id>:density": "kg/m^3; mass and inertia follow from the asset, of a soft thing from its cells at t0; absent = 1000",
    "/objects/<id>:fluffed_share": "1; stiffness of the loose top of a solid, see `fluffed`, over that of the rest; absent = 1",
    # Of what soft things are made of, `Soft.material`. The first two must be given:
    "/materials/<material>:young": "Pa; slope of the stress-strain curve at small strain",
    "/materials/<material>:poisson": "1; how much it gets wider when it is squeezed, 0 to 0.5",
    "/materials/<material>:exponent": "1; how fast a solid stiffens when it is squeezed: n in the law of docs/contract.md, "
    "0 the logarithm, 3 a mass of fibres; absent = 3",
    "/materials/<material>:loss": "1; share of the work of one push that does not come back, 0 to 1; absent = 0",
    "/materials/<material>:cover": "N/m; stretch stiffness of a solid's cover, its own Young's modulus times its "
    "thickness; absent = 0, no cover",
    "/materials/<material>:cover_shear": "N/m; a loose cover that is woven answers along its two yarns, x and y of `cover_flat`, "
    "pulled and pressed alike, and resists with this when they leave the right angle, see docs/contract.md; absent: it pulls "
    "alike in all directions and never pushes",
    "/materials/<material>:slack": "1; share by which a solid's cover is larger than what it is compared with, see "
    "docs/contract.md; below 0 it is tight; absent = 0",
    "/materials/<material>:rub": "1; friction between a loose cover and its filling; must be given for one",
    "/materials/<material>:tension": "1; stiffness of a solid that is pulled over that of the same solid pressed, see "
    "docs/contract.md; loose fibres about 0.01; absent = 1",
    "/materials/<material>:bending": "N m; bending stiffness of a sheet, or of a solid's cover; absent = that of a plate "
    "with its stretch stiffness and thickness",
    # These belong to one take and never move to another, see `Params.shared`; all but the first two are applied by `engine.placed`:
    "/objects/<id>:fluffed": "m; so deep below its upper surface a solid is loose that was shaken up and that nobody has "
    "pressed since, see `engine.firmness`; absent = 0",
    "/drivers/<id>:leads": "m/s per N; how fast a hand that lays something down is led sideways by it, from the first touch on, "
    "see docs/contract.md; absent = 0",
    "/objects/<id>:dx": "m; the body starts this much further along world x",
    "/objects/<id>:dy": "m; the same along y",
    "/objects/<id>:dyaw": "rad; the body starts turned by this much about the vertical through its origin",
    "/drivers/<id>:delay": "s; the driver does everything this much later",
    "/ropes/<id>:let_go": "1; share of the body's weight below which the hand stops paying out; absent = `Rope.let_go`",
    "/ropes/<id>:stretch": "1; length over unstretched length under the body's whole weight; absent = `Rope.stretch`",
}
PARAM_NAME = re.compile(
    rf"/(?:objects/{_ID}:(?:density|fluffed_share)|pairs/(?P<a>{_ID})__(?P<b>{_ID}):(?:friction|restitution|rolling)"
    rf"|tables/support:lean_[xy]"
    rf"|materials/(?P<material>{_ID}):(?:young|poisson|exponent|tension|loss|cover|cover_shear|slack|rub|bending)"
    rf"|(?P<take>objects/{_ID}:(?:fluffed|dx|dy|dyaw)|drivers/{_ID}:(?:delay|leads)|ropes/{_ID}:(?:let_go|stretch)))"
)


@dataclass
class Params(Artifact):
    """Values for the names in `PARAMETERS`. Pairs name surfaces (`Asset.surface`), in alphabetical order; the table
    top or floor is the surface `support`. Two objects of one surface touch as `/pairs/block__block:friction`."""

    TYPE: ClassVar[str] = "params"
    values: dict[str, Quantity] = field(default_factory=dict)
    fit: dict = field(default_factory=dict)  # loss before/after on fit and held-out data, status, rollouts

    def get(self, name: str) -> float:
        return self.values[name].value

    def shared(self) -> Params:
        """What holds for every take of the scene: without start offsets, driver delays and how a hand lets go or is led."""
        return dataclasses.replace(self, values={k: q for k, q in self.values.items() if not _of_one_take(k)})

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        return {k: Quantity(**v) for k, v in value.items()} if name == "values" else value

    def check(self) -> list[str]:
        p: list[str] = []
        for name, q in self.values.items():
            parts = PARAM_NAME.fullmatch(name)
            if parts is None:
                p.append(f"bad parameter name {name!r}")
            elif parts["a"] and parts["a"] > parts["b"]:
                p.append(f"{name}: the surfaces of a pair must be sorted")
            p += [f"{name}: {problem}" for problem in q.check()]
        return p


def _of_one_take(name: str) -> bool:
    parts = PARAM_NAME.fullmatch(name)
    return bool(parts and parts["take"])


# --- S9 --------------------------------------------------------------------------------------------


@dataclass
class Rope:
    """A strap that a hand lets down: it pulls the body it holds and never pushes.

    Until `start` its upper end rests at `top`, or it goes the way that was measured, `path`. From then on it goes down at
    `pace`: slower while the thing below carries part of the weight, and not at all when the hand feels no more than `let_go`
    of it; and it may `drift` sideways, until the body first touches something. An engine asks for `upper(t0)` and then, step
    by step, for `next`.

    A rope that does not stretch is as long as its two ends are apart at the first state, always. A rubber band pulls with
    `pull` of the body's weight instead; it is `length` long when it carries all of it, as it does at the first state.

    A rope with a `width` also resists when the body turns about the upward axis, see `twist`.
    """

    id: str  # also the id of the `drawn` asset that shows it, if there is one
    body: str  # the dynamic thing it holds
    point: list[float] | None  # (3,) m, where it holds a rigid body, in that body's frame; None: see `patch`
    top: list[float]  # (3,) m, world, the upper end at `start`
    speed: float  # m/s, downwards
    start: float  # s, clip time
    let_go: float = 0.05  # share of the body's weight
    patch: str | None = None  # which of `Soft.patches` it holds of a soft thing; each node takes an equal share
    drift: list[float] = _later(default_factory=lambda: [0.0, 0.0])  # m/s along world x and y
    # rows of (t, x, y, z), s and m: the upper end before `start`, measured while the body touches nothing; the last row is
    # `start` and `top`
    path: list[list[float]] = _later(default_factory=list)
    stretch: float = _later(default=1.0)  # length over unstretched length under the body's whole weight; 1: it does not
    length: float | None = _later(default=None)  # m, from the body to the hand under that weight; None: see above
    # m, of the flat band that resists turning as this rope does; 0: it does not. A loop counts as wider than its band: with
    # its two halves a apart at the body and b at the hand as sqrt(3 a b)
    width: float = _later(default=0.0)
    turn: float = _later(
        default=0.0
    )  # rad, how far the body has to turn from its first state until the rope is not twisted

    def pull(self, top: np.ndarray, low: np.ndarray, longer: float = 0.0) -> float:
        """Share of the body's weight with which a band pulls when its ends are at these places and it gets longer by `longer`
        m/s. The law of rubber, l - 1/l^2 with l = length over unstretched length, and a damping of 1 % of the critical one:
        a body that swings on it loses an eighth of its energy with every swing."""
        full, rest = self._rubber()
        stretched = max(1.0, float(np.linalg.norm(np.subtract(top, low))) / rest)
        slope = (1 + 2 / self.stretch**3) / full / rest  # 1/m, of the pull under the whole weight
        damping = 2 * 0.01 * np.sqrt(slope / geom.GRAVITY) * longer if stretched > 1 else 0.0
        return max(0.0, (stretched - stretched**-2) / full + damping)

    def twist(self, pull: float, long: float, turned: float) -> float:
        """N m about the line from the body up to the hand: what a rope that is `long` and pulls with `pull` N turns the body with.
        A band that is twisted lifts what hangs on it, so the weight turns it back. `turned`: how far the body has turned
        since the first state, rad, see `turned`."""
        return -pull * self.width**2 / (12 * long) * (turned - self.turn)

    @staticmethod
    def turned(first: np.ndarray, now: np.ndarray) -> float:
        """rad, how far a body has turned about the upward axis from one quaternion to the other; up to half a turn."""
        w, _, _, z = geom.quat_mul(now, geom.quat_conj(first))
        return 2 * float(np.arctan2(z, w) if w >= 0 else np.arctan2(-z, -w))

    def reach(self, share: float) -> float:
        """m, how long a band is that carries this share of the body's weight and does not change."""
        full, rest = self._rubber()
        return rest * float(max(x.real for x in np.roots([1, -share * full, 0, -1]) if abs(x.imag) < 1e-9))

    def _rubber(self) -> tuple[float, float]:
        if not self.stretch > 1 or self.length is None:
            raise ValueError(f"rope {self.id} does not stretch: no law says how it pulls, it keeps its length")
        return self.stretch - self.stretch**-2, self.length / self.stretch

    def pace(self, share: float) -> float:
        """m/s, how fast the hand goes down when the rope carries this share of the body's weight: its plain mean over the last
        0.1 s, not a fading one."""
        return self.speed * float(np.clip((share - self.let_go) / 0.15, 0, 1))

    def upper(self, t: float) -> np.ndarray:
        """(3,) m, the upper end at clip time t as long as the rope has carried the whole weight and the body is free."""
        if t < self.start and self.path:
            times, *places = np.transpose(self.path)
            return np.array([np.interp(t, times, x) for x in places])
        return np.asarray(self.top, float) + np.array([*self.drift, -self.speed]) * max(0.0, t - self.start)

    def next(self, top: np.ndarray, t: float, dt: float, share: float, free: bool) -> np.ndarray:
        """(3,) m, the upper end at t + dt when it is at `top` at clip time t. `share`: as in `pace`; `free`: the body has
        touched nothing so far."""
        if t < self.start:
            return self.upper(t + dt)
        return top + np.array([*(self.drift if free else (0.0, 0.0)), -self.pace(share)]) * dt


@dataclass
class Scene(Artifact):
    """The scene as geometry and first state, made from assets and poses only. An engine adapter takes it together
    with `Params`; docs/contract.md says what `mjcf/scene.xml` contains (no friction, density 1000).

    Each object id is also the MJCF body name. Driver bodies follow the `driver_*` time series; no force from the scene
    moves them. Nothing holds a dynamic body.

    Soft things are dynamic too, but they are not in `scene.xml`: an engine builds them from `soft`, `soft0` and `cells`.
    They stand still at t0, in the shape their own weight gives them; the shape without any load is the engine's to find.
    """

    TYPE: ClassVar[str] = "scene"
    mjcf: Path = _file(default=None)  # directory named `mjcf` with scene.xml and its meshes
    roles: dict[str, Role] = field(default_factory=dict)  # every object that is neither background nor drawn
    surfaces: dict[str, str] = field(default_factory=dict)  # object id -> surface
    metric: bool = False  # as `Camera.metric`
    t0: float = 0.0  # clip time at which the rollout starts
    duration: float = 0.0  # s
    record_hz: float = 480.0  # samples per second of the rollout, 16 per frame: impacts are sharp in time
    pos0: dict[str, np.ndarray] = _arrays()  # (3,) state of dynamic rigid bodies at t0
    quat0: dict[str, np.ndarray] = _arrays()  # (4,)
    linvel0: dict[str, np.ndarray] = _arrays()  # (3,) m/s, of the centre of mass, world axes
    angvel0: dict[str, np.ndarray] = _arrays()  # (3,) rad/s, world axes
    driver_t: dict[str, np.ndarray] = _arrays()  # (N,) s, clip time
    driver_pos: dict[str, np.ndarray] = _arrays()  # (N, 3)
    driver_quat: dict[str, np.ndarray] = _arrays()  # (N, 4)
    soft: dict[str, Soft] = _later(
        default_factory=dict
    )  # what the soft things are made of; here each names its material
    soft0: dict[str, np.ndarray] = _arrays()  # (N, 3) m, their nodes at t0 in the world, in the order of `Assets.nodes`
    cells: dict[str, np.ndarray] = _arrays()  # (C, 4 | 3 | 2) int, as in `Assets`
    cover0: dict[str, np.ndarray] = _arrays()  # (M, 3) m, the cloth of a loose cover at t0 in the world, as in `Assets`
    cover_faces: dict[str, np.ndarray] = _arrays()  # (G, 3) int
    cover_flat: dict[str, np.ndarray] = _arrays()  # (M, 2) m
    ropes: list[Rope] = _later(default_factory=list)
    soft_hz: float = _later(
        default=60.0
    )  # samples per second of the nodes in the rollout: 60 for a thing let down slowly,
    # 240 for one that falls and is stopped within 50 ms; a whole part of `record_hz`
    support: list[list[float]] = _later(default_factory=list)  # as `Assets.support`

    @property
    def xml(self) -> Path:
        return Path(self.mjcf) / "scene.xml"

    def held(self, rope: Rope) -> np.ndarray:
        """(3,) m, world, the lower end of a rope at t0. Its length is the distance from here to `rope.upper(t0)`."""
        if rope.patch is not None:
            return self.soft0[rope.body][self.soft[rope.body].patches[rope.patch]].mean(0)
        return self.pos0[rope.body] + geom.quat_to_mat(self.quat0[rope.body]) @ rope.point

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        if name == "soft":
            return {i: Soft(**v) for i, v in value.items()}
        return [Rope(**r) for r in value] if name == "ropes" else value

    def check(self) -> list[str]:
        p: list[str] = []
        _ids(p, [*self.roles, *(r.id for r in self.ropes)])
        if {"background", "drawn"} & set(self.roles.values()) or set(self.surfaces) != set(self.roles):
            p.append("roles hold neither background nor drawn objects, and every object has a surface")
        soft = set(self.soft)
        dynamic = {i for i, r in self.roles.items() if r == "dynamic"} - soft
        drivers = {i for i, r in self.roles.items() if r == "driver"}
        if self.mjcf is None or not self.xml.exists():
            p.append("mjcf/scene.xml is missing")
        else:
            bodies = _bodies(self.xml)
            p += [f"scene.xml has no body {i}" for i in sorted(set(self.roles) - soft - bodies)]
            p += [f"{i} is soft and must not be in scene.xml" for i in sorted(soft & bodies)]
        for name, width in (("pos0", 3), ("quat0", 4), ("linvel0", 3), ("angvel0", 3)):
            table = getattr(self, name)
            if set(table) != dynamic:
                p.append(f"{name} must cover exactly the dynamic rigid bodies {sorted(dynamic)}")
            for i, value in table.items():
                if _finite(p, f"{name}/{i}", value, width) and name == "quat0":
                    _unit(p, f"{name}/{i}", value[None])
        if not drivers == set(self.driver_t) == set(self.driver_pos) == set(self.driver_quat):
            p.append(f"driver_t, driver_pos and driver_quat must cover exactly the drivers {sorted(drivers)}")
        else:
            for i in drivers:
                if _increasing(p, f"driver_t/{i}", self.driver_t[i]):
                    n = len(self.driver_t[i])
                    _finite(p, f"driver_pos/{i}", self.driver_pos[i], n, 3)
                    if _finite(p, f"driver_quat/{i}", self.driver_quat[i], n, 4):
                        _unit(p, f"driver_quat/{i}", self.driver_quat[i])
                    late, early = self.driver_t[i][0] - self.t0, self.t0 + self.duration - self.driver_t[i][-1]
                    if max(late, early) > 1.5 / self.record_hz:  # the engine would hold the last pose without a word
                        p.append(f"driver_t/{i} must cover the rollout from t0 to t0 + duration")
        if not (self.duration > 0 and self.record_hz > 0):
            p.append("duration and record_hz must be positive")
        _outline(p, self.support)
        if not soft == set(self.soft0) == set(self.cells):
            p.append(f"soft0 and cells must cover exactly the soft things {sorted(soft)}")
        loose = {i for i, s in self.soft.items() if s.cover == "loose"}
        _cloths(p, loose, self.cover0, self.cover_faces, self.cover_flat, self.soft)
        if p:
            return p
        for i, what in self.soft.items():
            p += [f"{i}: {problem}" for problem in what.check(self.soft0[i], self.cells[i])]
            if self.roles.get(i) != "dynamic" or not what.material:
                p.append(f"{i}: a soft thing is dynamic, and a scene names its material")
            if (low := min(x[i][:, 2].min() for x in (self.soft0, self.cover0) if i in x)) < -1e-3 and not self.support:
                p.append(f"{i}: its lowest node lies {-1e3 * low:.1f} mm below the table")
        if soft and not _whole(self.record_hz / self.soft_hz if self.soft_hz > 0 else 0):
            p.append(f"record_hz {self.record_hz} must be a multiple of soft_hz {self.soft_hz}")
        return p + [f"rope {r.id}: {problem}" for r in self.ropes for problem in ([] if p else self._hangs(r))]

    def _hangs(self, r: Rope) -> list[str]:
        """What is wrong with a rope."""
        if self.roles.get(r.body) != "dynamic":
            return [f"{r.body} is no dynamic thing of this scene"]
        if r.body in self.soft:
            if r.point is not None or r.patch not in self.soft[r.body].patches:
                return [f"it needs one of the patches of {r.body}, {sorted(self.soft[r.body].patches)}, and no point"]
        elif r.patch is not None or np.shape(r.point) != (3,) or not np.isfinite(r.point).all():
            return [f"it needs a point (3,) of {r.body}, and no patch"]
        if np.shape(r.top) != (3,) or np.shape(r.drift) != (2,) or not np.isfinite([*r.top, *r.drift, r.start]).all():
            return ["top must be a place (3,), drift a speed (2,) and start a time"]
        if r.path:
            way = np.asarray(r.path, float)
            if way.ndim != 2 or way.shape[1] != 4 or not np.isfinite(way).all() or np.any(np.diff(way[:, 0]) <= 0):
                return ["path must be rows of (t, x, y, z), one after the other"]
            if np.abs(way[-1] - [r.start, *r.top]).max() > 1e-6 or way[0, 0] > self.t0 + 1e-6:
                return ["path must go from t0 or earlier to `start` and `top`"]
        p = [] if r.speed >= 0 and 0 <= r.let_go < 1 else [f"speed {r.speed} below 0, or let_go {r.let_go} not in 0..1"]
        if not 0 <= r.width < 0.5 or not abs(r.turn) <= np.pi or (r.width and r.body in self.soft):
            p.append(f"width {r.width} m and turn {r.turn} rad are those of a band on a rigid thing")
        top, low = r.upper(self.t0), self.held(r)
        if not top[2] > low[2]:
            p.append("its upper end must be above the place where it holds")
        if not (r.stretch >= 1 and (r.length or 0) > 0 if r.stretch != 1 else r.length is None):
            p.append("a stretch above 1 needs a length, and a rope without stretch has the length of its first state")
        elif r.stretch > 1 and not 0.8 < r.pull(top, low) < 1.2:
            p.append(f"at t0 it pulls with {r.pull(top, low):.2f} of the body's weight and not with all of it")
        return p


def _whole(ratio: float) -> bool:
    return ratio >= 1 and abs(ratio - round(ratio)) < 1e-6 * ratio


def _bodies(xml: Path) -> set[str]:
    """Names of all bodies in an MJCF file and the files it includes."""
    root = ElementTree.parse(xml).getroot()
    names = {b.get("name", "") for b in root.iter("body")}
    return names.union(*(_bodies(xml.parent / i.get("file", "")) for i in root.iter("include")))


# --- S8 --------------------------------------------------------------------------------------------


@dataclass
class Rollout(Artifact):
    """What the engine computed, on a uniform clock of `Scene.record_hz` (motion blur reads between frames)."""

    TYPE: ClassVar[str] = "rollout"
    t: np.ndarray = _array(default=None)  # (T,) s, clip time
    pos: dict[str, np.ndarray] = _arrays()  # (T, 3) every rigid body of `Scene.roles`; static ones do not change
    quat: dict[str, np.ndarray] = _arrays()  # (T, 4)
    overlap: np.ndarray = _array(default=None)  # (T,) m, deepest overlap of any two bodies at each sample
    contacts: list[dict] = field(default_factory=list)  # {"t", "a", "b"} first touch of each pair, ids or `support`
    engine: str = ""  # name@version
    settings: dict = field(default_factory=dict)  # everything that changes the result: dt, solver, iterations
    soft_t: np.ndarray | None = _array(default=None)  # (S,) s, clip time, the clock of `soft`: `Scene.soft_hz`
    # The nodes of every soft thing in the order of `Scene.soft0`, whatever the engine computes with; float32 is enough
    soft: dict[str, np.ndarray] = _arrays()  # (S, N, 3) m, world
    # The nodes of every loose cover in the order of `Scene.cover0`: what is seen hangs on them, see `outside`
    cover: dict[str, np.ndarray] = _arrays()  # (S, M, 3) m, world
    # The vertices of its visual mesh, from an engine that solves them one by one. `surface` picks what there is
    drawn: dict[str, np.ndarray] = _arrays()  # (S, V, 3) m, world
    unloaded: dict[str, np.ndarray] = (
        _arrays()
    )  # (N, 3) m: its shape without weight and contacts, as the engine found it
    squeeze: np.ndarray | None = _array(default=None)  # (T,) volume of the smallest cell as a share of its volume in
    # `unloaded` (area of a sheet, length of a strand); 0 or less: inside out
    rope_top: dict[str, np.ndarray] = _arrays()  # (T, 3) m, world: the upper end of every rope, by the rope's id
    rope_low: dict[str, np.ndarray] = _arrays()  # (T, 3) m, world: where it holds its body
    rope_pull: dict[str, np.ndarray] = _arrays()  # (T,) N, never below 0
    # The sum of the contact forces with which the scene pushes a driver, by its id: what it takes to move it as it moves,
    # without weight, inertia and ropes. An engine that does not report it leaves it empty
    driver_force: dict[str, np.ndarray] = _arrays()  # (T, 3) N, world

    def nodes(self, object_id: str, t: float | np.ndarray) -> np.ndarray:
        """(*t.shape, N, 3) m, world: the nodes of a soft thing at clip time t, straight between two samples. Before the
        first and after the last sample as in `at`."""
        return _straight(self.soft_t, self.soft[object_id], t)

    def outside(self, object_id: str, t: float | np.ndarray) -> np.ndarray:
        """(*t.shape, N, 3) m, world: the nodes of `Assets.outside` at clip time t, for `Assets.drawn` and the ties of `Tracks`."""
        return _straight(self.soft_t, self.cover.get(object_id, self.soft[object_id]), t)

    def surface(self, assets: Assets, object_id: str, t: float | np.ndarray) -> np.ndarray:
        """(*t.shape, V, 3) m, world: the vertices of a soft thing's visual mesh at clip time t, in their order. Whoever draws
        or measures its surface takes them from here."""
        if object_id not in self.drawn:
            return assets.drawn(object_id, self.outside(object_id, t))
        first, own = self.drawn[object_id][0], assets.drawn(object_id, self.outside(object_id, self.soft_t[0]))
        if first.shape != own.shape or np.linalg.norm(first - own, axis=1).max() > 1e-3:
            raise ArtifactError(f"drawn/{object_id} does not begin as the visual mesh of these assets")
        return _straight(self.soft_t, self.drawn[object_id], t)

    def at(self, object_id: str, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pose at clip time t: position (..., 3), quaternion (..., 4). After the last sample things stay where they are.

        Up to 0.05 s before the first one they move as in the first step: the shutter opens for the upper rows of the
        first frame before the time of that frame.

        By the id of a rope: the pose of the `drawn` asset that shows it, from its lower end straight towards its upper one.
        """
        if object_id in self.rope_top:
            low, top = (_straight(self.t, x[object_id], t) for x in (self.rope_low, self.rope_top))
            return low, geom.up_to(top - low)
        pos, quat = self.pos[object_id], self.quat[object_id]
        early = np.clip(np.asarray(t, dtype=np.float64) - self.t[0], -0.05, 0)[..., None] / (self.t[1] - self.t[0])
        turn = geom.quat_to_rotvec(geom.quat_mul(quat[1], geom.quat_conj(quat[0])))
        p, q = _between(self.t, pos, quat, t)
        return p + early * (pos[1] - pos[0]), geom.quat_mul(geom.rotvec_to_quat(early * turn), q)

    def check(self) -> list[str]:
        p: list[str] = []
        _ids(p, [*self.pos, *self.soft, *self.rope_top])
        if set(self.quat) != set(self.pos):
            p.append(f"quat covers {sorted(self.quat)}, pos covers {sorted(self.pos)}")
        if not _increasing(p, "t", self.t):
            return p
        _uniform(p, "t", self.t)
        _finite(p, "overlap", self.overlap, len(self.t))
        for i in self.pos:
            _finite(p, f"pos/{i}", self.pos[i], len(self.t), 3)
            if _finite(p, f"quat/{i}", self.quat.get(i), len(self.t), 4):
                _unit(p, f"quat/{i}", self.quat[i])
        if "@" not in self.engine:
            p.append("engine must be name@version")
        for i, force in self.driver_force.items():
            if i not in self.pos:
                p.append(f"driver_force knows {i}, pos does not")
            _finite(p, f"driver_force/{i}", force, len(self.t), 3)
        return p + self._bends() + self._hangs()

    def _bends(self) -> list[str]:
        """What is wrong with the soft things."""
        p: list[str] = []
        if not self.soft:
            return p if self.soft_t is None and self.squeeze is None else ["soft_t and squeeze belong to soft things"]
        _finite(p, "squeeze", self.squeeze, len(self.t))
        for name, table in (("cover", self.cover), ("drawn", self.drawn)):
            if set(table) - set(self.soft):
                p.append(f"{name} knows {sorted(table)}, soft only {sorted(self.soft)}")
        if set(self.unloaded) != set(self.soft):
            p.append(f"unloaded covers {sorted(self.unloaded)}, soft covers {sorted(self.soft)}")
        if not _increasing(p, "soft_t", self.soft_t):
            return p
        _uniform(p, "soft_t", self.soft_t)
        step = float(self.soft_t[1] - self.soft_t[0])
        if abs(self.soft_t[0] - self.t[0]) > 1e-6 or not -1e-6 < self.t[-1] - self.soft_t[-1] < step + 1e-6:
            p.append("soft_t must start with t and end less than one of its own steps before the end of t")
        for i, x in self.soft.items():
            if _finite(p, f"soft/{i}", x, len(self.soft_t), None, 3):
                _finite(p, f"unloaded/{i}", self.unloaded.get(i), x.shape[1], 3)
        for name, table in (("cover", self.cover), ("drawn", self.drawn)):
            for i, x in table.items():
                _finite(p, f"{name}/{i}", x, len(self.soft_t), None, 3)
        return p

    def _hangs(self) -> list[str]:
        """What is wrong with the ropes."""
        p: list[str] = []
        if not set(self.rope_top) == set(self.rope_low) == set(self.rope_pull):
            return ["rope_top, rope_low and rope_pull must cover the same ropes"]
        for i, pull in self.rope_pull.items():
            _finite(p, f"rope_top/{i}", self.rope_top[i], len(self.t), 3)
            _finite(p, f"rope_low/{i}", self.rope_low[i], len(self.t), 3)
            if _finite(p, f"rope_pull/{i}", pull, len(self.t)) and pull.min() < 0:
                p.append(f"rope {i} pushes with up to {-pull.min():.3g} N")
        return p


def _uniform(problems: list[str], name: str, t: np.ndarray) -> None:
    steps = np.diff(t.astype(np.float64))
    if np.abs(steps / steps.mean() - 1).max() > 1e-2:
        problems.append(f"{name} must be uniform")


def _straight(times: np.ndarray, x: np.ndarray, t: float | np.ndarray) -> np.ndarray:
    """(*t.shape, *x.shape[1:]) straight lines between the samples. After the last one things stay where they are; up to
    0.05 s before the first one they move as in the first step."""
    t = np.clip(np.asarray(t, dtype=np.float64), times[0] - 0.05, times[-1])
    i = np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 2)
    u = ((t - times[i]) / (times[i + 1] - times[i])).reshape(t.shape + (1,) * (x.ndim - 1))
    return x[i] + (x[i + 1] - x[i]) * u


# --- S5 --------------------------------------------------------------------------------------------


@dataclass
class Material:
    """Surface of one object. Colours are linear, 0..1.

    A texture takes the place of `base_color`, which then is its mean: for whoever draws without textures. `support` has no
    mesh, so its material is one colour with its gloss; how the table looks is in the plate.
    """

    base_color: list[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    base_color_texture: str | None = None  # file in `textures/`, sRGB PNG, on the visual mesh's UVs
    roughness: float = 0.5
    ior: float = 1.5
    metallic: float = 0.0
    coat: float = 0.0
    through: float = _later(default=0.0)  # share of the scattered light that leaves on the far side of a thin sheet
    coat_roughness: float = _later(default=0.03)  # of the clear layer that `coat` puts on top
    # RGB, share of the light that goes straight through a thin sheet, such as a window; it mirrors by `ior`. []: nothing does
    clear: list[float] = _later(default_factory=list)
    glow: list[float] = _later(default_factory=list)  # RGB, linear, light of its own, as `Light.radiance`. []: none
    worn: str = _later(default="")  # the name of the material that shows where this one is broken off a bent sheet
    inner: str = _later(default="")  # and of the one on the back of the sheet, where its triangles are seen clockwise


@dataclass
class Light:
    """Emitter in the world frame. `radiance` is linear RGB in the clip's own units (camera exposure 1).

    A `sun` is a disc in the sky: what it sheds on a surface facing it is its radiance times the solid angle of the disc.
    """

    kind: Literal["world", "area", "sun"]
    radiance: list[float]
    pos: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])  # emits along its -z axis
    size: list[float] = field(default_factory=lambda: [1.0, 1.0])  # m; sun: (its full diameter in rad,)
    # `.npy` file in `textures/`, (H, W, 3) float32, a factor on `radiance` from place to place. `area`: rows go along -y of the
    # rectangle and columns along +x. `world`: the picture all around, up in the first row, +Y in the middle column, +X right of it
    picture: str = _later(default="")


@dataclass
class CameraProfile:
    """What the real camera did to the light, applied to rendered light in this order.

    The plate already went through the lens: only noise is added to it, everything else would count twice.
    """

    gain: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])  # exposure and white balance
    vignette: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # 1 + a r^2 + b r^4 + c r^6, r=1 at corner
    focus_m: float | None = None  # focus distance; None: everything is sharp
    aperture_m: float = 0.0  # lens opening diameter
    shutter_s: float = 0.0  # exposure time; motion blur
    readout_s: float = 0.0  # rolling shutter, first to last row; bends fast things, see `geom.row_time`
    psf_px: float = 0.0  # gaussian sigma of lens and debayering blur
    # (3,) scene light after `gain` at which each channel of the sensor is full, taken off before `colors`; [] = none
    limit: list[float] = _later(default_factory=list)
    chroma_px: float = 0.0  # gaussian sigma by which the file's colour is softer than its brightness, as codecs keep it
    sharpen: float = 0.0  # unsharp amount of the camera's own processing
    noise: list[float] = field(default_factory=lambda: [0.0, 0.0])  # variance = a*x + b, linear
    noise_corr_px: float = 0.0  # gaussian sigma of the noise's spatial correlation
    noise_frozen: bool = False  # the clip's codec skips still blocks, so its noise stands still
    # (3, 3) scene colour -> the file's own, both linear; [] = the same numbers. A camera sees stronger colours than an sRGB
    # file holds and cuts the channel that falls below 0. Paint, lamps and the plate are in scene numbers, `geom.P3_TO_SRGB`.
    colors: list[list[float]] = field(default_factory=list)
    curve: list[float] = field(
        default_factory=list
    )  # the file's linear light at display level 0..255, increasing; [] = sRGB
    # (F, 3) factor on the whole picture in every frame of the clip, linear, scene colours, on top of `gain`: a camera that
    # changes its exposure while it films. [] = it does not. The plate, paint and lamps are what is left after dividing by it
    gain_t: list[list[float]] = _later(default_factory=list)

    def to_linear(self, display: np.ndarray) -> np.ndarray:
        """Display values 0..1, as a player shows them -> linear light of the scene. A channel at 0 or 1 may have been cut."""
        if self.curve:
            light = np.interp(display, np.arange(256) / 255, self.curve).astype(np.float32)
        else:
            light = geom.srgb_to_linear(display)
        return light @ np.linalg.inv(self.colors).T.astype(np.float32) if self.colors else light

    def recorded(self, linear: np.ndarray) -> np.ndarray:
        """Linear light of the scene -> the file's own linear light, before the file cuts anything off."""
        linear = np.minimum(linear, np.asarray(self.limit, np.float32)) if self.limit else linear
        return linear @ np.asarray(self.colors, np.float32).T if self.colors else linear

    def to_display(self, linear: np.ndarray) -> np.ndarray:
        """Linear light of the scene -> display values 0..1, clipped like the camera does."""
        return self.encode(self.recorded(linear))

    def encode(self, recorded: np.ndarray) -> np.ndarray:
        """The file's linear light -> display values 0..1, clipped."""
        if not self.curve:
            return np.clip(geom.linear_to_srgb(recorded), 0, 1)
        return np.interp(recorded, self.curve, np.arange(256) / 255).astype(np.float32)


MATERIAL_NAME = re.compile(rf"{_ID}(?:/{_ID})?")
SHA256 = re.compile("[0-9a-f]{64}")


@dataclass
class Appearance(Artifact):
    TYPE: ClassVar[str] = "appearance"
    # object id or `support`, or `<object>/<group>` for one `usemtl` group of its mesh -> material
    materials: dict[str, Material] = field(default_factory=dict)
    lights: list[Light] = field(default_factory=list)
    camera: CameraProfile = field(default_factory=CameraProfile)
    plate: np.ndarray | None = _array(default=None)  # (H, W, 3) float, linear, as the camera saw it, without noise
    # that changes in time: the scene without the moving objects, their shadows and their reflections
    plate_count: np.ndarray | None = _array(default=None)  # (H, W) int: frames that showed the pixel; 0 = filled in
    textures: Path | None = _file(default=None)  # directory named `textures`
    # (H, W) factor on the light that `support` and whatever else the plate shows mirrors, where they are not alike all over; None: 1
    shine: np.ndarray | None = _array(default=None)
    # (H, W) share of the plate's light that a place gives off by itself, such as lamps below a floor of glass: no shadow takes it away,
    # and nothing of it is a mirror image. None: 0
    own: np.ndarray | None = _array(default=None)
    # (H, W, 4) linear, as the camera saw it: light times cover, and cover, of what stands still before everything that moves
    front: np.ndarray | None = _array(default=None)
    # object id -> `Assets.mesh_sha256` of the mesh its textures were painted on: on another mesh every piece of them would lie
    # in the wrong place, so a renderer refuses that
    painted_on: dict[str, str] = field(default_factory=dict)

    @classmethod
    def _restore(cls, name: str, value: Any) -> Any:
        if name == "materials":
            return {k: Material(**v) for k, v in value.items()}
        if name == "lights":
            return [Light(**v) for v in value]
        return CameraProfile(**value) if name == "camera" else value

    def check(self) -> list[str]:
        p: list[str] = []
        if self.plate is not None:
            _shape(p, "plate", self.plate, None, None, 3)
            _shape(p, "plate_count", self.plate_count, *self.plate.shape[:2])
            for name, table, more in (("shine", self.shine, ()), ("own", self.own, ()), ("front", self.front, (4,))):
                if table is not None:
                    _finite(p, name, table, *self.plate.shape[:2], *more)
            if self.own is not None and not (self.own.min() >= 0 and self.own.max() <= 1):
                p.append("own is a share, 0 to 1")
        p += [f"bad material name {k!r}" for k in self.materials if not MATERIAL_NAME.fullmatch(k)]
        curve = self.camera.curve
        if curve and (len(curve) != 256 or np.any(np.diff(curve) <= 0)):
            p.append("camera.curve needs 256 increasing values")
        colors = np.asarray(self.camera.colors, float)
        if colors.size and (colors.shape != (3, 3) or not np.allclose(colors.sum(1), 1, atol=1e-3)):
            p.append("camera.colors needs 3 rows of 3 that add up to 1: white stays white")
        p += [f"painted_on[{k!r}] is no sha256" for k, v in self.painted_on.items() if not SHA256.fullmatch(v)]
        p += [f"{k}: through is a share, not {m.through}" for k, m in self.materials.items() if not 0 <= m.through <= 1]
        if (full := self.camera.limit) and (len(full) != 3 or min(full) <= 0):
            p.append(f"camera.limit is one positive number for each colour, not {full}")
        moving = np.asarray(self.camera.gain_t, float)
        if moving.size and _finite(p, "camera.gain_t", moving, None, 3) and moving.min() <= 0:
            p.append("camera.gain_t must be positive")
        return p


# --- S10, S13 --------------------------------------------------------------------------------------


@dataclass
class Frames(Artifact):
    """Rendered pictures on the clip's grid: all of the clip, a stretch of it, or single ones; `t` says which."""

    TYPE: ClassVar[str] = "frames"
    images: Path = _file(default=None)  # directory named `images`, `000000.png` ... in the order of `t`
    size: tuple[int, int] = (1280, 720)
    t: np.ndarray = _array(default=None)  # (F,) s
    mode: Literal["preview", "plate", "full"] = "preview"
    plate_share: float = 0.0  # mean share of pixels taken from the real video, untouched or relit
    relit_share: float = 0.0  # mean share of pixels taken from it whose light was changed by more than 5 %
    renderer: str = ""  # name@version
    seconds_per_frame: float = 0.0
    about: list[str] = _later(
        default_factory=list
    )  # what whoever sees the film has to know of how it was made, a line each

    def read(self, start: int = 0, stop: int | None = None, step: int = 1) -> np.ndarray:
        picks = range(len(self.t))[slice(start, stop, step)]
        return np.stack([media.read_image(Path(self.images) / f"{i:06d}.png") for i in picks])

    def check(self) -> list[str]:
        p: list[str] = []
        if _increasing(p, "t", self.t, least=1) and _exists(p, "images", self.images):
            missing = [i for i in range(len(self.t)) if not (Path(self.images) / f"{i:06d}.png").exists()]
            if missing:
                p.append(f"{len(missing)} images are missing, first {missing[0]}")
            elif Image.open(Path(self.images) / "000000.png").size != tuple(self.size):
                p.append(f"the images are not {self.size}")
        if self.mode == "full" and self.plate_share > 0:
            p.append("a full render has no plate pixels")
        if not 0 <= self.relit_share <= self.plate_share <= 1:
            p.append("relit pixels are plate pixels, both as shares 0..1")
        return p


@dataclass
class Report(Artifact):
    """What the run showed. `gates` are fixed before the run; a value the run could not measure is None."""

    TYPE: ClassVar[str] = "report"
    metrics: dict[str, float | None] = field(default_factory=dict)
    gates: list[dict] = field(default_factory=list)  # {"name", "value", "limit", "op", "passed"}
    compare: Path | None = _file(default=None)  # side-by-side video
    notes: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.gates) and all(g["passed"] for g in self.gates)

    def check(self) -> list[str]:
        ops = {"<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}
        p: list[str] = []
        for g in self.gates:
            if set(g) != {"name", "value", "limit", "op", "passed"} or g["op"] not in ops:
                p.append(f"bad gate {g}")
            elif g["passed"] != (g["value"] is not None and ops[g["op"]](g["value"], g["limit"])):
                p.append(f"gate {g['name']}: passed is {g['passed']} for {g['value']} {g['op']} {g['limit']}")
        return p


_ALL = (Clip, Camera, Masks, Assets, Poses, Tracks, Pull, Robot, Params, Scene, Rollout, Appearance, Frames, Report)
TYPES: dict[str, type[Artifact]] = {c.TYPE: c for c in _ALL}
