"""The rigid events of GAUGE as our types.

What the files are:

- `<body>: {x, y, z, qx, qy, qz, qw}` at 30 samples per second, millimetres, quaternions scalar last. The time axis is right: on it
  the ball falls with 9.816 +- 0.013 m/s^2. At rest a pose jitters by 0.02 mm and 0.02 degrees.
- A pose is that of a frame of markers glued to the body. Its origin is meant to be that of the body's OBJ file, but is up to
  15 mm off; its axes are the file's in another order, in some recordings turned by up to 50 degrees. So where a body rests
  on another one the shapes decide how they touch, see `rested`.
- An asset's origin is the centre of mass. For a pyramid and a wedge that is not the origin of the OBJ file, which is the point
  the paper scores: `Event.point`.
- The ground lies 5 mm above the laboratory's z = 0 (metadata). Here it is z = 0.

Masses, frictions and restitutions are measured, without an uncertainty. The value of a pair is the one listed for the body that
moves: the part below it is listed with the lowest value of all bodies that touch it, so that an engine that takes the larger
of the two arrives at the same.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..contract import Asset, Assets, Refused, Shape, geom, mesh
from .published import TABLE

CLIPS = Path(__file__).resolve().parents[3] / "data" / "clips"
REVISION = "033bbe0ecc5283128cae590c447875066847f298"  # of the dataset, everywhere
FPS = 30.0
NAME = re.compile(r"(?P<family>[a-z]+_[a-z]+|turntable)(?:_(?P<task>\d))?(?:_(?P<material>wood|plastic|metal))?")
ELSEWHERE = {"slope_slider_2_plastic": "gauge-slope-slider-plastic-task2"}  # fetched before the others, with its video
FIRST_TASK = {"nonsmooth_contact": 3}  # what the metadata call the folder `task-1`
MESH = {"base": "tehC"}  # the others are called like their bodies
PIECES = {"squarebase": 5, "tribase": 2}  # convex parts of the bodies that are not convex
MADE_OF = {"wood": "wooden", "plastic": "plastic", "metal": "metal", "soft": "rubber"}
GROUND = 0.0055  # m, where the metadata do not say it; nothing gets down there in those events


@dataclass
class Take:
    """One recording, or the mean of several: (F, 3) and (F, 4) for every body, in the frames of the assets."""

    pos: dict[str, np.ndarray] = field(default_factory=dict)
    quat: dict[str, np.ndarray] = field(default_factory=dict)

    def __len__(self) -> int:
        return min(map(len, self.pos.values()))


@dataclass
class Event:
    name: str
    body: str  # the one whose path is scored
    part: str | None  # what it rests on or falls on; None: the ground alone
    driven: bool  # a motor moves the part
    falls: bool  # let go in the air
    assets: Assets
    labels: dict[str, str]
    friction: float
    restitution: float
    density: float
    point: np.ndarray  # (3,) what the paper scores, in the frame of the body's asset
    start: Take  # the paper's: one pose, at rest
    trials: list[Take]

    @property
    def frames(self) -> int:
        return TABLE[self.name].frames

    def path(self, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """(F, D) of the point the paper scores, from the poses of the body; of the ball it scores the height alone."""
        made = path(pos, quat, self.point)
        return made[:, 2:] if self.part is None else made

    def real(self, take: Take) -> np.ndarray:
        """(F, D) of a recording, over the samples that the paper compares."""
        return self.path(take.pos[self.body][: self.frames], take.quat[self.body][: self.frames])


def path(pos: np.ndarray, quat: np.ndarray, point: np.ndarray) -> np.ndarray:
    """(F, 3) of a point of a body, given in its own frame."""
    return pos + geom.quat_to_mat(quat) @ point


def load(name: str, folder: Path) -> Event:
    """One line of the paper's table. Its meshes are written to `folder/meshes`."""
    if name not in TABLE:
        raise Refused("unknown_event", f"{name}; there are {', '.join(TABLE)}")
    said = NAME.fullmatch(name).groupdict()
    family, material = said["family"], said["material"] or "soft"
    clip = f"gauge-{family.replace('_', '-')}"
    metadata = json.loads(_read(clip, f"metadata/rigid/{family}.json"))
    key = f"task-{int(said['task']) + FIRST_TASK.get(family, 1) - 1}" if said["task"] else "default"
    task = metadata["tasks"][key]
    body, *others = task["assets"]
    part = others[0] if others else None
    place = {i: np.array(_of(task["translation"][i], material)) for i in task["translation"]}
    ground = place.pop("ground", [0, 0, GROUND])[2]
    start = Take()
    meshes = folder / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    driven = bool(part and task["kinematic"][part])
    items, coms = [], {}
    for i, at in place.items():
        role = "dynamic" if i == body else "driver" if driven else "static"
        asset, coms[i] = _asset(clip, i, role, meshes)
        items.append(asset)
        start.quat[i] = _euler(_of(task["orientation"][i], material))[None]
        start.pos[i] = at - [0, 0, ground] + geom.quat_to_mat(start.quat[i]) @ coms[i]
    files = "/".join(
        filter(None, ["data/rigid", family, "json", said["material"], said["task"] and f"task-{said['task']}"])
    )
    clip = ELSEWHERE.get(name, clip)
    trials = [_take(json.loads(_read(clip, f)), start, coms, ground) for f in _trials(clip, files)]
    numbers = metadata["assets"][body]["material"][material]
    bounce = numbers["restitution"]
    return Event(
        name=name,
        body=body,
        part=part,
        driven=driven,
        falls=family in ("nonsmooth_contact", "bouncing_ball"),
        assets=Assets(items, meshes, metric=True, size_sigma=0.002),
        labels={i: _label(i, metadata["assets"], material) for i in place},
        friction=numbers["friction"],
        restitution=bounce[key] if isinstance(bounce, dict) else bounce,
        density=numbers["mass"] / items[0].volume,
        point=-coms[body],
        start=start,
        trials=trials,
    )


def mean(takes: list[Take], event: Event) -> Take:
    """The mean recording, sample by sample, over the samples that all of them have. Where a motor turned its part the other way
    than in most recordings, as in the first one of `turntable_3_wood`, that recording is left out."""
    if event.driven:
        takes = _alike(takes, event.part)
    count, first = min(map(len, takes)), takes[0]
    made = Take({i: np.mean([t.pos[i][:count] for t in takes], 0) for i in first.pos})
    for i, quat in first.quat.items():
        back = geom.quat_conj(quat[:count])
        off = [geom.quat_to_rotvec(geom.quat_mul(t.quat[i][:count], back)) for t in takes]
        made.quat[i] = geom.quat_mul(geom.rotvec_to_quat(np.mean(off, 0)), quat[:count])
    return made


def _alike(takes: list[Take], part: str) -> list[Take]:
    """Those in which the part is never a quarter turn away from where it is in the most typical one."""
    count = min(map(len, takes))
    turns = np.stack([t.quat[part][:count] for t in takes])
    apart = 2 * np.arccos(np.clip(np.abs(np.einsum("atk,btk->abt", turns, turns)), 0, 1))
    typical = apart.mean(2).sum(1).argmin()
    return [t for t, far in zip(takes, apart[typical].max(1), strict=True) if far < np.pi / 2]


# --- files -----------------------------------------------------------------------------------------


@functools.cache
def _hashes(clip: str) -> dict[str, str]:
    file = CLIPS / clip / "source.json"
    if not file.exists():
        raise Refused("no_data", f"{clip} is missing: uv run python -m real2sim.bench.fetch")
    source = json.loads(file.read_text())
    if source["sources"][0]["revision"] != REVISION:
        raise Refused("other_data", f"{clip} is not revision {REVISION} of the dataset")
    return {f["path"]: f["sha256"] for f in source["files"]}


def _read(clip: str, path: str) -> bytes:
    data = (CLIPS / clip / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != _hashes(clip)[path]:
        raise Refused("other_data", f"{clip}/{path} has changed since it was fetched")
    return data


def _trials(clip: str, folder: str) -> list[str]:
    """Paths of the recordings in the order of their numbers."""
    found = {int(m[1]): p for p in _hashes(clip) if (m := re.fullmatch(rf"{re.escape(folder)}/(\d+)\.json", p))}
    return [found[n] for n in sorted(found)]


# --- frames ----------------------------------------------------------------------------------------


def _label(body: str, assets: dict, material: str) -> str:
    """Parts are listed in the body's material or in the only one there is."""
    listed = assets[body]["material"]
    return f"{MADE_OF[material if material in listed else next(iter(listed))]} {body}"


def _of(value: list | dict, material: str) -> list[float]:
    return value[material] if isinstance(value, dict) else value


def _euler(degrees: list[float]) -> np.ndarray:
    """Turns about the fixed axes x, then y, then z."""
    quat = np.array([1.0, 0, 0, 0])
    for axis, angle in zip(np.eye(3), np.radians(degrees)):
        quat = geom.quat_mul(geom.rotvec_to_quat(axis * angle), quat)
    return quat


def _take(raw: dict, start: Take, coms: dict[str, np.ndarray], ground: float) -> Take:
    if raw["FPS"] != FPS or raw["translation unit"] != "mm":
        raise Refused("other_data", "expected 30 samples per second and millimetres")
    made = Take()
    for i in coms.keys() & raw.keys():  # what never moves was not always recorded
        table = {k: np.array(v, float) for k, v in raw[i].items()}
        quat = np.stack([table[k] for k in ("qw", "qx", "qy", "qz")], -1)
        quat = geom.quat_mul(quat / np.linalg.norm(quat, axis=1, keepdims=True), _order(quat[0], start.quat[i][0]))
        made.quat[i] = quat
        made.pos[i] = np.stack([table[k] for k in "xyz"], -1) / 1000 - [0, 0, ground] + geom.quat_to_mat(quat) @ coms[i]
    return made


@functools.cache
def _orders() -> np.ndarray:
    return geom.box_turns(np.ones(3))


def _order(marker: np.ndarray, body: np.ndarray) -> np.ndarray:
    """The order of axes that takes the frame of the markers nearest to where the body is known to be: the upright axis
    first, because a turntable starts anywhere, and then the others."""
    seen = geom.quat_to_mat(geom.quat_mul(marker, _orders()))
    axes = np.einsum("nij,ij->nj", seen, geom.quat_to_mat(body))  # cosines between equal axes
    return _orders()[(10 * axes[:, 2] + axes[:, 0] + axes[:, 1]).argmax()]


# --- shapes ----------------------------------------------------------------------------------------


def _asset(clip: str, body: str, role: str, meshes: Path) -> tuple[Asset, np.ndarray]:
    """The body, and its centre of mass in the frame of its OBJ file."""
    if body == "ball":  # its radius follows from mass and density
        mesh.write_obj(meshes / "ball.obj", mesh.sphere(0.03))
        volume, moments = 4 / 3 * np.pi * 0.03**3, [0.4 * 0.03**2] * 3
        return Asset(body, role, [Shape("sphere", [0.03])], "ball.obj", volume, moments, symmetry="sphere"), np.zeros(3)
    name = MESH.get(body, body)
    pieces = {}
    for piece in [f"{name}_{k}" for k in range(PIECES[body])] if body in PIECES else [name]:
        _read(clip, file := f"assets/obj/{piece}.obj")
        pieces[f"{piece}_hull.obj"] = mesh.hull(mesh.read_obj(CLIPS / clip / file).vertices)
    solids = [mesh.solid(m) for m in pieces.values()]
    volume = sum(v for v, _, _ in solids)
    com = sum(v * c for v, c, _ in solids) / volume
    com = np.where(np.abs(com) < 1e-6, 0, com)
    inertia = sum(v * (i + (d := c - com) @ d * np.eye(3) - np.outer(d, d)) for v, c, i in solids) / volume
    moments, axes = mesh.principal(inertia)
    pieces = {file: m.moved(-com) for file, m in pieces.items()}
    mesh.write_obj(meshes / f"{body}.obj", mesh.join(*pieces.values()))
    size = np.ptp(np.concatenate([m.vertices for m in pieces.values()]), axis=0).tolist()
    symmetry = "none"
    if body in ("cube", "board"):
        shapes, symmetry = [Shape("box", size)], "box"
    elif body == "plate":
        shapes, symmetry = [Shape("cylinder", [size[0] / 2, size[2]])], "axis_z"
    else:
        shapes = [Shape("convex", mesh=file) for file in pieces]
        for file, m in pieces.items():
            mesh.write_obj(meshes / file, m)
    return Asset(body, role, shapes, f"{body}.obj", volume, moments.tolist(), axes.tolist(), symmetry), com
