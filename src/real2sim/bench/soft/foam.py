"""GAUGE's foam block in front of the engines (Wang et al., arXiv 2608.05948; data MIT, `bench.fetch gauge-foam-*`).

A block of foam, 50 x 50 x 200 mm, glued to two plates. One plate stays, the other is moved by hand and recorded (compression,
stretching, shearing), or a cube is pushed into the middle of the lying block (bending). 28 or 14 markers on its surface are
recorded 30 times a second, 20 times for each of two foams. Young's modulus and Poisson's ratio are measured, nothing is fitted;
the drive of a run is the recorded one, so an engine is asked for the shape of the block, not for a force.

Two scores: millimetres between simulated and real markers, and the paper's own number, the areas of the triangles between
neighbouring markers, root mean square over time, over the same for a repetition. The paper's spreads follow from its files to
the last digit when a trial is compared with the mean of the other 19.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...contract import geom
from ..data import CLIPS, FPS
from ..score import rmse
from .scene import Array, Law, Rigid, Run, Scene, Soft, lumped, surface, tet_grid

SIDE, LENGTH = 0.050, 0.200  # m
ENGINES = ("Isaac Sim 6.0.0 (FEM)", "Genesis 1.2.0 (explicit MPM)", "Newton 1.3.0 (implicit MPM)")


@dataclass(frozen=True)
class Row:
    frames: int
    spread: float  # mm2: how far one trial is from the mean of the others
    published: tuple[float, float, float]  # of ENGINES, over the spread


# The paper's table 6, RMSE. For compression it has no line.
TABLE = {
    ("stretching", "soft"): Row(30, 8.72, (16.15, 10.05, 15.46)),
    ("stretching", "hard"): Row(30, 21.28, (11.29, 1.74, 10.75)),
    ("shearing", "soft"): Row(37, 5.60, (26.13, 15.26, 26.57)),
    ("shearing", "hard"): Row(38, 6.25, (38.57, 6.12, 36.67)),
    ("bending", "soft"): Row(35, 7.00, (10.71, 14.43, 10.37)),
    ("bending", "hard"): Row(33, 2.85, (58.39, 9.96, 55.78)),
}


@dataclass(frozen=True)
class Take:
    """One recording: markers (F, M, 3) in m, and the pose of whatever is moved, place (F, 3) and turn (F, 3, 3)."""

    markers: Array
    place: Array
    turn: Array


def folder(task: str) -> Path:
    return CLIPS / f"gauge-foam-{task}"


def recordings(task: str, material: str) -> list[Path]:
    """Their files, in order. None before `scripts/dev/fetch_clip.py gauge-foam-<task>` has brought them: the folder itself is always there."""
    files = (folder(task) / f"data/deformable/foam_{task}/json/{material}").glob("*.json")
    return sorted(files, key=lambda f: int(f.stem))


def takes(task: str, material: str) -> list[Take]:
    if not (files := recordings(task, material)):
        raise FileNotFoundError(f"no recordings in {folder(task)}: run scripts/dev/fetch_clip.py {folder(task).name}")
    return [_take(json.loads(f.read_text())) for f in files]


def _take(file: dict) -> Take:
    foam = file["foam"]
    markers = np.array([[foam[m][a] for a in "xyz"] for m in sorted(foam)]).transpose(2, 0, 1) / 1e3
    body = file.get("cube") or file["base"]
    quat = np.array([body[a] for a in ("qw", "qx", "qy", "qz")]).T
    return Take(markers, np.array([body[a] for a in "xyz"]).T / 1e3, geom.quat_to_mat(quat))


def mean(trials: list[Take], frames: int) -> Take:
    """The mean of all trials over the frames they share."""
    turn = np.mean([t.turn[:frames] for t in trials], 0)
    u, _, v = np.linalg.svd(turn)
    return Take(*(np.mean([getattr(t, k)[:frames] for t in trials], 0) for k in ("markers", "place")), u @ v)


def scene(
    task: str = "stretching", material: str = "soft", take: int | None = None, cells: int = 6, law: Law = "snh"
) -> Scene:
    """The block in one event; `take` counts from 0, None is the mean of all."""
    about = "compressing" if task == "compression" else task
    said = json.loads((folder(task) / f"metadata/deformable/foam_{about}.json").read_text())
    trials = takes(task, material)
    frames = min(len(t.markers) for t in trials)
    if (task, material) in TABLE:
        frames = min(frames, TABLE[task, material].frames)
    real = mean(trials, frames) if take is None else trials[take]
    lies = task == "bending"
    across, along = np.linspace(-SIDE / 2, SIDE / 2, cells + 1), np.linspace(-LENGTH / 2, LENGTH / 2, 4 * cells + 1)
    centre = np.array(said["tasks"]["default"]["translation"]["foam"])
    x, tets = tet_grid(across, *((along, across) if lies else (across, along)))
    foam = said["assets"]["foam"]["material"][material]
    ends = x[:, 1 if lies else 2]
    held, moved = np.abs(ends + LENGTH / 2) < 1e-9, np.abs(ends - LENGTH / 2) < 1e-9
    x = x + centre
    way = _way(real)
    soft = Soft(
        x,
        tets,
        lumped(x, tets, foam["density"]),
        held | moved if lies else held,
        foam["young"],
        foam["poisson"],
        0.002,
        law,
        radius=0.0005,
        led=None if lies else np.flatnonzero(moved),
        lead=None if lies else lambda t: way(t, x[moved]),
    )
    rigid = ()
    if lies:
        at = real.place[0]
        rigid = (
            Rigid(
                "cube", "box", tuple(at), (0.025, 0.025, 0.025), move="path", height=lambda t: _at(real.place[:, 2], t)
            ),
        )
    name = f"{task} {material} {'mean' if take is None else take}"
    return Scene(
        "foam",
        soft,
        rigid,
        duration=(len(real.markers) - 1) / FPS,
        frames=len(real.markers) - 1,
        friction=0.3 if lies else 0.0,
        note={
            "event": name,
            "task": task,
            "material": material,
            "take": take,
            "real": real,
            "x": x,
            "faces": surface(tets),
        },
    )


def _at(samples: Array, t: float) -> Array:
    """Straight between the samples."""
    k = min(max(t * FPS, 0.0), len(samples) - 1.0)
    low = min(int(k), len(samples) - 2)
    return samples[low] + (k - low) * (samples[low + 1] - samples[low])


def _way(real: Take) -> Callable[[float, Array], Array]:
    """Where points that are glued to the moved plate are at a time."""
    back = real.turn[0].T

    def where(t: float, points: Array) -> Array:
        return (points - real.place[0]) @ (_at(real.turn, t) @ back).T + _at(real.place, t)

    return where


def carried(scene: Scene, moved: Array) -> Array:
    """(S, M, 3): the markers on the simulated surface; each keeps its distance from the point it is stuck to."""
    x, faces, markers = scene.note["x"], scene.note["faces"], scene.note["real"].markers[0]
    a, b, c = (x[faces[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    size = (normal**2).sum(1)
    out = []
    for m in markers:
        w = (
            np.stack([(np.cross(c - b, m - b) * normal).sum(1), (np.cross(a - c, m - c) * normal).sum(1)], 1)
            / size[:, None]
        )
        w = np.column_stack([w, 1 - w.sum(1)])
        far = np.where(w.min(1) > -1e-6, np.abs(((m - a) * normal).sum(1)) / np.sqrt(size), np.inf)
        k = int(far.argmin())
        spot = w[k] @ x[faces[k]]
        out.append(np.einsum("k,skd->sd", w[k], moved[:, faces[k]]) + m - spot)
    return np.stack(out, 1)


def triangles(task: str) -> Array:
    """The paper's faces between neighbouring markers (found by reproducing its spreads)."""
    if task == "bending":
        upper, lower = list(range(7)), list(range(13, 6, -1))
        quads = [(upper[k], upper[k + 1], lower[k], lower[k + 1], 1) for k in range(6)]
    else:
        quads = [(4 * r + c, 4 * r + c + 1, 4 * r + c + 4, 4 * r + c + 5, c == 0) for r in range(6) for c in (0, 2)]
    return np.array([t for a, b, d, e, k in quads for t in (((a, b, d), (b, e, d)) if k else ((a, b, e), (a, e, d)))])


def areas(markers: Array, task: str) -> Array:
    """(..., F, faces) in mm2."""
    p = 1e3 * markers[..., triangles(task), :]
    return np.linalg.norm(np.cross(p[..., 1, :] - p[..., 0, :], p[..., 2, :] - p[..., 0, :]), axis=-1) / 2


def spread(trials: list[Take], task: str, frames: int) -> float:
    """The paper's baseline, mm2: one trial against the mean of the others, on average."""
    all_ = np.array([areas(t.markers[:frames], task) for t in trials])
    n = len(all_)
    return float(rmse(all_, all_.mean(0)).mean() * n / (n - 1))


def measure(scene: Scene, run: Run) -> dict:
    task, material, real = scene.note["task"], scene.note["material"], scene.note["real"]
    made = np.concatenate([scene.note["real"].markers[:1], carried(scene, run.x)])[: len(real.markers)]
    seen = real.markers[: len(made)]
    off = 1e3 * np.linalg.norm(made - seen, axis=-1)
    moved = 1e3 * np.linalg.norm(seen - seen[0], axis=-1)
    out = {
        "event": scene.note["event"],
        "off_mm": float(np.sqrt((off**2).mean())),
        "off_at_the_end_mm": float(np.sqrt((off[-1] ** 2).mean())),
        "moves_mm": float(np.sqrt((moved[-1] ** 2).mean())),
    }
    if scene.note["take"] is None and (task, material) in TABLE:
        row = TABLE[task, material]
        out["paper"] = float(rmse(areas(made, task), areas(seen, task)) / row.spread)
        out["published"] = row.published
    return out
