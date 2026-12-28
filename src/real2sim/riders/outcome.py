"""From the nodes of the small run back to the riders that one sees: a `Structure` in the own frame of the car, and its `Course` in the world.

Up to the first touch they sit still and go with the car. From there on everything is where the engine took it, but for two things that the run
leaves out because they only matter to the eye: the shirt gives way under a belt that presses into the chest, and a folded bag, which lies in front
of its lid in the run, is kept behind it until its gas comes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Course, Impact, Structure, geom
from . import seen
from .compose import Composed
from .crew import Member, Wheel
from .seen import Bodies

HIDDEN, DEPTH, OPENS = 0.15, 0.070, 0.003  # its size behind the lid, m that it lies below it, s in which it comes out
UNDER, SIDE, REACH = (
    0.004,
    0.8,
    0.075,
)  # m from the belt to the shirt below it, slope of the shirt beside it, m that this goes
CELL = 0.009  # m, what lies under a belt is no farther than this from one of its corners
CLOTHES = {"shirt": ("shoulder", "lap"), "shorts": ("lap",)}  # what gives way under which belt


@dataclass
class Went:
    """What the engine wrote: row k - 1 of `x[i]` is node k at the time `t[i]`, in the frame of the deck."""

    t: np.ndarray  # (M,) s after the touch, beginning with 0
    x: np.ndarray  # (M, N, 3) m

    def at(self, t: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2))
        share = float(np.clip((t - self.t[i]) / (self.t[i + 1] - self.t[i]), 0, 1))
        return self.x[i] + share * (self.x[i + 1].astype(np.float64) - self.x[i])


def outcome(
    members: list[Member], wheel: Wheel, made: Composed, went: Went, impact: Impact, course: Course, source: dict
) -> tuple[Structure, Course, dict[str, tuple[float, float, float]]]:
    """The riders, how they went at the times of the `course` of their car, and part -> its colour."""
    parts = seen.parts(members, wheel)
    zero = int(np.argmin(np.abs(course.t)))
    clock = course.t[course.t <= went.t[-1] + 5e-4]
    rest = _shown(parts, members, made, went, 0.0, zero)
    own = [geom.transform(geom.invert(made.turn), x) for x in rest]
    start = np.concatenate(own)
    first = riding(start, impact, float(clock[0]))
    move = np.empty((len(clock), len(start), 3), np.int16)
    for k, t in enumerate(clock):
        if t <= 0:
            x = riding(start, impact, float(t))
        else:
            x = np.concatenate(_shown(parts, members, made, went, float(t), k)) + impact.T_world_car[:3, 3]
        move[k] = Course.way(x, first)
    structure = seen.structure(parts, own, source)
    cells = len(structure.shells)
    return (
        structure,
        Course(
            t=clock,
            x0=first.astype(np.float32),
            move=move,
            strain=np.zeros((1, cells), np.uint8),
            t_strain=np.zeros(1),
            gone=np.full(cells, np.inf, np.float32),
        ),
        seen.colors(parts),
    )


def riding(x: np.ndarray, impact: Impact, t: float) -> np.ndarray:
    """Places in the own frame of the car, up to the first touch, in the world."""
    if t > 0:
        raise ValueError("after the touch the engine says where things are")
    return geom.transform(impact.T_world_car, x) + impact.speed.value * t * impact.ahead()


def _shown(parts: list, members: list[Member], made: Composed, went: Went, t: float, row: int) -> list[np.ndarray]:
    """Every part in the frame of the deck; `row` is that of `t` in the course of the car."""
    x, cloth, now = went.at(t), {}, {}
    for m in members:
        now[m.name] = bodies(x, made.handles.axes[m.name])
        shoulder, lap = (made.handles.cloth[f"belt {m.name} {belt}"] - 1 for belt in ("shoulder", "lap"))
        pillar = made.carried("pillars", m.shoulder[0], row) @ geom.invert(made.turn)
        ring = geom.transform(made.turn, m.shoulder[0])
        cloth[f"belt {m.name} shoulder"] = to_the_ring(x[shoulder], went.x[0][shoulder], ring, pillar)
        cloth[f"belt {m.name} lap"] = x[lap]
        lid = made.carried(m.bag_piece, m.bag_place[:3, 3], row) @ m.bag_place
        cloth[f"bag {m.name}"] = behind(x[made.handles.cloth[f"bag {m.name}"] - 1], lid, t, made.gas)
    cabin = {p.piece: made.carried(p.piece, p.x[0], row) for p in parts if isinstance(p, seen.Fixed)}
    start, shown = {m.name: m.at for m in members}, []
    for part in parts:
        who, _, what = part.name.partition(" ")
        its = seen.placed(part, start.get(who), now.get(who), cloth, cabin)
        if what in CLOTHES:
            its = tucked(its, part.faces, np.concatenate([cloth[f"belt {who} {belt}"] for belt in CLOTHES[what]]))
        shown.append(its)
    return shown


def bodies(x: np.ndarray, axes: dict[str, np.ndarray]) -> Bodies:
    """Each body from its three nodes: its middle, one ahead and one to its left."""
    made = {}
    for name, nodes in axes.items():
        middle, ahead, left = x[nodes - 1].astype(np.float64)
        u = ahead - middle
        u /= np.linalg.norm(u)
        v = left - middle - ((left - middle) @ u) * u
        v /= np.linalg.norm(v)
        made[name] = np.stack([u, v, np.cross(u, v)], 1), middle
    return made


def behind(x: np.ndarray, lid: np.ndarray, t: float, gas: float) -> np.ndarray:
    """Corners of a bag: small and below its lid until the gas comes, then out within milliseconds. `lid`: (4, 4), +z out of it."""
    if t >= gas + OPENS:
        return x
    out = float(np.clip((t - gas) / OPENS, 0, 1))
    here = geom.transform(geom.invert(lid), x)
    return geom.transform(lid, (HIDDEN + (1 - HIDDEN) * out) * here - np.array([0, 0, DEPTH * (1 - out)]))


def to_the_ring(band: np.ndarray, first: np.ndarray, ring: np.ndarray, gone: np.ndarray) -> np.ndarray:
    """Corners of a shoulder belt with one more row at the ring on the pillar: in the run the piece from there on is a spring that lets out belt.
    `first`: its corners at the touch, `ring`: the place of the ring then, `gone`: (4, 4) where the pillar has taken it."""
    return np.concatenate([geom.transform(gone, ring + first[:5] - first[:5].mean(0)), band])


def tucked(x: np.ndarray, faces: np.ndarray, belt: np.ndarray) -> np.ndarray:
    """Corners of a shirt, `faces` with their front outwards. Where a belt lies deeper than the shirt this gives way along its own normal, down to
    just below the belt and in a slope beside it. `belt`: corners."""
    from scipy.spatial import cKDTree

    near = np.flatnonzero(cKDTree(belt).query(x, distance_upper_bound=2 * REACH)[0] < np.inf)
    if not len(near):
        return x
    out = _normals(x, faces)[near]
    many = min(48, len(belt))
    far, its = cKDTree(belt).query(x[near], many)
    way = x[near, None] - belt[its]
    height = (way * out[:, None]).sum(2)
    beside = np.sqrt(np.maximum(far**2 - height**2, 0))
    down = np.where(np.abs(height) < REACH, height + UNDER - SIDE * np.maximum(beside - CELL, 0), 0).max(1)
    made = x.copy()
    made[near] -= np.maximum(down, 0)[:, None] * out
    return made


def _normals(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    across = np.cross(x[faces[:, 2]] - x[faces[:, 0]], x[faces[:, 3]] - x[faces[:, 1]])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(across[:, k], 4), len(x)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
