"""From the nodes of the small run back to the riders that one sees: a `Structure` in the own frame of the car, and its `Course` in the world.

Up to the first touch they sit still and go with the car. From there on everything is where the engine took it, but for two things that the run
leaves out because they only matter to the eye: the shirt gives way under a belt that presses into the chest, and a folded bag, which lies in front
of its lid in the run, is kept behind it until its gas comes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Course, Impact, Refused, geom
from . import seen
from .belt import Strip
from .compose import Composed
from .crew import Member
from .model import TAPE_CELLS
from .seen import SENSED, Bodies, Fixed, Ribbon, Seen

HIDDEN, DEPTH, OPENS = 0.15, 0.070, 0.003  # its size behind the lid, m that it lies below it, s in which it comes out
UNDER, SIDE, REACH = 0.004, 0.8, 0.075  # m from belt to shirt, slope of the shirt beside the belt, m that this goes
TORN = 2.5  # times its length that an edge of the cloth never reaches by a force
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


def at_rest(parts: list[Seen], members: list[Member], folded: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Every part in the own frame of the car, before anything touches it, and at last the places of the sensors. `folded`: per member the corners
    of the bag in its own frame, as they come out of the press."""
    here, cloth = np.eye(4), {}
    for m in members:
        cloth[f"belt {m.name} shoulder"] = to_the_ring(m.shoulder.x, m.shoulder, here)
        cloth[f"belt {m.name} lap"] = m.lap.x
        for number, corner in enumerate(m.ends(), 1):
            cloth[f"tape {m.name} {number}"] = np.linspace(m.roof, m.shoulder.x[corner], TAPE_CELLS + 1)
        cloth[f"bag {m.name}"] = behind(geom.transform(m.bag_place, folded[m.name]), m.bag_place, 0.0, 1.0)
    cabin = {part.piece: here for part in parts if isinstance(part, Fixed)}
    return _drawn(parts, members, {m.name: m.at for m in members}, cloth, cabin)


def outcome(
    parts: list[Seen], rest: np.ndarray, members: list[Member], made: Composed, went: Went, impact: Impact, course: Course,
    most: float,
) -> Course:  # fmt: skip
    """How everything went that one sees, at the times of the `course` of their car. Its rows are those of `rest`: all nodes of the riders'
    `Structure`, in the own frame of the car. `most`: share by which a tape is longer when it tears."""
    velocity = impact.speed.value * impact.ahead()
    clock = course.t[course.t <= went.t[-1] + 5e-4]
    first = riding(rest, made.stands, velocity, float(clock[0]))
    move = np.empty((len(clock), len(rest), 3), np.int16)
    for k, t in enumerate(clock):
        if t <= 0:
            x = riding(rest, made.stands, velocity, float(t))
        else:
            x = np.concatenate(_shown(parts, members, made, went, float(t), k)) + made.stands[:3, 3]
        move[k] = Course.way(x, first)
    gone = np.concatenate([_gone(part, made.handles.cloth, went, most) for part in parts])
    return Course(
        t=clock, x0=first.astype(np.float32), move=move, strain=np.zeros((1, len(gone)), np.uint8), t_strain=np.zeros(1), gone=gone,
    )  # fmt: skip


def _gone(part: Seen, nodes: dict[str, np.ndarray], went: Went, most: float) -> np.ndarray:
    """(F,) float32, s: only tape tears."""
    if isinstance(part, Ribbon):
        return tears(went.t, went.x[:, nodes[part.cloth] - 1], most).astype(np.float32)
    return np.full(len(part.faces), np.inf, np.float32)


def riding(x: np.ndarray, stands: np.ndarray, velocity: np.ndarray, t: float) -> np.ndarray:
    """Places in the own frame of the car, up to the first touch, in the world. `stands`: (4, 4) the car at the touch."""
    if t > 0:
        raise ValueError("after the touch the engine says where things are")
    return geom.transform(stands, x) + velocity * t


def _shown(
    parts: list[Seen], members: list[Member], made: Composed, went: Went, t: float, row: int
) -> list[np.ndarray]:
    """Every part in the frame of the deck; `row` is that of `t` in the course of the car."""
    x, cloth = went.at(t), {}
    now = {m.name: bodies(x, made.handles.axes[m.name]) for m in members}
    take = lambda name: x[made.handles.cloth[name] - 1]
    for m in members:
        shoulder, lap, bag = f"belt {m.name} shoulder", f"belt {m.name} lap", f"bag {m.name}"
        cloth[shoulder] = to_the_ring(take(shoulder), m.shoulder, made.carried("pillars", m.shoulder.line[0], row))
        cloth |= {name: take(name) for name in (lap, f"tape {m.name} 1", f"tape {m.name} 2")}
        whole, _ = mended(take(bag), m.bag.faces, m.bag.x)
        cloth[bag] = behind(whole, made.carried(m.bag_piece, m.bag_place[:3, 3], row) @ m.bag_place, t, made.gas)
    cabin = {part.piece: made.carried(part.piece, part.x[0], row) for part in parts if isinstance(part, Fixed)}
    return _drawn(parts, members, now, cloth, cabin)


def _drawn(
    parts: list[Seen], members: list[Member], now: dict[str, Bodies], cloth: dict[str, np.ndarray],
    cabin: dict[str, np.ndarray],
) -> list[np.ndarray]:  # fmt: skip
    start, drawn = {m.name: m.at for m in members}, []
    for part in parts:
        who, _, what = part.name.partition(" ")
        its = seen.placed(part, start.get(who), now.get(who), cloth, cabin)
        if what in CLOTHES:
            belts = np.concatenate([cloth[f"belt {who} {belt}"] for belt in CLOTHES[what]])
            its = tucked(its, part.faces, belts, np.stack([now[who][body][1] for body in ("chest", "pelvis")]))
        drawn.append(its)
    return [*drawn, np.stack([now[m.name][body][1] for m in members for body in SENSED])]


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


def tears(t: np.ndarray, way: np.ndarray, most: float) -> np.ndarray:
    """(N-1,) s, when each piece of a tape was first longer by more than its share `most`; inf: it held. `way`: (M, N, 3) its nodes over time."""
    long = np.linalg.norm(np.diff(way, axis=1), axis=2)
    torn = long > (1 + most) * long[0]
    return np.where(torn.any(0), t[torn.argmax(0)], np.inf)


def mended(x: np.ndarray, faces: np.ndarray, sewn: np.ndarray) -> tuple[np.ndarray, int]:
    """Corners of a bag, those that the engine has lost put back among their neighbours, and how many. It adds up the strain of the cloth step by
    step: a triangle that was once crushed to nothing lets itself be pulled long without a force ever after, and a corner between such ones flies
    out of the cloth. `sewn`: (V, 3) the bag as it was cut."""
    sides = np.unique(
        np.sort(np.concatenate([faces[:, [k, (k + 1) % faces.shape[1]]] for k in range(faces.shape[1])]), 1), axis=0
    )
    a, b = sides[sides[:, 0] != sides[:, 1]].T
    long = np.linalg.norm(x[a] - x[b], axis=1) > TORN * np.linalg.norm(sewn[a] - sewn[b], axis=1)
    many = np.bincount(np.r_[a, b], minlength=len(x))
    lost = np.bincount(np.r_[a[long], b[long]], minlength=len(x)) > many / 2
    if not lost.any():
        return x, 0
    count, x = int(lost.sum()), x.copy()
    while lost.any():  # from the border inwards
        ends, others = np.r_[a, b], np.r_[b, a]
        good = lost[ends] & ~lost[others]
        near = np.bincount(ends[good], minlength=len(x))
        now = near > 0
        if not now.any():
            break
        for k in range(3):
            x[now, k] = np.bincount(ends[good], x[others[good], k], len(x))[now] / near[now]
        lost &= ~now
    return x, count


def lost(members: list[Member], cloth: dict[str, np.ndarray], went: Went) -> dict[str, int]:
    """Per rider the most corners of the bag that `mended` had to put back at one time. Refuses a bag that lost more than a few."""
    made = {}
    for m in members:
        way = went.x[:, cloth[f"bag {m.name}"] - 1]
        made[m.name] = max(mended(x.astype(np.float64), m.bag.faces, m.bag.x)[1] for x in way[::4])
        if made[m.name] > 0.005 * way.shape[1]:
            raise Refused(
                "torn_bag", f"the engine lost {made[m.name]} of {way.shape[1]} corners of the bag of the {m.name}"
            )
    return made


def to_the_ring(cloth: np.ndarray, before: Strip, pillar: np.ndarray) -> np.ndarray:
    """Corners of a shoulder belt with one more row at the ring on the pillar: in the run the piece from there on is a spring that lets out belt.
    `before`: the belt in the own frame of the car, `pillar`: (4, 4) from there to where the pillar has gone."""
    end = before.x[:5]
    return np.concatenate([geom.transform(pillar, before.line[0] + end - end.mean(0)), cloth])


def tucked(x: np.ndarray, faces: np.ndarray, belt: np.ndarray, spine: np.ndarray) -> np.ndarray:
    """Corners of a shirt, `faces` with their front outwards. Where a belt lies deeper than the shirt this gives way along its own normal, down to
    just below the belt and in a slope beside it. `belt`: corners; `spine`: (2, 3) both ends of the axis of the body, by which it is known where
    outside is: cloth that faces elsewhere, as between the legs, stays."""
    from scipy.spatial import cKDTree

    tree = cKDTree(belt)
    near = np.flatnonzero(tree.query(x, distance_upper_bound=2 * REACH)[0] < np.inf)
    if not len(near):
        return x
    out = _normals(x, faces)[near]
    far, its = tree.query(x[near], min(48, len(belt)))
    height = ((x[near, None] - belt[its]) * out[:, None]).sum(2)
    beside = np.sqrt(np.maximum(far**2 - height**2, 0))
    down = np.where(np.abs(height) < REACH, height + UNDER - SIDE * np.maximum(beside - CELL, 0), 0).max(1)
    along = spine[1] - spine[0]
    share = np.clip((x[near] - spine[0]) @ along / (along @ along), 0, 1)
    away = x[near] - spine[0] - share[:, None] * along
    faces_out = (out * away).sum(1) / np.maximum(np.linalg.norm(away, axis=1), 1e-9)
    made = x.copy()
    made[near] -= (np.maximum(down, 0) * np.clip(2.5 * faces_out - 0.5, 0, 1))[:, None] * out
    return made


def _normals(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    across = np.cross(x[faces[:, 2]] - x[faces[:, 0]], x[faces[:, 3]] - x[faces[:, 1]])
    out = np.stack([np.bincount(faces.ravel(), np.repeat(across[:, k], 4), len(x)) for k in range(3)], 1)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
