"""The cabin as the big run moves it: what the riders can touch, and the few stiff motions that carry it.

In a real crash the dashboard bends and its plastic flutters. The small run knows only stiff pieces, so each surface is shared out among as few of them
as explain the ways of its nodes: every node goes with the motion that suits it best, wherever it lies.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..contract import Course, Structure, geom

# What each piece is made of, by the names of the car's parts, and which side of the car it is on: -1 the right, +1 the left, 0 both
PIECES = {
    "seat right": (r"seat_cover.*", -1),
    "seat left": (r"seat_cover.*", 1),
    "rails right": (r"seatfront(side2?|glide|glideinner)R", -1),
    "rails left": (r"seatfront(slide2?|glide|gliderinner)", 1),
    "dashboard": (r"dash(main|uppermain|center|rim|knee|glovecpmt|compartment.*|compart.*|airbagframe)", 0),
    "wheel": (r"steeringcolm(wheel|airbagcover)", 0),
    "windscreen": (r"windshield", 0),
    "door right": (r"doorfronttrim.*", -1),
    "door left": (r"doorfronttrim.*", 1),
    "pillars": (r"[ab]pillar(upper)?trim(r|upper)?", 0),
    "floor": (r"floor(left1|Right|tunnel)|firewall|centerconsol.*", 0),
}
FRONT = -2.45  # m, own frame of the car: seats behind it are the rear ones
TOUCHED = [name for name in PIECES if not name.startswith("rails")]


COUNTS = (1, 2, 3, 4, 6, 8, 12, 16, 24)  # how many pieces are tried
STRAY = 0.02  # share of the nodes that may be farther off than was asked: loose flaps
LEAST = 8  # nodes, by which one can say how a piece turns


@dataclass
class Piece:
    """Something stiff. `turn` (K, 3, 3) and `way` (K, 3) carry it from its place at t = 0 to that at each time: x -> turn (x - centre) + centre + way."""

    name: str
    x: np.ndarray  # (N, 3) m, at t = 0
    centre: np.ndarray
    turn: np.ndarray
    way: np.ndarray
    off: np.ndarray  # (N,) m, how far each of the car's own nodes gets from where the piece has it
    rows: np.ndarray  # (N,) of the nodes of the car

    def at(self, k: int, x: np.ndarray) -> np.ndarray:
        return (x - self.centre) @ self.turn[k].T + self.centre + self.way[k]


@dataclass
class Surface:
    """What a rider can touch of one thing, and the pieces that carry it."""

    name: str
    x: np.ndarray  # (N, 3) m, at t = 0
    faces: np.ndarray  # (F, 4) rows of x, a triangle repeats its last corner
    of: np.ndarray  # (N,) the row of the piece in `pieces` that carries each corner
    pieces: list[Piece]

    @property
    def off(self) -> np.ndarray:
        """(N,) m, of every corner at its worst time."""
        return np.concatenate([piece.off for piece in self.pieces])


def stands(car: Structure, course: Course) -> np.ndarray:
    """(4, 4) from the own frame of the car to the world at the first touch, by the pieces of the cabin that are the stiffest. On its springs a car
    does not stand quite as in its own file."""
    its = np.unique(car.shells[np.concatenate([rows(car, name) for name in ("floor", "dashboard")])])
    x0, x = car.nodes[its].astype(np.float64), course.nodes(0.0, its).astype(np.float64)
    T = np.eye(4)
    T[:3, :3] = _turned(x0, x)
    T[:3, 3] = x.mean(0) - T[:3, :3] @ x0.mean(0)
    return T


def _turned(x0: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(..., 3, 3) the rotation that brings the one cloud (N, 3) nearest to each of the others (..., N, 3)."""
    u, _, vt = np.linalg.svd(np.swapaxes(x - x.mean(-2, keepdims=True), -1, -2) @ (x0 - x0.mean(0)))
    u[..., :, 2] *= np.sign(np.linalg.det(u @ vt))[..., None]
    return u @ vt


def rows(car: Structure, name: str) -> np.ndarray:
    """The shells that belong to a piece."""
    pattern, side = PIECES[name]
    fits = np.array([bool(re.fullmatch(pattern, part.name)) for part in car.parts])
    its = np.flatnonzero(fits[car.shell_part])
    middle = car.nodes[car.shells[its]].mean(1)
    keep = np.ones(len(its), bool) if side == 0 else middle[:, 1] * side > 0
    if name.startswith("seat"):
        keep &= middle[:, 0] > FRONT
    return its[keep]


def carried(car: Structure, course: Course, name: str, loose: float) -> Surface:
    """`loose`: m that nearly every node may be off its own way, if as many as `COUNTS` allows can do that."""
    used, number = np.unique(car.shells[rows(car, name)], return_inverse=True)
    x0 = course.nodes(0.0, used).astype(np.float64)
    of = np.zeros(len(used), int)
    if np.isfinite(loose):
        times = course.t[course.t >= 0]
        times = times[np.unique(np.linspace(0, len(times) - 1, 24).astype(int))]
        x = np.stack([course.nodes(t, used) for t in times]).astype(np.float64)
        some = slice(None, None, max(1, len(used) // 2000))  # enough to know the motions by
        of = _away(x0[some], x[:, some], _shared_out(x0[some], x[:, some], loose), x0, x).argmin(0)
    along = np.argsort(
        [x0[of == k].mean(0) @ [1.0, 0.1, 0.01] for k in range(of.max() + 1)]
    )  # from the back to the front
    of = np.argsort(along)[of]
    many = len(along)
    pieces = [_stiff(name if many == 1 else f"{name} {k + 1}", used[of == k], course) for k in range(many)]
    return Surface(name, x0, number.reshape(-1, 4), of, pieces)


def _shared_out(x0: np.ndarray, x: np.ndarray, loose: float) -> np.ndarray:
    """(N,) which of a few stiff motions carries each node, from its place at the start and (T, N, 3) those later on."""
    of = np.zeros(len(x0), int)
    away = _away(x0, x, of)
    for count in COUNTS[1:]:
        if np.quantile(away.min(0), 1 - STRAY) <= loose or len(x0) < count * LEAST:
            break
        while of.max() + 1 < count:  # what goes most like the node that is worst off begins a piece of its own
            worst = int(away.min(0).argmax())
            way = x - x0
            alike = np.argsort(np.linalg.norm(way - way[:, worst : worst + 1], axis=2).max(0))
            of = of.copy()
            of[alike[: max(LEAST, len(x0) // (3 * count))]] = of.max() + 1
            of, away = _settled(x0, x, of)
            if of.max() + 1 >= count or not np.ptp(of):
                break
            count -= 1  # a piece was given up: do not ask for it for ever
    return of


def _settled(x0: np.ndarray, x: np.ndarray, of: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every node with the motion that suits it best, until none changes any more; and (pieces, N) how far off each would be with each."""
    for _ in range(12):
        away = _away(x0, x, of)
        best = away.argmin(0)
        enough = np.flatnonzero(np.bincount(best, minlength=len(away)) >= LEAST)
        away = away[enough]
        best = away.argmin(0)
        if np.array_equal(best, of):
            break
        of = best
    return of, _away(x0, x, of)


def _away(
    x0: np.ndarray, x: np.ndarray, of: np.ndarray, all0: np.ndarray | None = None, all_: np.ndarray | None = None
) -> np.ndarray:
    """(pieces, N) m, how far every node is at its worst time from where each piece would have it; or every one of others, which the motions were
    not taken from."""
    all0, all_, made = x0 if all0 is None else all0, x if all_ is None else all_, []
    for k in range(of.max() + 1):
        its, centre = of == k, x0[of == k].mean(0)
        there = (all0 - centre) @ np.swapaxes(_turned(x0[its], x[:, its]), 1, 2) + x[:, its].mean(1)[:, None]
        made.append(np.sqrt(((there - all_) ** 2).sum(2).max(0)))
    return np.stack(made)


def _stiff(name: str, used: np.ndarray, course: Course) -> Piece:
    """The piece that goes with these nodes of the car, at all times of the course."""
    x0 = course.nodes(0.0, used).astype(np.float64)
    centre = x0.mean(0)
    turn, way, off = [], [], np.zeros(len(used))
    for t in course.t:
        x = course.nodes(t, used).astype(np.float64)
        middle, R = x.mean(0), _turned(x0, x)
        turn.append(R)
        way.append(middle - centre)
        off = np.maximum(off, np.linalg.norm((x0 - centre) @ R.T + middle - x, axis=1))
    return Piece(name, x0, centre, np.stack(turn), np.stack(way), off, used)


def spin(piece: Piece, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Times between the pictures of the course and there (K-1, 3) the angular velocity in the room, rad/s."""
    steps = np.einsum("kij,klj->kil", piece.turn[1:], piece.turn[:-1])
    q = geom.mat_to_quat(steps)
    size = 2 * np.arctan2(np.linalg.norm(q[:, 1:], axis=1), q[:, 0])
    axis = q[:, 1:] / np.maximum(np.linalg.norm(q[:, 1:], axis=1, keepdims=True), 1e-12)
    return (t[1:] + t[:-1]) / 2, axis * (size / np.diff(t))[:, None]
