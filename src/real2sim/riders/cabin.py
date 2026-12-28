"""The cabin as the big run moves it, cut into a few stiff pieces: what the riders can touch, and where it goes."""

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


@dataclass
class Piece:
    """Something stiff. `turn` (K, 3, 3) and `way` (K, 3) carry it from its place at t = 0 to that at each time: x -> turn (x - centre) + centre + way."""

    name: str
    x: np.ndarray  # (N, 3) m, at t = 0
    faces: np.ndarray  # (F, 4) rows of x, a triangle repeats its last corner
    centre: np.ndarray
    turn: np.ndarray
    way: np.ndarray
    off: np.ndarray  # (K,) m, how far the farthest of the car's own nodes is from where the piece has it
    rows: np.ndarray  # (N,) of the nodes of the car

    def at(self, k: int, x: np.ndarray) -> np.ndarray:
        return (x - self.centre) @ self.turn[k].T + self.centre + self.way[k]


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
    """(3, 3) the rotation that brings the one cloud nearest to the other."""
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (x0 - x0.mean(0)))
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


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


def cut(car: Structure, course: Course, names: list[str], loose: float, most: int = 6) -> list[Piece]:
    """Every piece, cut in two until no node is farther than `loose` m from where the stiff piece has it, or `most` parts are reached."""
    made = []
    for name in names:
        done, waiting = [], [_stiff(name, car.shells[rows(car, name)], course)]
        while waiting:
            piece = waiting.pop()
            halves = _halved(piece, course) if piece.off.max() > loose and len(waiting) + len(done) + 2 <= most else []
            waiting += halves
            if not halves:
                done.append(piece)
        if len(done) > 1:
            done.sort(key=lambda p: tuple(p.centre))
            for k, piece in enumerate(done, 1):
                piece.name = f"{name} {k}"
        made += done
    return made


def _halved(piece: Piece, course: Course) -> list[Piece]:
    """Across the axis that leaves the two halves nearest to the real nodes."""
    middle, tried = piece.x[piece.faces].mean(1), []
    for axis in range(3):
        low = middle[:, axis] < np.median(middle[:, axis])
        if min(low.sum(), (~low).sum()) >= 8:
            tried.append([_stiff(piece.name, piece.rows[piece.faces[its]], course) for its in (low, ~low)])
    return min(tried, key=lambda pair: max(p.off.max() for p in pair), default=[])


def _stiff(name: str, faces: np.ndarray, course: Course) -> Piece:
    used, number = np.unique(faces, return_inverse=True)
    x0 = course.nodes(0.0, used).astype(np.float64)
    centre = x0.mean(0)
    turn, way, off = [], [], []
    for t in course.t:
        x = course.nodes(t, used).astype(np.float64)
        middle, R = x.mean(0), _turned(x0, x)
        turn.append(R)
        way.append(middle - centre)
        off.append(np.linalg.norm((x0 - centre) @ R.T + middle - x, axis=1).max())
    return Piece(name, x0, number.reshape(-1, 4), centre, np.stack(turn), np.stack(way), np.array(off), used)


def spin(piece: Piece, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Times between the pictures of the course and there (K-1, 3) the angular velocity in the room, rad/s."""
    steps = np.einsum("kij,klj->kil", piece.turn[1:], piece.turn[:-1])
    q = geom.mat_to_quat(steps)
    size = 2 * np.arctan2(np.linalg.norm(q[:, 1:], axis=1), q[:, 0])
    axis = q[:, 1:] / np.maximum(np.linalg.norm(q[:, 1:], axis=1, keepdims=True), 1e-12)
    return (t[1:] + t[:-1]) / 2, axis * (size / np.diff(t))[:, None]
