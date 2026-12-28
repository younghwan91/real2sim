"""The car after the crash, as somebody with a tape measure finds it: how much shorter it is, and how far the wheels have come nearer."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...contract import Course, Structure
from .places import rigid
from .rules import Rules

BESIDE = 0.02  # m to either side of the place where the tape is held
ANY = (-np.inf, np.inf)  # m, of height
ACROSS = 6  # points along each edge of an element, so that elements wider than the tape count too
STIFF = (
    "roof",
    "sidepanel",
    "sidepanelr",
    "doorrearouter",
    "doorrearouterr",
)  # sheets of the cabin, which keeps its shape


def compare(car: Structure, course: Course, rules: Rules) -> dict[str, float | None]:
    """The numbers of `[[crash]]` and what is told beside them, at the end of the course, in the frame of the cabin. None where nothing of the car is
    left at a place."""
    end = float(course.t[-1])
    before, after = car.nodes.astype(float), _own(car, course, end)
    faces, _ = (
        car.faces()
    )  # what lies behind the bumper is not seen before, and is what the tape meets when the bumper is gone
    left = faces[_holds(car, course, end, faces)]

    def shorter(y: float, z: tuple[float, float] = ANY) -> float | None:
        lengths = _length(before, faces, y, z), _length(after, left, y, z)
        return None if None in lengths else lengths[0] - lengths[1]

    six, most = [shorter(y, rules.six_z_m) for y in rules.six_y_m], shorter(0.0)
    out = {f"c{n}_mm": x and x * 1e3 for n, x in enumerate(six, 1)}
    if rules.six_m:
        out["six_rms_mm"] = None if None in six else float(np.sqrt(np.mean((np.array(six) - rules.six_m) ** 2))) * 1e3
    out |= {"most_mm": most and most * 1e3, "most_off_mm": None if most is None else abs(most - rules.most_m) * 1e3}
    return out | _wheelbase(car, before, after)


def nearer(car: Structure, course: Course, part: str, heights: Sequence[tuple[float, float]]) -> list[float | None]:
    """m: by how much the front edge of a sheet has come nearer to the car's rear when the course ends, at the foremost node between each pair of heights.
    None where there is none, or where it has torn off. The frame is held by the rear half of the cabin, which a crash into its front leaves as it was."""
    end, before = float(course.t[-1]), car.nodes.astype(float)
    back = before[:, 0] - _own(car, course, end, behind=float(np.median(before[:, 0])))[:, 0]
    middle = np.flatnonzero(np.abs(before[:, 1]) < BESIDE)
    back -= back[middle[before[middle, 0].argmin()]]
    faces, _ = car.faces(car.rows(part))
    its, left = np.unique(faces), np.unique(faces[_holds(car, course, end, faces)])
    out: list[float | None] = []
    for low, high in heights:
        there = its[(before[its, 2] >= low) & (before[its, 2] <= high)]
        foremost = there[before[there, 0].argmax()] if len(there) else None
        out.append(float(back[foremost]) if foremost in left else None)
    return out


def _own(car: Structure, course: Course, t: float, behind: float = np.inf) -> np.ndarray:
    """(N, 3) m: the nodes at that time in the car's own frame, held by the sheets of its cabin, or by what of them lies `behind` a place along the car."""
    x = course.nodes(t).astype(float)
    its = car.nodes_of([row for row, part in enumerate(car.parts) if part.name.lower() in STIFF])
    its = its[car.nodes[its, 0] < behind]
    R, middle = rigid(car.nodes[its].astype(float), x[None, its])
    return (x - middle[0]) @ R[0] + car.nodes[its].astype(float).mean(0)


def _holds(car: Structure, course: Course, t: float, faces: np.ndarray) -> np.ndarray:
    """(M,) bool: a node of the face still belongs to an element that has not torn off."""
    held = np.zeros(len(car.nodes), bool)
    held[car.shells[course.gone > t]] = True
    held[car.solids] = True
    return held[faces].all(1)


def _length(x: np.ndarray, faces: np.ndarray, y: float, z: tuple[float, float]) -> float | None:
    """m from the rearmost point of the car, at its middle, to its foremost one beside `y` and between these heights."""
    rear, front = _points(x, faces, 0.0, ANY), _points(x, faces, y, z)
    return float(front[:, 0].max() - rear[:, 0].min()) if len(rear) and len(front) else None


def _points(x: np.ndarray, faces: np.ndarray, y: float, z: tuple[float, float]) -> np.ndarray:
    """(P, 3) places on the edges and diagonals of the faces within the reach of the tape."""
    near = faces[(x[faces, 1].min(1) < y + BESIDE) & (x[faces, 1].max(1) > y - BESIDE)]
    corners, share = x[near], np.linspace(0, 1, ACROSS)[:, None]
    lines = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]
    points = np.concatenate(
        [corners[:, a, None] * (1 - share) + corners[:, b, None] * share for a, b in lines]
    ).reshape(-1, 3)
    return points[(np.abs(points[:, 1] - y) <= BESIDE) & (points[:, 2] >= z[0]) & (points[:, 2] <= z[1])]


def _wheelbase(car: Structure, before: np.ndarray, after: np.ndarray) -> dict[str, float | None]:
    """How much nearer the front hub has come to the rear one, on either side. None where the car has no two wheels."""
    hubs = [car.nodes_of(axle.parts) for axle in car.axles]
    out: dict[str, float | None] = {}
    for side, sign in (("left", 1), ("right", -1)):
        its = [wheel for nodes in hubs if len(wheel := nodes[sign * car.nodes[nodes, 1] > 0])]
        apart = [x[its[0], 0].mean() - x[its[1], 0].mean() for x in (before, after)] if len(its) == 2 else None
        out[f"wheelbase_{side}_mm"] = apart and float(apart[0] - apart[1]) * 1e3
    return out
