"""An airbag of cloth: how it is cut and sewn, and how it lies folded before the gas comes.

It is folded as K. Miura folds a map: in zigzags both ways at once, which leaves every piece of the cloth as large as it was cut. No thread is
stretched or pressed at the start, so the engine may take long steps, and the bag comes out as folded cloth does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def disc(radius: float, step: float) -> tuple[np.ndarray, np.ndarray, int]:
    """(V, 2) and (F, 3) counterclockwise, almost equilateral: ring k has 6 k corners. The last number of corners is that of the rim."""
    rings = max(1, round(radius / step))
    corners, faces = [np.zeros((1, 2))], []
    first = [0]
    for k in range(1, rings + 1):
        turn = 2 * np.pi * np.arange(6 * k) / (6 * k)
        first.append(first[-1] + (6 * (k - 1) if k > 1 else 1))
        corners.append(radius * k / rings * np.stack([np.cos(turn), np.sin(turn)], 1))
        for side in range(6):
            for j in range(k):
                out = first[k] + (side * k + j) % (6 * k), first[k] + (side * k + j + 1) % (6 * k)
                within = [first[k - 1] + (side * (k - 1) + j + e) % max(1, 6 * (k - 1)) for e in (0, 1)]
                faces.append([within[0], *out])
                if j < k - 1:
                    faces.append([within[0], out[1], within[1]])
    return np.concatenate(corners), np.array(faces), 6 * rings


def cushion(radius: float, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two discs sewn together at their rims, flat in the plane z = 0: corners (V, 3), faces (F, 3) with their front outwards, and (F,) 0 for
    the disc that faces +z, 1 for the one behind it. Corners of the second begin after those of the first and leave out the rim."""
    x, faces, rim = disc(radius, step)
    count = len(x)
    behind = np.r_[count + np.arange(count - rim), np.arange(count - rim, count)]
    both = np.concatenate([x, x[: count - rim]])
    back = behind[faces][:, ::-1]
    return np.c_[both, np.zeros(len(both))], np.concatenate([faces, back]), np.repeat([0, 1], len(faces))


@dataclass(frozen=True)
class Sewn:
    """A bag as it was cut and sewn, blown up by nothing: its own frame has the origin in the middle of its mouth, +z out of the car's opening."""

    x: np.ndarray  # (V, 3) m
    faces: np.ndarray  # (F, 3), their front outwards
    panel: np.ndarray  # (F,) which piece of cloth
    mouth: np.ndarray  # corners that the car holds
    box: tuple[tuple[float, float], ...]  # m, low and high along x, y and z: into which it is pressed
    neck: float = 1.0  # how much narrower than the cloth the opening is, along y
    strings: np.ndarray | None = None  # (S, 2) corners between which a strap inside holds front and back together
    strap: float = 0.0  # m, its length


def driver_bag(litres: float, step: float) -> Sewn:
    """Two discs. The one behind is held around the inflator; straps from there to a ring on the front keep it flat."""
    radius = flat_radius(litres)
    x, faces, panel = cushion(radius, step)
    out = np.hypot(x[:, 0], x[:, 1])
    front = np.arange(len(x)) < len(disc(radius, step)[0])
    x[:, 2] = np.where(front, 0.004, 0.001)
    ring, foot = (
        np.flatnonzero(near)
        for near in (front & (np.abs(out - 0.13) < step / 2), ~front & (np.abs(out - 0.055) < step / 2))
    )
    turn = lambda k: np.arctan2(x[k, 1], x[k, 0])
    nearest = foot[np.argmin(np.abs(np.angle(np.exp(1j * (turn(ring)[:, None] - turn(foot)[None])))), 1)]
    box = ((-0.115, 0.115), (-0.095, 0.095), (0.0, 0.055))
    return Sewn(x, faces, panel, np.flatnonzero(~front & (out < 0.056)), box, 1.0, np.c_[nearest, ring], 0.31)


def passenger_bag(width: float, step: float) -> Sewn:
    x, faces, panel = pillow(SIDE, MOUTH, width, step)
    return Sewn(x, faces, panel, np.unique(faces[panel == 3]), ((-0.076, 0.25), (-0.15, 0.15), (0.0, 0.085)), 0.70)


def area(x: np.ndarray, faces: np.ndarray) -> float:
    return float(
        np.linalg.norm(np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]]), axis=1).sum() / 2
    )


def volume(x: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (x[faces[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def stretch(x: np.ndarray, faces: np.ndarray, true: np.ndarray) -> np.ndarray:
    """(F,) how much longer the most stretched fibre of each face is than in the true shape."""

    def edges(p: np.ndarray) -> np.ndarray:
        return np.stack([p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]], 2)

    now, then = edges(x), edges(true)
    metric, unloaded = np.einsum("fki,fkj->fij", now, now), np.einsum("fki,fkj->fij", then, then)
    return np.sqrt(np.linalg.eigvals(np.linalg.solve(unloaded, metric)).real.max(1))


def flat_radius(litres: float) -> float:
    """Of two discs that hold so much when they are blown up: 1.2186 times the cube of it, the shape of a balloon of foil."""
    return float((litres / 1000 / 1.2186) ** (1 / 3))


# The passenger's: a band all around, sewn between two equal sides

# The side, seen from the right with the mouth at the origin: m towards the passenger, m up. Under the windscreen, over the edge of the dashboard
SIDE = np.array(
    [(0.07, 0.0), (-0.07, 0.0), (-0.10, 0.05), (0.0, 0.13), (0.20, 0.235), (0.42, 0.315), (0.58, 0.315), (0.69, 0.23),
     (0.735, 0.07), (0.725, -0.09), (0.65, -0.225), (0.53, -0.27), (0.43, -0.215), (0.365, -0.09), (0.27, -0.015)]
)  # fmt: skip
MOUTH = 0.14  # m of the outline, from its first corner, that is sewn into the module


def rounded(corners: np.ndarray, straight: float, step: float) -> tuple[np.ndarray, int]:
    """(N, 2) places at equal ways along a smooth curve through the corners, after a straight piece from the first to the second one; and how
    many of the places lie on that."""
    knots = np.concatenate([corners[1:], corners[:1]])
    before, after = np.roll(knots, 1, 0), np.roll(knots, -1, 0)
    slope = (after - before) / 2
    slope[0], slope[-1] = knots[1] - knots[0], knots[-1] - knots[-2]
    s = np.linspace(0, 1, 40, endpoint=False)[:, None]
    curve = [
        (2 * s**3 - 3 * s**2 + 1) * a + (s**3 - 2 * s**2 + s) * m + (3 * s**2 - 2 * s**3) * b + (s**3 - s**2) * n
        for a, b, m, n in zip(knots[:-1], knots[1:], slope[:-1], slope[1:])
    ]
    line = np.concatenate([*curve, knots[-1:]])
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    wide, around = max(2, round(straight / step)), round(way[-1] / step)
    first = corners[0] + np.linspace(0, 1, wide, endpoint=False)[:, None] * (corners[1] - corners[0])
    at = np.linspace(0, way[-1], around, endpoint=False)
    return np.concatenate([first, np.stack([np.interp(at, way, line[:, k]) for k in (0, 1)], 1)]), wide


def pillow(side: np.ndarray, mouth: float, width: float, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The band and the two sides: corners (V, 3) as x towards the passenger, y across, z up; faces with their front outwards; and (F,) 0 for
    the band, 1 for the side at -y, 2 for that at +y, 3 for the piece of the band that closes the mouth."""
    from scipy.spatial import Delaunay

    outline, wide = rounded(side, mouth, step)
    if _signed(outline) > 0:
        raise ValueError("the outline has to run clockwise")
    count, rows = len(outline), max(2, round(width / step)) + 1
    across = np.linspace(-width / 2, width / 2, rows)
    band = np.stack([np.tile(outline[:, 0], rows), np.repeat(across, count), np.tile(outline[:, 1], rows)], 1)
    j, i = np.meshgrid(np.arange(rows - 1), np.arange(count), indexing="ij")
    k = (i + 1) % count
    a, b, c, d = (
        (j * count + i).ravel(),
        (j * count + k).ravel(),
        ((j + 1) * count + k).ravel(),
        ((j + 1) * count + i).ravel(),
    )
    flip = ((i + j) % 2 == 0).ravel()[:, None]
    strip = np.concatenate(
        [np.where(flip, np.c_[a, b, c], np.c_[a, b, d]), np.where(flip, np.c_[a, c, d], np.c_[b, c, d])]
    )
    kind = np.where(np.tile((i < wide).ravel(), 2), 3, 0)

    inner = _lattice(outline, step)
    flat = np.concatenate([outline, inner])
    faces = Delaunay(flat).simplices
    faces = faces[_within(flat[faces].mean(1), outline)]
    faces = np.where(
        (_signed(flat[faces]) > 0)[:, None], faces, faces[:, ::-1]
    )  # counterclockwise in x towards the right, z up: facing -y
    x, all_faces, kinds = [band], [strip], [kind]
    total = len(band)
    for number, (y, first, turned) in enumerate(((-width / 2, 0, False), (width / 2, (rows - 1) * count, True)), 1):
        own = np.r_[first + np.arange(count), total + np.arange(len(inner))]
        x.append(np.c_[inner[:, 0], np.full(len(inner), y), inner[:, 1]])
        total += len(inner)
        all_faces.append(own[faces[:, ::-1] if turned else faces])
        kinds.append(np.full(len(faces), number))
    return np.concatenate(x), np.concatenate(all_faces), np.concatenate(kinds)


def _signed(corners: np.ndarray) -> np.ndarray:
    """Area, positive when the corners run counterclockwise. (..., N, 2) -> (...)"""
    u, v = corners[..., 0], corners[..., 1]
    return (u * np.roll(v, -1, -1) - np.roll(u, -1, -1) * v).sum(-1) / 2


def _within(places: np.ndarray, outline: np.ndarray) -> np.ndarray:
    a, b = outline, np.roll(outline, -1, 0)
    u, v = places[:, None, 0], places[:, None, 1]
    crosses = (a[:, 1] > v) != (b[:, 1] > v)
    rise = np.where(a[:, 1] == b[:, 1], 1.0, b[:, 1] - a[:, 1])
    return ((u < (b[:, 0] - a[:, 0]) * (v - a[:, 1]) / rise + a[:, 0]) & crosses).sum(1) % 2 == 1


def _lattice(outline: np.ndarray, step: float) -> np.ndarray:
    low, high = outline.min(0), outline.max(0)
    rows = np.arange(low[1], high[1], step * np.sqrt(3) / 2)
    places = np.concatenate(
        [
            np.stack(
                [
                    np.arange(low[0], high[0], step) + step / 2 * (k % 2),
                    np.full(len(np.arange(low[0], high[0], step)), v),
                ],
                1,
            )
            for k, v in enumerate(rows)
        ]
    )
    places = places[_within(places, outline)]
    near = np.sqrt(((places[:, None] - outline) ** 2).sum(2)).min(1)
    return places[near > 0.6 * step]
