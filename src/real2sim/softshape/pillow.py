"""From one picture to closed pillows that stand on the table and lean on each other.

    pillows = close(camera, cuts, masks, lines, points, wall)      # {id: Bent}

Each pillow is sewn from its two panels (`sewn.py`), placed as a whole and bent until it fits the picture (`bend.py`). How full it is
follows from its height. The way of thinking is that of Realistic Composite Fabrics (arXiv 2612.25751, section 6.2), which makes
pillows as two flat panels, joined at the piping and inflated; code and energy here are our own.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..contract import Camera, Refused
from . import raster
from .bend import Body, Evidence, Pull, halved, on_top, place, regrid, settle, upright
from .sewn import Cushion, Sewn, normals, sewn

CELLS = (20, 26)  # of a panel, across and deep, in which the shape is found; the last rounds have twice as many
RIM = 3.0  # px of the working grid: this close to the border of the picture a line runs out of it
# How the picture pulls and how hard things are, step by step, and how often partners are looked up anew in each step.
COARSE = tuple((Pull(1e-4, hard=h), 3) for h in (100.0, 300.0, 1e3, 3e3))
FINE = (Pull(3e-4, hard=3e3), 3), (Pull(1e-3, hard=1e4), 6)


@dataclass
class Cut:
    """What is known of a pillow before the picture is looked at."""

    panel: tuple[float, float]  # m, of each flat panel: across, deep
    gathered: float = 0.0  # by which share its seam is shorter than the edge of the cloth
    litres: float = 38.0  # a first guess of what is stuffed in


@dataclass
class Bent:
    """A pillow as frame 0 shows it."""

    shape: Sewn
    stuffed: float  # m^3, what is stuffed in; the cloth holds it a little smaller
    see: Evidence
    # (point, way out), both (3,), of upright planes against which it presses on its neighbours; only a folded corner crosses them
    planes: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


def close(
    camera: Camera,
    cuts: dict[str, Cut],
    masks: dict[str, np.ndarray],
    lines: dict[str, np.ndarray],
    points: np.ndarray,
    wall: float = np.inf,
    touched: dict[str, np.ndarray] | None = None,
    beside: dict[str, list[Body]] | None = None,
    lower: dict[str, tuple[np.ndarray, float]] | None = None,
) -> dict[str, Bent]:
    """`masks` (H, W) bool holds the pillows and whatever covers them, `lines` (N, 2) px each pillow's piping from the left to the
    right, `points` (H, W, 3) m, world, the point map; `wall` m, how far ahead something upright stands; `touched` (3,) m a place on
    top of a pillow, and `beside` closed bodies that it must not enter. `lower` is for a top that something else than the picture tells:
    between the front seam and a place (x, y) m the cloth is laid so many metres lower than the point map has it."""
    see = {i: evidence(camera, i, masks, lines[i], points, wall) for i in cuts}
    for i, where in (touched or {}).items():
        see[i].touched = np.asarray(where, float)
    for i, bodies in (beside or {}).items():
        see[i].beside = bodies
    cushions = {}
    for i, cut in cuts.items():
        shape, litres = _filled(cut, camera, see[i])
        cushions[i] = Cushion(shape, litres / 1e3)
        if see[i].touched is not None and abs(off := _too_low(shape, camera, see[i])) > 0.04:
            raise Refused("touch_off", f"{i} was touched {1e3 * off:.0f} mm above where the picture has its top")
    planes: dict[tuple[str, str], np.ndarray] = {}
    for pull, turns in COARSE:
        settle(cushions, see, camera, pull, turns, 100, planes)
        for i, c in cushions.items():  # as full as the picture has it high
            c.volume *= float(
                np.clip(1 + 1.5 * _too_low(c.shape, camera, see[i]) / np.ptp(c.shape.vertices[:, 2]), 0.93, 1.07)
            )
    for i, c in cushions.items():
        fine = regrid(c.shape, halved(c.shape.a), halved(c.shape.b))
        cushions[i] = Cushion(fine, c.volume, 3 * c.stiff)
    for pull, turns in FINE:
        settle(cushions, see, camera, pull, turns, 150, planes)
    for i, (spot, by) in (lower or {}).items():
        see[i].wished = _lower(cushions[i].shape, spot, by)
    if lower:
        settle(cushions, see, camera, *FINE[-1], 150, planes)
    found = {i: Bent(c.shape, c.volume, see[i]) for i, c in cushions.items()}
    for (one, other), (point, normal) in upright(cushions, planes).items():
        found[one].planes.append((point, normal))
        found[other].planes.append((point, -normal))
    return found


def _lower(shape: Sewn, spot: np.ndarray, by: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the cloth between the front seam and a spot should lie: up to `by` m lower, most of all a third of the way from the spot to
    the seam, not at all at the spot, at the seam and 0.28 m to the side."""
    x, y = (shape.vertices[:, k] - spot[k] for k in (0, 1))
    upper = shape.flat[:, 0] > 0
    way = np.clip(y / y[upper & (np.abs(x) < 0.1)].min(), 0, 1)
    share = np.sin(np.pi * way**0.6) * np.sin(np.pi / 2 * np.clip(1 - np.abs(x) / 0.28, 0, 1))
    share *= shape.vertices[:, 2] / shape.vertices[:, 2].max()
    i = np.flatnonzero(upper & (share > 0.05))
    down = np.zeros((len(i), 3))
    down[:, 2] = by * share[i]
    return i, shape.vertices[i] - down, normals(shape.vertices, shape.faces)[i]


def _too_low(shape: Sewn, camera: Camera, see: Evidence) -> float:
    """m, by how much the top of the shape should be higher: where something touched it, else by its outline against the sky."""
    if see.touched is not None:
        return float(see.touched[2] - on_top(shape, see.touched[:2])[2])
    top = see.outline[see.outline[:, 1] < np.quantile(see.outline[:, 1], 0.25)]
    uv, depth = camera.project(shape.vertices)
    crest = np.array([uv[np.abs(uv[:, 0] - u) < 12][:, 1].min(initial=np.inf) for u in top[:, 0]])
    ok = np.isfinite(crest)
    return float(np.median(crest[ok] - top[ok, 1]) * np.median(depth) / camera.K[1, 1]) if ok.any() else 0.0


def lines_for(
    shape: Sewn, spot: np.ndarray | None, small: float = 0.003, large: float = 0.0085
) -> tuple[np.ndarray, np.ndarray]:
    """Grid lines on which the shape is drawn. Where a weight comes down at `spot` (x, y) m and behind it, where the cloth will fold, the
    edges are `small` m long, elsewhere `large`; without a weight they are half as long as those of the shape."""
    if spot is None:
        return halved(shape.a), halved(shape.b)
    found = []
    for axis, (lines, other) in enumerate(((shape.a, shape.b), (shape.b, shape.a))):
        table, middle = shape.table(1), len(other) // 2
        row = shape.vertices[table[:, middle] if axis == 0 else table[middle]][:, axis]
        half = shape.size[axis] / 2
        u = np.linspace(-1, 1, 4001)
        away = (u - np.interp(spot[axis], row, lines)) * half
        near = np.abs(away) < 0.165 if axis == 0 else away > -0.05
        count = np.concatenate([[0], np.cumsum(np.diff(u) * half / np.where(near, small, large)[1:])])
        found.append(np.interp(np.linspace(0, count[-1], int(np.ceil(count[-1])) + 1), count, u))
    return found[0], found[1]


def evidence(
    camera: Camera, name: str, masks: dict[str, np.ndarray], line: np.ndarray, points: np.ndarray, wall: float
) -> Evidence:
    mask = masks[name]
    if mask.sum() < 1000:
        raise Refused("not_seen", f"{name} covers {int(mask.sum())} px of the picture")
    others = np.any([m for i, m in masks.items() if i != name] or [np.zeros_like(mask)], 0)
    rim = outline(mask, others)
    if len(rim) < 50:
        raise Refused("no_outline", f"nearly all of the rim of {name} is hidden or outside the picture")
    inner = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    size = np.array(camera.size)
    corners = {k: p for k, p in ((0, line[0]), (1, line[-1])) if (p > RIM).all() and (p < size - RIM).all()}
    if corners:  # a corner in sight is a flap of cloth, folded over or under, of which a mask often leaves out a part
        far = np.min([np.linalg.norm(rim - p, axis=1) for p in corners.values()], 0)
        rim = rim[far > 0.2 * np.sqrt(mask.sum())]
    return Evidence(rim[::2], line[::2], corners, np.where(inner[..., None], points, np.nan), wall)


def outline(mask: np.ndarray, others: np.ndarray, near: int = 8, smooth: float = 2.0) -> np.ndarray:
    """(N, 2) px: where the thing itself ends, in order; not where something else covers it or the picture does."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    ring = max(contours, key=len)[:, 0].astype(float) + 0.5  # centres of the outermost pixels
    reach = int(4 * smooth) + 1
    weight = np.exp(-0.5 * (np.arange(-reach, reach + 1) / smooth) ** 2)
    longer = np.concatenate([ring[-reach:], ring, ring[:reach]])
    even = np.stack([np.convolve(longer[:, k], weight / weight.sum(), "valid") for k in (0, 1)], 1)
    ahead = np.roll(even, -3, 0) - np.roll(even, 3, 0)
    out = np.stack([ahead[:, 1], -ahead[:, 0]], 1) / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    height, width = mask.shape
    j = np.clip((even + 3 * out).astype(int), 0, [width - 1, height - 1])
    if mask[j[:, 1], j[:, 0]].mean() > 0.5:
        out = -out
    edge = even + 0.5 * out  # the rim runs half a pixel outside of the centres
    grown = cv2.dilate(others.astype(np.uint8), np.ones((2 * near - 1,) * 2, np.uint8)) > 0
    j = np.clip(edge.astype(int), 0, [width - 1, height - 1])
    free = (edge > RIM + 1).all(1) & (edge < np.array([width, height]) - RIM - 1).all(1) & ~grown[j[:, 1], j[:, 0]]
    return edge[free]


def _filled(cut: Cut, camera: Camera, see: Evidence) -> tuple[Sewn, float]:
    """The sewn shape, placed as a whole and as full as it is high in the picture, and the litres in it."""
    seen = see.points[np.isfinite(see.points).all(-1)]
    litres, now = cut.litres, None
    for _ in range(3):
        fresh = _sewn(cut.panel, round(litres, 1), cut.gathered)
        if now is None:
            ahead = np.quantile(seen[:, 1], 0.05) + np.ptp(fresh.vertices[:, 1]) / 2
            start, turns = fresh.at(fresh.vertices + [np.median(seen[:, 0]), ahead, 0]), 14
        else:
            start, turns = _moved_like(fresh, now), 5
        now = place(start, see, camera, turns)
        higher = np.ptp(now.vertices[:, 2]) / np.ptp(fresh.vertices[:, 2])
        if abs(higher - 1) < 0.02:
            break
        litres = float(np.clip(litres * higher**0.6, 0.5 * cut.litres, 2 * cut.litres))
    return _moved_like(fresh, now, as_high=False), litres  # its own height: a taller one would be stretched cloth


@functools.lru_cache(maxsize=32)
def _sewn(panel: tuple[float, float], litres: float, gathered: float) -> Sewn:
    return sewn(panel, litres / 1e3, CELLS, gathered)


def _moved_like(new: Sewn, old: Sewn, as_high: bool = True) -> Sewn:
    """The new shape where the old one is: same middle, same turn."""
    middle = old.vertices[:, :2].mean(0)
    p, q = new.vertices[:, :2] - new.vertices[:, :2].mean(0), old.vertices[:, :2] - middle
    angle = np.arctan2((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum(), (p * q).sum())
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    z = new.vertices[:, 2:] * (np.ptp(old.vertices[:, 2]) / np.ptp(new.vertices[:, 2]) if as_high else 1)
    return new.at(np.concatenate([p @ turn.T + middle, z], 1))


def misses(shape: Sewn, camera: Camera, see: Evidence) -> dict[str, float]:
    """How far the outline of the mask lies from the rim of the shape as it is drawn, and the shape's front seam from the piping, px."""
    fine = 3.0
    drawn = (raster.look(shape.vertices, shape.faces, camera, fine).face >= 0).astype(np.uint8)
    edge = cv2.morphologyEx(np.pad(drawn, 1, mode="edge"), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8))[1:-1, 1:-1]
    away = cv2.distanceTransform(1 - edge, cv2.DIST_L2, 5) / fine
    j = np.clip((see.outline * fine).astype(int), 0, np.array(drawn.shape[::-1]) - 1)
    line = _dense(camera.project(shape.vertices[shape.front])[0])
    k = int(np.ptp(see.seam, axis=0).argmax())  # the way it runs
    ends = max(line[:, k].min(), 0), min(line[:, k].max(), camera.size[k])
    known = see.seam[(see.seam[:, k] > ends[0]) & (see.seam[:, k] < ends[1])]
    found = {"outline": away[j[:, 1], j[:, 0]], "seam": cKDTree(line).query(known)[0]}
    return {
        f"{k}_{n}": round(float(np.quantile(v, q)), 2)
        for k, v in found.items()
        for n, q in (("median", 0.5), ("p95", 0.95))
    }


def _dense(line: np.ndarray, step: float = 0.2) -> np.ndarray:
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    at = np.arange(0, long[-1], step)
    return np.stack([np.interp(at, long, line[:, k]) for k in range(line.shape[1])], 1)
