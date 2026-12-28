"""Where the lamps hang and how bright they are, out of their mirror images in the car's paint and glass.

A dash on the paint is the mirror image of one lamp. Its ray (`paint.mirror`) has to end at a lamp of the banks, and the banks move until
most rays do. One flat pane tells directions only; that the lamps hang in even rows, and that doors, windows and roof look at them from
places a metre apart, gives the distance.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import least_squares

from ...contract import Camera, CameraProfile, Refused, geom
from .facing import ways
from .paint import Mirror
from .room import Pane, seen

DASH = 27  # px, about as wide as a lamp's mirror image on a door
STANDS_OUT = 0.035  # scene light by which a dash is brighter than the paint around it
STEEP = 0.2  # least upward part of a ray to a lamp: stickers and wheels lie lower on the car
MISS = np.radians(0.3), np.radians(1.0)  # by which a dash may miss its lamp: in a pane of glass, on pressed sheet
DIRECT = np.radians(0.15)  # the same for a lamp that the camera sees itself
LARGE = 4000  # px of a part: smaller ones are bent too much, or are not what they look like
LEAST = 40  # dashes
ENDS = 94, 96, 98  # percentiles of the light on a part: the middles of the dashes
# How well the table knows a bank: its place along x (the comb of lamps fits the dashes one lamp further as well), the spacings, then place across, height and angle of both of its parts
KNOWN = np.array([0.1, 0.03, 0.04, 0.4, 0.4, 12.0, 0.4, 0.4, 12.0])


@dataclass(frozen=True)
class Rays:
    """From the middles of dashes to what they are the mirror images of."""

    place: np.ndarray  # (N, 3) m
    way: np.ndarray  # (N, 3) unit
    miss: np.ndarray  # (N,) rad, by how much a ray may pass its lamp

    def within(self, T_world_frame: np.ndarray) -> Rays:
        """The same in the numbers of another frame."""
        back = geom.invert(T_world_frame)
        return Rays(geom.transform(back, self.place), self.way @ back[:3, :3].T, self.miss)

    def picked(self, keep: np.ndarray) -> Rays:
        return Rays(self.place[keep], self.way[keep], self.miss[keep])

    @classmethod
    def joined(cls, several: Sequence[Rays]) -> Rays:
        return cls(*(np.concatenate([getattr(one, name) for one in several]) for name in ("place", "way", "miss")))


def dashes(light: np.ndarray, mirror: Mirror, clear: Sequence[int], cut: float) -> Rays:
    """The middles of all dashes in one picture. `light` (H, W): one of its channels in scene light, `cut` where that is full; `clear`: the
    parts that are glass."""
    row = np.full(light.shape, -1)
    row[mirror.at] = np.arange(len(mirror.place))
    part = np.full(light.shape, -1)
    part[mirror.at] = mirror.part
    light = np.minimum(light, 0.8 * cut).astype(np.float32)
    found = [np.zeros(0, int)]
    for its in np.flatnonzero(np.bincount(mirror.part) >= LARGE):
        ys, xs = np.nonzero(part == its)
        box = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        inside = (part[box] == its).astype(np.float32)
        soft = lambda x: cv2.GaussianBlur(cv2.blur(x, (DASH, 1)), (0, 0), sigmaX=1.5, sigmaY=0.9)
        wide = lambda x: cv2.GaussianBlur(x, (0, 0), sigmaX=DASH / 2, sigmaY=5)
        whole = soft(inside)
        base = wide(light[box] * inside) / np.maximum(wide(inside), 0.05)
        high = (soft(light[box] * inside) / np.maximum(whole, 0.05) - base) * (whole > 0.93)
        peak = np.argwhere((high == maximum_filter(high, size=(5, DASH + 4))) & (high > STANDS_OUT))
        sharp = np.where(inside > 0, cv2.GaussianBlur(light[box], (0, 0), 0.8), -1)
        middles = {_middle(sharp, base, *at) for at in peak}
        found.append(np.array([row[box][at] for at in middles if at and part[box][at] == its], int))
    rows = np.concatenate(found)
    rows = rows[mirror.way[rows, 2] > STEEP]
    return Rays(mirror.place[rows], mirror.way[rows], np.where(np.isin(mirror.part[rows], clear), *MISS))


def direct(light: np.ndarray, camera: Camera, cut: float) -> Rays:
    """From the camera to the lamps that it sees itself: the spots cut at white above its horizon. Those that something half hides are smaller
    than the others and do not count."""
    count, _, stats, middle = cv2.connectedComponentsWithStats((light >= 0.95 * cut).astype(np.uint8), connectivity=4)
    area = stats[1:, cv2.CC_STAT_AREA]
    way = ways(camera)
    place = middle[1:].round().astype(int)
    up = way[place[:, 1], place[:, 0], 2] > 0 if count > 1 else np.zeros(0, bool)
    whole = up & (area > 0.85 * np.percentile(area[up], 95)) if up.any() else up
    way = way[place[whole, 1], place[whole, 0]]
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    return Rays(np.tile(camera.T()[:3, 3], (len(way), 1)), way, np.full(len(way), DIRECT))


def _middle(light: np.ndarray, base: np.ndarray, y: int, x: int) -> tuple[int, int] | None:
    """The middle of the dash around a pixel, between the places where it has fallen half-way to its surroundings; None when it has no end.
    A dash that is cut at white has no single brightest place."""
    for _ in range(2):
        half = (light[y, x] + base[y, x]) / 2
        ends = []
        for line, at in ((light[y], x), (light[:, x], y)):
            below = np.flatnonzero(line < half)
            before, after = below[below < at], below[below > at]
            if not len(before) or not len(after) or after[0] - before[-1] > 3 * DASH:
                return None
            ends.append((before[-1] + after[0]) // 2)
        x, y = ends
    return y, x


def fitted(hall: dict[str, Any], side: str, rays: Rays) -> tuple[dict[str, Any], dict[str, float]]:
    """The table with the two parts of the bank on this `side` moved to where these rays, in the hall's numbers, end."""
    low, high = (next(b for b in hall["banks"] if b["name"] == f"{side}_{part}") for part in ("low", "high"))
    rays = rays.picked(rays.way[:, 1] * np.sign(low["start"][1]) > 0)
    if len(rays.place) < LEAST:
        raise Refused(
            "too_few_dashes", f"{len(rays.place)} mirror images of lamps on the {side} side, {LEAST} are needed"
        )
    start = np.array([low["start"][0], low["across"], low["row"], *low["start"][1:], low["up"], *high["start"][1:], high["up"]])  # fmt: skip

    def off(v: np.ndarray) -> np.ndarray:
        far = _miss(_moved(low, high, v), rays) / rays.miss[:, None]
        return np.append(
            np.sqrt(np.log1p(far**2)).ravel(), 3 * (v - start) / KNOWN
        )  # a dash that is none pulls no harder

    begins = [start + np.eye(9)[0] * shift * start[1] for shift in (-0.25, 0.0, 0.25)]
    best = min((least_squares(off, begin, x_scale=KNOWN, max_nfev=80) for begin in begins), key=lambda fit: fit.cost)
    moved = _moved(low, high, best.x)
    miss = np.hypot(*_miss(moved, rays).T)
    by = {"directly": DIRECT, "in_glass": MISS[0], "on_sheet": MISS[1]}
    names = {bank["name"]: bank for bank in moved}
    table = {**hall, "banks": [names.get(bank["name"], bank) for bank in hall["banks"]]}
    note = {"rays": len(miss), "near_a_lamp": float((miss < 2 * rays.miss).mean())}
    for name, usual in by.items():
        if (some := rays.miss == usual).any():
            note[f"miss_{name}_deg"] = float(np.degrees(np.median(miss[some])))
    return table, note


def _moved(low: dict[str, Any], high: dict[str, Any], v: np.ndarray) -> list[dict[str, Any]]:
    x, across, row, *rest = (float(n) for n in v)
    each = [{"start": [x, *rest[:2]], "up": rest[2]}, {"start": [x, *rest[3:5]], "up": rest[5]}]
    return [{**bank, "across": across, "row": row, **new} for bank, new in zip((low, high), each)]


def _miss(banks: Sequence[dict[str, Any]], rays: Rays) -> np.ndarray:
    """(N, 2) rad, by how much each ray passes the nearest lamp: along the rows and across them."""
    best = np.full((len(rays.place), 2), 1.0)
    for bank in banks:
        start, lift = np.array(bank["start"]), np.radians(bank["up"])
        inward = -np.sign(start[1])
        up = np.array([0.0, inward * np.cos(lift), np.sin(lift)])
        across = np.array([0.0, -inward * np.sin(lift), np.cos(lift)])
        toward = rays.way @ across
        with np.errstate(divide="ignore", invalid="ignore"):
            far = (start - rays.place) @ across / toward
        there = np.isfinite(far) & (far > 0.3)
        far = np.where(there, far, 1.0)
        at = rays.place + far[:, None] * rays.way - start
        beside = lambda along, cell, many: along - np.clip(np.round(along / cell), 0, many - 1) * cell
        off = np.column_stack([beside(at[:, 0], bank["across"], bank["columns"]), beside(at @ up, bank["row"], bank["rows"]) * np.abs(toward)])  # fmt: skip
        off = np.where(there[:, None], off / far[:, None], 1.0)
        nearer = np.hypot(*off.T) < np.hypot(*best.T)
        best[nearer] = off[nearer]
    return best


def strength(
    light: np.ndarray, mirror: Mirror, panes: Sequence[Pane], parts: Sequence[int], camera: CameraProfile, smear: float
) -> float:
    """By what factor the lamps are brighter than these panes say: the bright ends of the dashes on these parts of the car against those of
    the drawn ones, seen through the same blur and `smear` (px along x). The ends do not mind a dash that lies beside its lamp, nor a lamp
    that a beam hides from the car, as a sum of all light would. `light` (H, W): a channel in which the paint itself is dark."""
    drawn = np.zeros(light.shape, np.float32)
    drawn[mirror.at] = seen(panes, mirror.place, mirror.way)[:, 1] * mirror.share
    drawn = cv2.GaussianBlur(cv2.blur(drawn, (max(1, round(smear)), 1)), (0, 0), max(camera.psf_px, 0.3))
    steep, ratios = mirror.way[:, 2] > STEEP, []
    for part in parts:
        some = steep & (mirror.part == part)
        if some.sum() < LARGE:
            continue
        at = tuple(a[some] for a in mirror.at)
        given, expected = (np.percentile(x[at], [12, *ENDS]) for x in (light, drawn))
        if expected[-1] > expected[0] + 1e-4:
            ratios += ((given[1:] - given[0]) / np.maximum(expected[1:] - expected[0], 1e-4)).tolist()
    if not ratios:
        raise Refused("no_mirror", "no part of the car shows enough of the lamps to say how bright they are")
    return float(np.median(ratios))
