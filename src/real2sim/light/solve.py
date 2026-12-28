"""Lamps, paints and gloss that together explain two still pictures of the same things in different places.

The renderer says how much light each lamp sends where, at radiance 1; the unknowns are what those pictures are multiplied by.
Pictures are compared as the camera wrote them, because it cuts off what a strong colour would make negative. Two kinds of
cells tell the unknowns:

- the support, seen free in both pictures: only the ratio of the two is compared, so its own colour drops out. Where only one
  picture shows it, as in the deep shadows between things that stand close, it is compared with the plate;
- the sides of the things: one paint per thing has to do for all its sides, standing and lying. A narrow side counts as much
  as a wide one: it may be the only place where the shadow of a neighbour ends, and how softly tells how big a lamp is.

A lamp may also move. The rendered light then changes by what rays against the collision shapes say about its direct light;
what bounces stays as it was drawn. So the renderer is asked again only when a round is over.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from ..contract import CameraProfile, Light, Refused
from ..contract.look import Layers
from . import rays
from .rays import SUPPORT, Seen, Solid

SPOTS = 64  # places on a lamp
RATIO, LEVEL = 0.05, 6 / 255  # errors of the ratio and of a face, in display units, beyond which they count linearly
CELLS = 400  # that many independent values each kind of cell counts for, however many there are
MOST = 1500  # cells of the support, and as many of the things, that are looked at
CHANGED = (
    0.05  # share by which the light on a place of the support must differ between the pictures to count as changed
)
WIDE, NARROW = 8, 2  # px, side of a cell of the support and of the things
LIGHTEST = 0.9  # no paint returns more
COLOURED = 0.05  # how far the channels of a lamp may well be apart, and those of what the scenery gives off
# Of a lamp's place, for the slopes: big enough to move the edge of a shadow over some cells.
STEPS = np.radians([2.0, 1.5, 1.5, 1.5])
LOW, HIGH = np.radians([-1e4, 3, 1, 1]), np.radians([1e4, 88, 35, 35])
LOOSE = np.radians([15, 10, 6, 6])  # how far a lamp may well move in one round
FAINT, IN = 0.05, np.radians(1)  # radiance and angle by which the start keeps off the bounds


@dataclass
class View:
    """One picture and the light the renderer finds in it, per source: the lamps in their order, the scenery last."""

    real: np.ndarray  # (H, W, 3) linear
    seen: Seen
    things: dict[str, list[Solid]]  # where they are, world
    painted: Sequence[Layers]  # with the paints of the look
    black: Sequence[Layers]  # with black paint: what is left of a thing is its sheen
    trusted: np.ndarray  # (H, W) bool


@dataclass
class Look:
    """What is fitted. Paint, gloss and sheen are factors on the materials of the pictures that were drawn."""

    places: np.ndarray  # (N, 4) azimuth, elevation, half width, half height of the area lamps, rad
    radiance: np.ndarray  # (S, 3) of all sources; for the scenery its factor
    paint: np.ndarray  # (O, 3)
    gloss: float  # of the support
    sheen: float  # of the things


@dataclass
class Cells:
    view: np.ndarray  # (K,) int, number of the picture
    point: np.ndarray  # (K, 3)
    normal: np.ndarray  # (K, 3)
    owner: np.ndarray  # (K,)
    real: np.ndarray  # (K, 3)
    light: np.ndarray  # (K, S, 3) scattered by the support, or by the paint of a thing
    mirrored: np.ndarray  # (K, S, 3)

    def of(self, keep: np.ndarray) -> Cells:
        return Cells(*(getattr(self, name)[keep] for name in vars(self)))


def cells(view: View, number: int, step: int) -> tuple[Cells, np.ndarray]:
    """Means over `step` x `step` pixels, and which of them are whole: all pixels trusted, one flat surface."""

    def mean(x: np.ndarray) -> np.ndarray:
        h, w = x.shape[0] // step, x.shape[1] // step
        blocks = x[: h * step, : w * step].reshape(h, step, w, step, -1)
        return blocks.mean((1, 3), dtype=np.float64).reshape(h * w, -1)

    table = view.seen.owner == SUPPORT
    light = [np.where(table[..., None], p.lit, p.color - b.color) for p, b in zip(view.painted, view.black)]
    mirrored = [np.where(table[..., None], p.gloss1, b.color) for p, b in zip(view.painted, view.black)]
    # Below the feet the support mirrors the things, so the picture is only trusted where nothing covers it.
    whole = mean(view.trusted & (table | (view.painted[0].alpha > 0.995)))[:, 0] == 1
    owner = mean(view.seen.owner)[:, 0]
    whole &= owner == np.round(owner)
    normal = mean(view.seen.normal)
    whole &= np.linalg.norm(normal, axis=1) > 0.999
    stacked = (np.stack([mean(x) for x in xs], 1) for xs in (light, mirrored))
    numbers = np.full(len(owner), number)
    return Cells(numbers, mean(view.seen.point), normal, owner.astype(int), mean(view.real), *stacked), whole


def table_and_faces(views: Sequence[View], painted: np.ndarray) -> tuple[list[Cells], Cells]:
    """`views`: the two stills and the empty scene, whose picture is the plate. Returns the cells of the support as two lists
    in the same order, each place in a still and the same place in the other still or in the plate; and the cells of the
    things in `painted`."""
    (a, whole_a), (b, whole_b), (empty, whole) = (cells(v, n, WIDE) for n, v in enumerate(views))
    free_a, free_b, free = (w & (c.owner == SUPPORT) for c, w in ((a, whole_a), (b, whole_b), (empty, whole)))
    pairs = [(a, b, free_a & free_b), (a, empty, free_a & ~free_b & free), (b, empty, free_b & ~free_a & free)]
    here, there = (_joined([(pair[side], pair[2]) for pair in pairs]) for side in (0, 1))
    changed = np.abs(np.log(np.maximum(here.real, 1e-3) / np.maximum(there.real, 1e-3))).mean(1) > CHANGED
    keep = _even(changed.astype(int), MOST)
    faces = sides(views[:2], painted)
    if not len(faces.owner):
        raise Refused("no_flat_side", "no thing shows a flat side in either window, so their paint cannot be compared")
    return [here.of(keep), there.of(keep)], faces


def sides(stills: Sequence[View], things: np.ndarray) -> Cells:
    """Cells of these things, about as many of each of their flat sides."""
    faces = _joined([(c, w & np.isin(c.owner, things)) for c, w in (cells(v, n, NARROW) for n, v in enumerate(stills))])
    kinds = np.round(np.column_stack([faces.view, faces.owner, faces.normal]), 1)
    return faces.of(_even(np.unique(kinds, axis=0, return_inverse=True)[1].ravel(), MOST))


def paint(shown: Cells, radiance: np.ndarray, mirrors: float) -> np.ndarray:
    """(3,) factor on the paint that these cells were drawn with, when the lamps have this radiance and the surface mirrors
    `mirrors` times as much as it was drawn with."""
    scattered = shown.real - mirrors * np.einsum("ksc,sc->kc", shown.mirrored, radiance)
    arrives = np.einsum("ksc,sc->kc", shown.light, radiance)
    return np.median(scattered / np.maximum(arrives, 1e-3), axis=0)


def _joined(parts: Sequence[tuple[Cells, np.ndarray]]) -> Cells:
    picked = [c.of(w) for c, w in parts]
    return Cells(*(np.concatenate([getattr(c, name) for c in picked]) for name in vars(picked[0])))


def _even(kind: np.ndarray, most: int) -> np.ndarray:
    """(K,) bool: at most `most` of the cells by chance, equally many of each kind as far as there are that many."""
    out, chance = np.zeros(len(kind), bool), np.random.default_rng(0)
    kinds = np.unique(kind)
    for k in kinds:
        out[chance.permutation(np.flatnonzero(kind == k))[: most // len(kinds)]] = True
    return out


def solve(
    table: Sequence[Cells], faces: Cells | None, things: Sequence[Sequence[Solid]], lights: Sequence[Light],
    base: np.ndarray, start: Look, target: np.ndarray, distance: float, profile: CameraProfile, move: bool = True,
) -> tuple[Look, dict[str, Any]]:  # fmt: skip
    """`table`: the same places of the support in two pictures; `faces`: cells of things; `things`: the solids of each picture
    by its number. `base` (O, 3): the paints that `faces` were drawn with; NaN for a thing whose paint is not to be fitted.
    `lights` and `start.places` are those that the light in the cells was worked out for."""
    problem = _Problem(table, faces, things, lights, base, start, target, distance, profile)
    x, low, high = problem.start(move)
    found = least_squares(problem.errors, x, problem.slopes, (low, high), x_scale="jac", loss=problem.loss, max_nfev=40)
    return problem.look(found.x), problem.report(found.x)


class _Problem:
    def __init__(self, table, faces, things, lights, base, start, target, distance, profile) -> None:
        nobody = table[0].of(np.zeros(len(table[0].real), bool))
        self.table, self.faces, self.things = list(table), faces or nobody, list(things)
        self.base, self.begin, self.target, self.distance, self.profile = base, start, target, distance, profile
        self.lamps = [i for i, light in enumerate(lights) if light.kind == "area"]
        self.sources, self.objects = self.table[0].light.shape[1], len(base)
        self.seen_from: dict[bytes, list[np.ndarray]] = {}
        self.before = [self._direct(p) for p in start.places]

    # The unknowns: radiance (S, 3), paint (O, 3), gloss, sheen, places (N, 4).

    def start(self, move: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.begin
        x = np.concatenate([s.radiance.ravel(), s.paint.ravel(), [s.gloss, s.sheen], s.places.ravel()])
        most = np.where(np.isfinite(self.base), LIGHTEST / np.maximum(np.nan_to_num(self.base), 1e-6), 1e6)
        low = np.concatenate([np.zeros(s.radiance.size + s.paint.size), [0.02, 0.02], np.tile(LOW, len(s.places))])
        high = np.concatenate([np.full(s.radiance.size, np.inf), most.ravel(), [10, 10], np.tile(HIGH, len(s.places))])
        self.free = np.ones(len(x), bool)
        self.free[self._at_paint()][~np.isfinite(self.base).ravel()] = False
        if not move:
            self.free[len(x) - s.places.size :] = False
        self.held = x.copy()
        # A start on a bound would cut every step short.
        off = np.concatenate(
            [np.full(s.radiance.size, FAINT), np.full(s.paint.size + 2, 1e-6), np.full(s.places.size, IN)]
        )
        inside = np.clip(x, low + off, high - off)
        return inside[self.free], low[self.free], high[self.free]

    def _at_paint(self) -> slice:
        return slice(3 * self.sources, 3 * self.sources + 3 * self.objects)

    def look(self, x: np.ndarray) -> Look:
        whole = self.held.copy()
        whole[self.free] = x
        radiance, rest = whole[: 3 * self.sources], whole[3 * self.sources :]
        paint, rest = rest[: 3 * self.objects], rest[3 * self.objects :]
        return Look(
            rest[2:].reshape(-1, 4), radiance.reshape(-1, 3), paint.reshape(-1, 3), float(rest[0]), float(rest[1])
        )

    def _direct(self, place: np.ndarray) -> list[np.ndarray]:
        """Of a lamp at that place with the power it has at radiance 1 where it was drawn: light on all kinds of cells."""
        key = place.tobytes()
        if key not in self.seen_from:
            if len(self.seen_from) > 60:
                self.seen_from.clear()
            light = rays.lamp(place, self.target, self.distance)
            self.seen_from[key] = [self._arrives(c, light) for c in (*self.table, self.faces)]
        return self.seen_from[key]

    def _arrives(self, c: Cells, light: Light) -> np.ndarray:
        out = np.zeros(len(c.view))
        for number in np.unique(c.view):
            here = c.view == number
            out[here] = rays.from_lamp(c.point[here], c.normal[here], light, self.things[number], SPOTS)
        return out

    def _moved(self, look: Look) -> list[np.ndarray]:
        """Light of all sources on the three groups of cells, (K, S, 3) each, with the lamps at the places of `look`."""
        lights = [c.light.copy() for c in (*self.table, self.faces)]
        for number, place, before, old in zip(self.lamps, look.places, self.begin.places, self.before):
            if np.array_equal(place, before):
                continue
            power = np.prod(np.tan(before[2:])) / np.prod(np.tan(place[2:]))  # a wider lamp of the same power is dimmer
            for group, (light, now, then) in enumerate(zip(lights, self._direct(place), old)):
                more = (now * power - then)[:, None]
                light[:, number] += more if group < 2 else more * self.base[self.faces.owner]
        return lights

    def _parts(self, x: np.ndarray, slopes: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Errors of the ratio (K, 3) and of the faces (K, 3) in display units, and on demand how both, one below the
        other and flat, change with everything but the places of the lamps."""
        look = self.look(x)
        a, b = self.table
        lit_a, lit_b, light = self._moved(look)
        on_a, on_b, in_a, in_b = (
            np.einsum("ksc,sc->kc", v, look.radiance) for v in (lit_a, lit_b, a.mirrored, b.mirrored)
        )
        bright, on_b, size = b.real - look.gloss * in_b, np.maximum(on_b, 1e-6), np.maximum(b.real, 0.01)
        ratio = (bright * on_a / on_b + look.gloss * in_a - a.real) / size
        owner, real, mirrored = self.faces.owner, self.faces.real, self.faces.mirrored
        paint, sheen = (np.einsum("ksc,sc->kc", v, look.radiance) for v in (light, mirrored))
        value, camera = paint * look.paint[owner] + look.sheen * sheen, self.profile
        faces = camera.to_display(value) - camera.to_display(real)
        if not slopes:
            return ratio, faces, None
        tables, painted_cells = len(ratio), len(faces)
        out = np.zeros((tables + painted_cells, 3, len(self.held)))
        share = (on_a / on_b)[:, None]
        d_ratio = bright[:, None] / on_b[:, None] * (lit_a - share * lit_b) + look.gloss * (
            a.mirrored - share * b.mirrored
        )
        d_value = light * look.paint[owner][:, None] + look.sheen * mirrored
        steep = self._steep(value, real)
        for c in range(3):
            of_c = np.arange(self.sources) * 3 + c
            out[:tables, c, of_c] = d_ratio[..., c] / size[:, c, None]
            out[tables:, :, of_c] = steep[:, :, c, None] * d_value[:, None, :, c]
            out[tables + np.arange(painted_cells), :, 3 * self.sources + 3 * owner + c] = (
                steep[..., c] * paint[:, c, None]
            )
        at = self._at_paint().stop
        out[:tables, :, at] = (in_a - share[:, 0] * in_b) / size
        out[tables:, :, at + 1] = np.einsum("kdc,kc->kd", steep, sheen)
        return ratio, faces, out.reshape(-1, len(self.held))

    def _steep(self, value: np.ndarray, real: np.ndarray) -> np.ndarray:
        """(K, 3, 3) how display channel d changes with channel c of the scene. A channel that the camera cut off does not
        change, unless the picture has something there."""
        recorded = np.maximum(self.profile.recorded(value), 0)
        steep = (self.profile.encode(recorded + 1e-4) - self.profile.encode(recorded)) / 1e-4
        steep[(self.profile.recorded(value) <= 0) & (self.profile.to_display(real) <= 0)] = 0
        return steep[..., None] * (np.asarray(self.profile.colors) if self.profile.colors else np.eye(3))

    def _scales(self) -> tuple[float, float]:
        cells = len(self.table[0].real), len(self.faces.real)
        return np.sqrt(CELLS / 3 / cells[0]) / RATIO, np.sqrt(CELLS / 3 / max(cells[1], 1)) / LEVEL

    def _held(self, x: np.ndarray) -> np.ndarray:
        """What the cells alone would leave open: the same light through a paler paint looks the same."""
        look = self.look(x)
        strength = look.radiance.mean(1, keepdims=True)
        held = [
            (look.radiance - strength) / np.maximum(strength, 1e-3) / COLOURED,  # lamps are nearly white
            np.log(np.maximum(strength[-1], 1e-3)) / 0.2,  # the scenery is about as bright as it looks
            np.log([look.gloss, look.sheen]) / 1.0,
            (look.places - self.begin.places) / LOOSE,
        ]
        return np.concatenate([h.ravel() for h in held])

    def loss(self, squares: np.ndarray) -> np.ndarray:
        """Soft for the cells, some of which no lamp explains; what is held stays held, however hard they pull."""
        root = np.sqrt(1 + squares)
        soft = np.stack([2 * (root - 1), 1 / root, -0.5 / root**3])
        plain = np.stack([squares, np.ones_like(squares), np.zeros_like(squares)])
        cells = 3 * (len(self.table[0].real) + len(self.faces.real))
        return np.where(np.arange(len(squares)) < cells, soft, plain)

    def errors(self, x: np.ndarray) -> np.ndarray:
        ratio, faces, _ = self._parts(x)
        of_ratio, of_faces = self._scales()
        return np.concatenate([ratio.ravel() * of_ratio, faces.ravel() * of_faces, self._held(x)])

    def slopes(self, x: np.ndarray) -> np.ndarray:
        """The places by differences: a lamp takes a step that carries the edge of a shadow over some cells."""
        ratio, faces, cells = self._parts(x, slopes=True)
        cells *= np.repeat(self._scales(), [ratio.size, faces.size])[:, None]
        now, held = self.errors(x), self._held(x)
        whole = np.concatenate([cells, np.zeros((len(held), len(self.held)))])[:, self.free]
        numbers = np.flatnonzero(self.free)
        first_place = len(self.held) - self.begin.places.size
        steps = {c: STEPS[(n - first_place) % 4] for c, n in enumerate(numbers) if n >= first_place}
        with ThreadPoolExecutor() as pool:  # rays take the time; what they find is kept, see `_direct`
            moved = [self.look(x + size * (np.arange(len(x)) == c)).places for c, size in steps.items()]
            list(pool.map(self._direct, {p.tobytes(): p for places in moved for p in places}.values()))
        for column in range(len(numbers)):
            there = x.copy()
            if column in steps:
                there[column] += steps[column]
                whole[:, column] = (self.errors(there) - now) / steps[column]
            else:
                there[column] += 1e-5
                whole[len(cells) :, column] = (self._held(there) - held) / 1e-5
        return whole

    def report(self, x: np.ndarray) -> dict[str, Any]:
        ratio, faces, _ = self._parts(x)
        found = {"table_cells": len(ratio), "ratio_error": np.abs(ratio).mean(0).round(4).tolist()}
        if len(faces):
            levels, owner = np.abs(faces) * 255, self.faces.owner
            found |= {"face_cells": len(faces), "face_error_levels": levels.mean(0).round(2).tolist()}
            found["thing_error_levels"] = {int(n): round(float(levels[owner == n].mean()), 2) for n in np.unique(owner)}
        return found


def relit(lights: Sequence[Light], look: Look, target: np.ndarray, distance: float) -> list[Light]:
    """The lamps of the look. Their radiance keeps the power that was fitted, now that the size may be another one."""
    out, places = [], iter(look.places)
    for light, radiance in zip(lights, look.radiance):
        if light.kind == "area":
            made = rays.lamp(next(places), target, distance)
            radiance = radiance * np.prod(light.size) / np.prod(made.size)
            light = made
        out.append(replace(light, radiance=[float(r) for r in radiance]))
    return out
