"""How far the drawn picture of a pillow under a weight is from the filmed one: light, folds, what comes into view, the weight's parts,
shadows. The numbers are those of the look lines in `gates-weight-on-pillow.toml`, which say what each one means.

Both pictures are compared without the camera's own exposure, in linear light, or in levels of 255 where a line says so. A picture that
lies a few pixels aside is no worse for it: the cloth is compared in cells, and folds are looked for around their place. Rows and columns are
those of the working grid.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import CameraProfile, Clip, Frames, Masks, geom
from . import bends, drawn, seam
from .bends import Film, Numbers, Rules, Run

METER = np.s_[420:630, 900:1200]  # rows and columns of the second pillow, on which the camera's exposure is read
RIM = 10  # rows above the lowest visible one of the weight, at which the front of the pillow begins
DARK = 40  # levels: what is darker is the cord and no cloth
CELLS = 0.8  # of the film's cells that have to lie on drawn cloth as well
BLUE, FEW, COAT, PRINT = (
    8,
    4,
    60,
    19,
)  # the print: levels bluer than red, pixels in a row, brightest coat, rows it is high
PARTS = {"coat": bends.COAT, "steel": bends.STEEL}  # materials of the weight's mesh
INSIDE = 4  # px from the border of a part
AROUND_CORD = 14  # rows on either side of the cord in which the cloth's brightness is read
AROUND_STRAP = 6  # px around the strap in which its edges are looked for
WALL, SHADE, GAP, STRAP = (
    3,
    (4, 110),
    (6, 46),
    (10, 4, 10),
)  # px: blur; beside the weight; below the pillow; around, aside, levels
Read = Callable[[int], np.ndarray]  # frame of the clip -> (H, W, 3) uint8

linear = CameraProfile().to_linear


def levels(light: np.ndarray) -> np.ndarray:
    return CameraProfile().encode(np.maximum(light, 0)) * 255


@dataclass(frozen=True, eq=False)
class Shown:
    """The film or the drawing around one moment, in the crop."""

    light: np.ndarray  # (H, C, 3) linear, without the camera's exposure
    cloth: np.ndarray  # (H, C) bool, visible pixels of the pillow
    weight: np.ndarray  # (H, C) bool
    strap: np.ndarray  # (H, C) bool
    parts: dict[str, np.ndarray]  # (H, C) bool for each name in PARTS

    @property
    def rim(self) -> int:
        """The row below which the front of the pillow lies."""
        return int(np.flatnonzero(self.weight.any(1))[-1]) - RIM

    @property
    def middle(self) -> int:
        """The column of the weight, from its lowest 40 rows."""
        return int(np.median(np.nonzero(self.weight[self.rim + RIM - 40 : self.rim + RIM + 1])[1]))

    @property
    def grey(self) -> np.ndarray:
        """(H, C) brightness in levels."""
        return levels(self.light) @ seam.GREY


class Exposure:
    """The camera's gain in every frame of the film against its still ones, where nothing changes but the camera."""

    def __init__(self, read: Read, still: list[int]) -> None:
        self._read, self._known = read, {}
        self._first = linear(read(still[1])[METER] / 255.0).mean(-1)

    def __call__(self, frame: int) -> float:
        if frame not in self._known:
            self._known[frame] = float(np.median(linear(self._read(frame)[METER] / 255.0).mean(-1) / self._first))
        return self._known[frame]


def mean_light(read: Read, frames: list[int], exposure: Exposure, columns: int) -> np.ndarray:
    return np.mean([linear(read(n)[:, :columns] / 255.0) / exposure(n) for n in frames], 0).astype(np.float32)


def filmed(film: Film, masks: Masks, frames: list[int], exposure: Exposure, look: bends.Look) -> Shown:
    """The film. What the weight's coat and its handle are is told by its mesh in the measured pose."""
    rows = np.searchsorted(masks.frames, frames)

    def seen(name: str) -> np.ndarray:
        return masks.mask(name)[rows][:, :, : film.columns].mean(0) > 0.5 if name in masks.bits else none

    none = np.zeros((film.camera.size[1], film.columns), bool)
    weight = seen(look.weight)
    middle = frames[len(frames) // 2]
    number = weight_parts(look, film.poses.pos[look.weight][middle], film.poses.quat[look.weight][middle])
    parts = {name: weight & (number == k) for name, k in PARTS.items()}
    light = mean_light(lambda n: film.clip.read(n, n + 1)[0], frames, exposure, film.columns)
    return Shown(light, seen(look.thing), weight, seen(look.rope or ""), parts)


def weight_parts(look: bends.Look, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """(H, C) the number in PARTS of what the weight alone would show."""
    vertices, faces, number = look.meshes[look.weight]
    placed = vertices @ geom.quat_to_mat(quat).T + pos
    return drawn.show([(placed, faces, number)], look.camera, 1)[:, : look.columns]


def simulated(run: Run, read: Read, frames: list[int], exposure: Exposure) -> Shown:
    """The drawing: its pictures, and what they show by the simulation they were drawn from."""
    t = float(run.film.t[frames].mean())
    number = run.look.picture(run.rollout, t)
    number = number[bends.FINE // 2 :: bends.FINE, bends.FINE // 2 :: bends.FINE]
    light = mean_light(read, frames, exposure, run.film.columns)
    parts = {name: number == k for name, k in PARTS.items()}
    weight = np.isin(number, list(PARTS.values()))
    return Shown(light, np.isin(number, (bends.CLOTH, bends.CORD)), weight, number == bends.ROPE, parts)


# --- the cloth -------------------------------------------------------------------------------------


def _soft(picture: np.ndarray, sigma: float, inside: np.ndarray | None = None) -> np.ndarray:
    """A blur; with `inside`, one that does not look beyond the border of these pixels."""
    if inside is None:
        return cv2.GaussianBlur(picture, (0, 0), sigma)
    share = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), sigma)
    return cv2.GaussianBlur(picture * inside, (0, 0), sigma) / np.maximum(share, 1e-3)


def folds(shown: Shown, rules: Rules, inside: np.ndarray | None = None) -> np.ndarray:
    """(H, C) brightness between two blurs, levels: what folds do to it."""
    brightness = levels(shown.light).mean(-1).astype(np.float32)
    fine, broad = rules.folds
    return _soft(brightness, fine, inside) - _soft(brightness, broad, inside)


def front(film: Shown, other: Shown, rules: Rules) -> Numbers:
    """Light and folds of the pillow's front, cell by cell."""
    size, step, share = int(rules.cell[0]), int(rules.cell[1]), rules.cell[2]
    cloths = [s.cloth & (levels(s.light).min(-1) >= DARK) for s in (film, other)]
    below = np.arange(len(film.cloth))[:, None] > film.rim
    real, both = cloths[0] & below, cloths[0] & cloths[1] & below
    ours, theirs = folds(other, rules), folds(film, rules)
    light, strength, alike, asked = [], [], [], 0
    height, width = real.shape
    for y in range(0, height - size + 1, step):
        for x in range(0, width - size + 1, step):
            cell = np.s_[y : y + size, x : x + size]
            if real[cell].sum() < share * size**2:
                continue
            asked += 1
            use = both[cell]
            if use.sum() < share * size**2:
                continue
            light.append(np.log(other.light[cell].mean(-1)[use].mean() / film.light[cell].mean(-1)[use].mean()))
            strength.append(np.log(max(ours[cell][use].std(), 1e-3) / max(theirs[cell][use].std(), 1e-3)))
            around = np.s_[
                max(y - rules.aside, 0) : y + size + rules.aside, max(x - rules.aside, 0) : x + size + rules.aside
            ]
            alike.append(cv2.matchTemplate(ours[around], theirs[cell], cv2.TM_CCOEFF_NORMED).max())
    names = ("cloth_light_median", "cloth_light_p95", "cloth_folds_share", "same_folds_share")
    out: Numbers = {"cloth_cells": float(len(light)), "cloth_cells_asked": float(asked)}
    if not asked or len(light) < CELLS * asked:
        return out | dict.fromkeys(names)
    far = np.abs(light)
    found = (
        np.median(far),
        np.percentile(far, 95),
        np.mean(np.abs(strength) < np.log(1.5)),
        np.mean(np.array(alike) > rules.alike),
    )
    return out | dict(zip(names, map(float, found)))


def strips(shown: Shown) -> dict[str, np.ndarray]:
    """The pillow's back as it comes into view, left and right of the weight."""
    rows, columns = np.indices(shown.cloth.shape)
    above = shown.cloth & (rows < shown.rim)
    return {"left": above & (columns < shown.middle), "right": above & (columns > shown.middle)}


def back(film: Shown, other: Shown, rules: Rules) -> Numbers:
    names = ("back_area_off", "back_light_off", "back_folds_off")
    found: dict[str, list[float]] = {name: [] for name in names}
    out: Numbers = {}
    for side, real in strips(film).items():
        made = strips(other)[side]
        out |= {f"back_{side}_px": float(real.sum()), f"back_{side}_drawn_px": float(made.sum())}
        if real.sum() < 500:
            continue
        found["back_area_off"].append(abs(made.sum() / real.sum() - 1))
        if made.sum() < 100:
            found["back_light_off"].append(np.nan)
            found["back_folds_off"].append(np.nan)
            continue
        bright = [s.light.mean(-1)[m].mean() for s, m in ((film, real), (other, made))]
        strong = [
            folds(s, rules, m)[cv2.erode(m.astype(np.uint8), np.ones((5, 5))) > 0].std()
            for s, m in ((film, real), (other, made))
        ]
        out |= {f"back_{side}_light_film": float(bright[0]), f"back_{side}_light_drawn": float(bright[1])}
        out |= {f"back_{side}_folds_film": float(strong[0]), f"back_{side}_folds_drawn": float(strong[1])}
        found["back_light_off"].append(abs(bright[1] / bright[0] - 1))
        found["back_folds_off"].append(abs(np.log2(max(strong[1], 1e-3) / strong[0])))
    for name, values in found.items():
        worst = max(values) if values else np.nan
        out[name] = float(worst) if np.isfinite(values).all() and values else None
    return out


# --- the weight and its strap ----------------------------------------------------------------------


def print_seen(shown: Shown) -> float:
    """How much of the print's height shows: rows of the coat with some bluish pixels."""
    picture = levels(shown.light)
    blue = (picture[..., 2] - picture[..., 0] > BLUE) & (shown.grey < COAT) & shown.parts["coat"]
    rows = np.flatnonzero(blue.sum(1) >= FEW)
    return float(min((rows[-1] - rows[0] + 1) / PRINT, 1.0)) if len(rows) else 0.0


def parts(film: Shown, other: Shown) -> Numbers:
    """Brightness of coat, bare handle and strap, and how far it spreads.

    Where the drawing shows the strap is told by the simulated mesh. A renderer may draw a strap that is as wide as the film's and narrower than
    that mesh; then wall shines into the line `parts_spread_off`. `parts_spread_off_seen` looks for the strap in the picture."""
    out: Numbers = {}
    off, spread = [], []

    def inside(s: Shown, part: np.ndarray) -> np.ndarray | None:
        part = cv2.erode(part.astype(np.uint8), np.ones((2 * INSIDE + 1,) * 2), borderValue=1) > 0
        return np.percentile(s.grey[part], [5, 50, 95]) if part.sum() >= 200 else None

    for name in (*PARTS, "strap"):
        seen = [inside(s, s.strap if name == "strap" else s.parts[name]) for s in (film, other)]
        if seen[0] is None:
            continue
        if seen[1] is None:  # not drawn
            return {"parts_level_off": None, "parts_spread_off": None}
        out |= {f"{name}_level_film": float(seen[0][1]), f"{name}_level_drawn": float(seen[1][1])}
        out |= {f"{name}_spread_film": float(np.ptp(seen[0])), f"{name}_spread_drawn": float(np.ptp(seen[1]))}
        off.append(abs(seen[1][1] - seen[0][1]))
        spread.append(abs(np.log2(max(np.ptp(seen[1]), 0.5) / max(np.ptp(seen[0]), 0.5))))
    if (
        (seen := [inside(s, _dark(s)) for s in (film, other)])[0] is not None
        and seen[1] is not None
        and len(spread) > 1
    ):
        own = abs(np.log2(max(np.ptp(seen[1]), 0.5) / max(np.ptp(seen[0]), 0.5)))
        out["parts_spread_off_seen"] = float(max(*spread[:-1], own))
    return out | {
        "parts_level_off": float(max(off)) if off else None,
        "parts_spread_off": float(max(spread)) if spread else None,
    }


def _dark(s: Shown) -> np.ndarray:
    """(H, C) bool: the strap by its own edges, halfway between its brightness and that of what lies around it. Bright spots inside of it
    belong to it."""
    around = cv2.dilate(s.strap.astype(np.uint8), np.ones((2 * AROUND_STRAP + 1,) * 2)) > 0
    rim = around & ~s.strap & ~s.weight & ~s.cloth
    if not s.strap.any() or not rim.any():
        return s.strap
    half = (np.median(s.grey[s.strap]) + np.median(s.grey[rim])) / 2
    dark = (around & ~s.weight & ~s.cloth & (s.grey < half)).astype(np.uint8)
    outlines, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(dark), outlines, -1, 1, cv2.FILLED) > 0


def cord_wide(shown: Shown) -> float | None:
    """px, how thick the dark cord looks: rows darker than halfway between it and the cloth around it, mean over the columns. No line
    asks for it, but the eye does."""
    line, grey, wide = seam.in_picture(levels(shown.light), shown.cloth), shown.grey, []
    for x in np.flatnonzero(np.isfinite(line)):
        first = max(int(line[x]) - AROUND_CORD, 0)
        part = grey[first : int(line[x]) + AROUND_CORD + 1, x]
        middle = int(line[x]) - first
        half = (np.percentile(part, 80) + part[max(middle - 1, 0) : middle + 2].min()) / 2
        light = np.flatnonzero(part >= half)
        above, below = light[light < middle], light[light > middle]
        if part[middle] < half and len(above) and len(below):
            wide.append(below[0] - above[-1] - 1)
    return float(np.mean(wide)) if len(wide) >= 50 else None


def strap(film: Shown, other: Shown) -> Numbers:
    """Share of the pixels on and around the film's strap that no drawn pixel near them explains.

    `strap_off_share` is the line as it was frozen. It counts the one pixel wide edges of a strap that hangs a fraction of a pixel aside:
    two pictures of the film, a few frames apart, score 0.03 to 0.05. `strap_off_between` reads the drawing between its pixels as well, where an
    edge has every level from dark to bright, and gives 0.00 there."""
    around, aside, limit = STRAP
    if film.strap.sum() < 200:
        return {"strap_off_share": None}
    near = cv2.dilate(film.strap.astype(np.uint8), _disc(around)) > 0
    want, made = film.grey, other.grey.astype(np.float32)
    nearest = np.full(want.shape, np.inf)
    for down in range(-aside, aside + 1):
        for right in range(-aside, aside + 1):
            if down**2 + right**2 <= aside**2:
                way = np.float32([[1, 0, right], [0, 1, down]])
                moved = cv2.warpAffine(made, way, made.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
                nearest = np.minimum(nearest, np.abs(moved - want))
    low, high = cv2.erode(made, _disc(aside)), cv2.dilate(made, _disc(aside))
    outside = np.maximum(low - want, want - high)
    return {
        "strap_off_share": float((nearest[near] > limit).mean()),
        "strap_off_between": float((outside[near] > limit).mean()),
    }


def _disc(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)


# --- light around them -----------------------------------------------------------------------------


def wall(film: tuple[Shown, Shown], other: tuple[Shown, Shown]) -> float | None:
    """`film` and `other` at the start and at the end: how the light on the wall has changed, on either side of the weight."""
    free = np.ones(film[0].cloth.shape, bool)
    for s in (*film, *other):
        things = cv2.dilate((s.cloth | s.weight | s.strap).astype(np.uint8), np.ones((13, 13))) > 0
        free &= np.cumsum(things, 0) == 0  # above everything in its column
    ratios = [_soft(end.light, WALL) / np.maximum(_soft(start.light, WALL), 1e-4) for start, end in (film, other)]
    off = np.abs(ratios[1] - ratios[0])
    columns = np.arange(free.shape[1])[None]
    sides = [free & (columns < film[1].middle), free & (columns > film[1].middle)]
    found = [off[s].mean(0).max() for s in sides if s.sum() >= 500]
    return float(max(found)) if found else None


def weight_shadow(film: tuple[Shown, Shown], other: tuple[Shown, Shown]) -> float | None:
    """At the start and just before the contact: the shadow of the hanging weight on the pillow, which has not moved yet."""
    low, high = SHADE
    far = cv2.distanceTransform((~film[1].weight).astype(np.uint8), cv2.DIST_L2, 5)
    use = film[0].cloth & film[1].cloth & other[1].cloth & (far > low) & (far < high) & ~other[1].weight
    if use.sum() < 500:
        return None
    ratios = [_soft(late.light, WALL) / np.maximum(_soft(early.light, WALL), 1e-4) for early, late in (film, other)]
    return float(np.abs(ratios[1] - ratios[0])[use].mean(0).max())


def table_gap(film: Shown, other: Shown, table: np.ndarray) -> float | None:
    """Levels: the table right below the pillow, where the dark gap is."""
    first, last = GAP
    height = len(film.cloth)
    lowest = np.where(film.cloth.any(0), height - 1 - film.cloth[::-1].argmax(0), height)
    rows = np.arange(height)[:, None]
    use = table & (rows > lowest + first) & (rows <= lowest + last) & ~film.weight & ~other.weight
    if use.sum() < 500:
        return None
    return float(np.abs(levels(other.light) - levels(film.light))[use].mean(0).max())


def table_top(outline: list[list[float]], film: Film) -> np.ndarray:
    """(H, C) bool: where the table top would be seen if nothing stood on it."""
    made = np.zeros(film.camera.size[::-1], np.uint8)
    if len(outline):
        ring = np.column_stack([np.asarray(outline, float), np.zeros(len(outline))])
        way = np.linspace(0, 1, 50)[:, None, None]
        edge = (ring + way * (np.roll(ring, -1, 0) - ring)).transpose(1, 0, 2).reshape(-1, 3)
        depth = geom.transform(geom.invert(film.camera.T()), edge)[:, 2]
        cv2.fillPoly(made, [np.round(film.camera.project(edge[depth > 0.05])[0]).astype(np.int32)], 1)
    return made[:, : film.columns] > 0


# --- all of it -------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Moments:
    """The film, or the drawing, at the times that the lines name; None where nothing is drawn."""

    start: Shown | None
    before: Shown | None
    end: Shown | None


def compare(film: Moments, other: Moments, rules: Rules, table: np.ndarray, start_seen: np.ndarray) -> Numbers:
    """Every number of the look lines. `start_seen`: the pixels of the things in the film's start."""
    names = ("start_off", "cloth_light_median", "cloth_light_p95", "cloth_folds_share", "same_folds_share", "back_area_off",
             "back_light_off", "back_folds_off", "print_seen_off", "parts_level_off", "parts_spread_off", "wall_light_off",
             "weight_shadow_off", "table_gap_off", "strap_off_share")  # fmt: skip
    out: Numbers = dict.fromkeys(names)
    if other.start is not None:
        off = np.abs(levels(other.start.light) - levels(film.start.light)).mean(-1)
        out["start_off"] = float(off[start_seen].mean())
        if other.before is not None:
            out["weight_shadow_off"] = weight_shadow((film.start, film.before), (other.start, other.before))
            hanging = parts(film.before, other.before)
            out |= {
                f"hanging_{name}": value for name, value in hanging.items() if "_level_" in name or "_spread_" in name
            }
        if other.end is not None:
            out["wall_light_off"] = wall((film.start, film.end), (other.start, other.end))
    if other.end is not None:
        out |= front(film.end, other.end, rules) | back(film.end, other.end, rules) | parts(film.end, other.end)
        seen = [print_seen(s) for s in (film.end, other.end)]
        out |= {"print_seen_film": seen[0], "print_seen_drawn": seen[1], "print_seen_off": abs(seen[1] - seen[0])}
        out |= {"cord_wide_film": cord_wide(film.end), "cord_wide_drawn": cord_wide(other.end)}
        out["table_gap_off"] = table_gap(film.end, other.end, table)
        out |= strap(film.end, other.end)
    return out


def picture(film: Shown, other: Shown) -> np.ndarray:
    """Film, drawing, and the drawing minus the film four times as strong on grey."""
    a, b = (levels(s.light) for s in (film, other))
    apart = np.clip(128 + 4 * (b - a), 0, 255)
    return np.concatenate([np.clip(x, 0, 255).round().astype(np.uint8) for x in (a, b, apart)], 1)


def moments(
    film: Film, run: Run, masks: Masks, clip: Clip, frames: Frames, number: np.ndarray
) -> tuple[Moments, Moments, list[int]]:
    """Film and drawing at the start, before the contact and at the end of the drawing, and the film's frames that belong to that
    end: the five around the one in which the weight is as deep. `number`: the clip's frame of every drawn one."""
    rules = film.rules
    exposure = Exposure(lambda n: clip.read(n, n + 1)[0], rules.still)

    def read(n: int) -> np.ndarray:
        k = int(np.searchsorted(number, n))
        return frames.read(k, k + 1)[0]

    def pair(real: list[int], drawn_at: list[int]) -> tuple[Shown | None, Shown | None]:
        if not real or not drawn_at:
            return None, None
        return filmed(film, masks, real, exposure, run.look), simulated(run, read, drawn_at, exposure)

    still = [int(n) for n in number if n <= rules.still[1]][-1:]
    before = [int(n) for n in number if rules.before[0] <= n <= rules.before[1]]
    last = [int(n) for n in number[clip.t[number] > clip.t[number[-1]] - rules.end_s]]
    depth = float(np.interp(clip.t[last], run.rollout.t, run.sunk).mean())
    around: list[int] = []
    if last[0] > film.contact and depth > 0:
        after = np.arange(int(np.ceil(film.contact)), len(clip))
        deep = int(after[np.abs(film.sunk[after] - depth).argmin()])
        first = min(max(deep - 2, 0), len(clip) - 5)
        around = list(range(first, first + 5))
    pairs = [pair(still, still), pair(before, before), pair(around, last)]
    return Moments(*(p[0] for p in pairs)), Moments(*(p[1] for p in pairs)), around
