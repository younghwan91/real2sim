"""Which of two drawings of a clip comes nearer to the film, area by area, the way a person sees it.

One mean says little: a drawing can have better colours on the whole and yet a pale patch, thinner shadows or a green
tape, and that is what people see. So each area counts for itself, with its mean and its worst 1 %, in distances between
colours (CIELAB: 1 is just visible, 5 is plain). A thing may lie 3 px beside its place without being taken for another
colour. No gate comes from this. It tells whoever made a new drawing whether to replace the old one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from ..contract import Assets, Camera, Masks
from .picture import table

Read = Callable[[np.ndarray], np.ndarray]  # frames of the clip -> (n, H, W, 3) uint8

WHEN = {"start": "at the start", "motion": "in motion", "end": "at the end"}
# All lengths in px of a picture 1280 wide. Inside: so far from a thing's outline; around: from here to there outside
# it.
INSIDE, OUTLINE, AROUND, SOFT, REACH = 8, 5, (9, 70), 2, 3
EACH = 8  # frames looked at of each time
MORE, AND = 1.1, (0.3, 1.5)  # worse is a tenth more, and so much more: of the mean, of the worst 1 %


@dataclass(frozen=True)
class _Seen:
    """One area of one frame in one of the drawings."""

    frame: int
    mean: float
    worst: float  # 99 % of the area are nearer to the film than this
    how: str  # in which way it differs on the whole
    how_worst: str  # and where it differs most


def against(
    film: Read, old: Read, new: Read, when: dict[str, np.ndarray], masks: Masks, camera: Camera, assets: Assets
) -> tuple[dict[str, float], list[str]]:
    """Numbers and lines for people. `when`: the frames that both drawings have, at the start, in motion and at the
    end."""
    px, support = camera.size[0] / 1280, table(camera, assets)
    when = {time: f[np.unique(np.linspace(0, len(f) - 1, EACH).astype(int))] for time, f in when.items() if len(f)}
    every = np.concatenate(list(when.values()))
    seen = {body: masks.mask(body)[every] for body in (*masks.ids("dynamic"), *masks.ids("driver"))}
    found: dict[tuple[str, str], list[tuple[_Seen, _Seen]]] = {}
    for k, (time, f) in enumerate((time, f) for time, frames in when.items() for f in frames):
        real, *drawn = (_soft(read(np.array([f]))[0], px) for read in (film, old, new))
        things = {body: seen[body][k] for body in masks.ids("dynamic")}
        driver = np.any([seen[body][k] for body in masks.ids("driver")] or [np.zeros(support.shape, bool)], 0)
        for area, where in _areas(things, driver, support, px).items():
            if where.sum() >= 200 * px**2:
                reach = 0 if area == "outline" else max(1, round(REACH * px))
                pair = tuple(_look(int(f), real, picture, where, reach) for picture in drawn)
                found.setdefault((area, time), []).append(pair)

    numbers, worse, by_place, better = {}, {}, {}, set()
    for (area, time), pairs in found.items():
        (mean0, worst0), (mean1, worst1) = (
            (np.mean([p[v].mean for p in pairs]), np.mean([p[v].worst for p in pairs])) for v in (0, 1)
        )
        for v, mean, worst in (("old", mean0, worst0), ("new", mean1, worst1)):
            numbers |= {f"{v}/{time}/{area}_mean": float(mean), f"{v}/{time}/{area}_worst": float(worst)}
        said = []
        if mean1 > MORE * mean0 + AND[0]:
            most = max((p[1] for p in pairs), key=lambda s: s.mean)
            said.append(f"mean {mean0:.1f} > {mean1:.1f}, {most.how}")
        if worst1 > MORE * worst0 + AND[1]:
            most = max((p[1] for p in pairs), key=lambda s: s.worst)
            said.append(f"worst 1 % {worst0:.1f} > {worst1:.1f}, {most.how_worst} in frame {most.frame}")
        if said:
            depends = area == "outline" or time == "motion" and area != "driver"
            (by_place if depends else worse).setdefault(area, []).append(f"{WHEN[time]} {'; '.join(said)}")
        elif mean0 > MORE * mean1 + AND[0]:
            better.add(area)

    def listed(areas: dict[str, list[str]]) -> str:
        return ". ".join(f"{_name(area)}: {', '.join(its)}" for area, its in areas.items()) or "nothing"

    better -= {*worse, *by_place}
    notes = [
        f"WORSE than the earlier drawing: {listed(worse)}",
        f"worse, but it depends on where things lie as well: {listed(by_place)}",
        f"better: {', '.join(_name(area) for area in sorted(better)) or 'nothing'}",
        f"compared in {len(every)} frames that both have; colour distance to the film, 1 is just visible, old > new",
        "outlines always depend on where things lie, the other areas only in motion, the driver's never",
    ]
    numbers["areas_worse"] = float(len(worse))
    return numbers, notes


def _name(area: str) -> str:
    return {"outline": "outlines", "table": "table around the things", "driver": "driver and what holds it"}.get(
        area, area
    )


def _soft(picture: np.ndarray, px: float) -> np.ndarray:
    """(H, W, 3) CIELAB of the picture without its noise and finest grain."""
    return cv2.cvtColor(cv2.GaussianBlur(picture.astype(np.float32) / 255, (0, 0), SOFT * px), cv2.COLOR_RGB2Lab)


def _areas(things: dict[str, np.ndarray], driver: np.ndarray, support: np.ndarray, px: float) -> dict[str, np.ndarray]:
    def away(mask: np.ndarray) -> np.ndarray:
        """How far each pixel outside of the mask is from it."""
        return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) / px

    everything = np.any(list(things.values()), 0)
    outside, within, from_driver = away(everything), away(~everything), away(driver)
    return {f"inside {body}": away(~mask) > INSIDE for body, mask in things.items()} | {
        "outline": (outside <= OUTLINE) & (within <= OUTLINE) & (from_driver > OUTLINE),
        "table": support & (outside > AROUND[0]) & (outside <= AROUND[1]) & (from_driver > AROUND[0]),
        "driver": (from_driver <= OUTLINE) & (outside > OUTLINE),
    }


def _look(frame: int, film: np.ndarray, drawn: np.ndarray, where: np.ndarray, reach: int) -> _Seen:
    """Each pixel of the film beside the colour nearest to it that the drawing has within `reach` px."""
    y, x = np.nonzero(where)
    few = slice(None, None, 1 + len(y) // 20000)
    y, x = y[few], x[few]
    want, got, off = film[y, x], drawn[y, x], np.linalg.norm(drawn[y, x] - film[y, x], axis=1)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if 0 < dy * dy + dx * dx <= reach * reach:
                other = drawn[np.clip(y + dy, 0, len(drawn) - 1), np.clip(x + dx, 0, drawn.shape[1] - 1)]
                its = np.linalg.norm(other - want, axis=1)
                nearer = its < off
                got[nearer], off[nearer] = other[nearer], its[nearer]
    worst = np.percentile(off, 99)
    most = off >= worst
    ways = [_how((got - want)[w].mean(0), want[w].mean(0)) for w in (slice(None), most)]
    return _Seen(frame, float(off.mean()), float(worst), *ways)


def _how(off: np.ndarray, film: np.ndarray) -> str:
    """A colour difference in words: 25.0 paler and 15.2 lighter."""
    strength, sideways = np.hypot(*film[1:]), off[1:]
    parts = {"lighter" if off[0] > 0 else "darker": abs(off[0])}
    if strength > 12:  # a colour, not a grey
        along = sideways @ film[1:] / strength
        parts["stronger in colour" if along > 0 else "paler"] = abs(along)
        sideways = sideways - along * film[1:] / strength
    axis = int(np.abs(sideways).argmax())
    parts[(("greener", "redder"), ("bluer", "yellower"))[axis][int(sideways[axis] > 0)]] = abs(sideways[axis])
    much = {word: size for word, size in parts.items() if size > 0.4 * max(parts.values())}
    return " and ".join(f"{size:.1f} {word}" for word, size in sorted(much.items(), key=lambda p: -p[1]))
