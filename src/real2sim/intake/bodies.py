"""One thing can have many colours: a die, a can, a toy car. Its parts touch, start at one time and keep their distance on
the way."""

from __future__ import annotations

import cv2
import numpy as np

from .places import Place, wider

REACH = 40  # px of the analysed picture in which a part is looked for again
ALIKE = 15.0  # grey levels (rms); a part that looks more different than that has not been found again
MOVED = 6.0  # px; before that nobody can tell whether two parts move alike
KEPT = 1.5  # px by which the distance of two parts of one body may seem to change


def joined(places: list[Place], film: np.ndarray, first: np.ndarray, fps: float) -> list[Place]:
    """The places with those put together that belong to one body."""
    group = list(range(len(places)))
    for a, one in enumerate(places):
        for b, other in enumerate(places[:a]):
            beside = abs(one.frame - other.frame) <= fps / 10 and (wider(one.mask, 6) & other.mask).any()
            if group[a] != group[b] and beside and _one_body(one, other, film, first, fps):
                group = [group[a] if g == group[b] else g for g in group]
    return [_whole([place for place, g in zip(places, group) if g == number]) for number in dict.fromkeys(group)]


def _whole(parts: list[Place]) -> Place:
    parts = sorted(parts, key=lambda part: -part.mask.sum())
    return Place(
        mask=np.any([part.mask for part in parts], 0),
        color=parts[0].color,
        frame=min(part.frame for part in parts),
        restless=max(part.restless for part in parts),
        paints=[part.color for part in parts],
    )


def _one_body(a: Place, b: Place, film: np.ndarray, first: np.ndarray, fps: float) -> bool:
    """Do both move, and does the line between their centres keep its length and nearly its direction?"""
    between = _centre(b.mask) - _centre(a.mask)
    begin, seen = int(min(a.frame, b.frame)), 0
    for t in range(begin, min(len(film), begin + round(fps)), max(1, round(fps / 10))):
        shifts = [_shift(first, film[t], place.mask) for place in (a, b)]
        if any(shift is None for shift in shifts):
            break
        way = min(np.linalg.norm(shift) for shift in shifts)
        if way >= MOVED:
            apart = shifts[1] - shifts[0]
            stretched = abs(np.linalg.norm(between + apart) - np.linalg.norm(between))
            if stretched > KEPT + 0.05 * way or np.linalg.norm(apart) > KEPT + 0.3 * way:
                return False
            seen += 1
    return seen > 0


def _centre(mask: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    return np.array([cols.mean(), rows.mean()])


def _shift(first: np.ndarray, frame: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """How far (x, y) what the mask shows in the first picture has moved; None when it is not found nearby."""
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    left, top = max(0, x - REACH), max(0, y - REACH)
    part = np.s_[y : y + height, x : x + width]
    around = frame[top : y + height + REACH, left : x + width + REACH].astype(np.float32)
    weight = np.repeat(mask[part][..., None], 3, -1).astype(np.float32)
    error = cv2.matchTemplate(around, first[part].astype(np.float32), cv2.TM_SQDIFF, mask=weight)
    _, _, at, _ = cv2.minMaxLoc(error)
    if error[at[1], at[0]] > ALIKE**2 * weight.sum():
        return None
    return np.array([left + at[0] - x, top + at[1] - y], float)
