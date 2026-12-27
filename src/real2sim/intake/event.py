"""What happens in a clip: what starts it, what is moved by it, and when everything is still before and after."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..contract import Refused
from .bodies import joined
from .movers import REACH, Mover, at_border, most_usual, movers
from .places import (
    CHANGED,
    Place,
    alike,
    far,
    half_width,
    new_places,
    old_places,
    opened,
    times,
    unshaded,
    wider,
)

LEAST_THING = 250  # px of the analysed picture; a smaller thing cannot be measured
THIN = 4.0  # px from the outline to the middle; a thinner thing cannot be measured either
SOON = 0.2  # s; what moves before that moves from the start
MARGIN = 0.2  # s between any motion and the frames that are called still


@dataclass
class Thing:
    role: str  # driver: moves by itself; dynamic: something else sets it in motion
    color: np.ndarray  # median sRGB, 0..255
    frame: int  # in which `mask` shows it
    mask: np.ndarray  # (h, w) bool
    first: int  # frame in which it starts to move, or comes into view moving
    last: int | None = None  # frame from which on it rests; None: it is not seen to rest
    fate: str = "gone"  # rests | gone: not in the last picture any more | moves: until the end
    hidden: bool = False  # it is not in the first picture
    cut: float = 0.0  # share of the frames in which it touches the edge of the picture
    paints: list[np.ndarray] = field(default_factory=list)  # `color`, and those of its other parts


@dataclass
class Event:
    things: list[Thing]  # the driver first, then in the order in which they start to move
    still: tuple[int, int]  # [first, stop) frames before the event: nothing moves but the driver
    end: int  # frame from which on nothing moves but the driver
    count: int  # frames of use: up to the end, or until somebody comes into the picture after the event
    rest: tuple[int, int] | None  # [first, stop) frames after it; None: something moves until the end
    left_out: list[tuple[str, np.ndarray]]  # what moved too, and is too small or too thin to be a thing: why, mask


def find_event(film: np.ndarray, fps: float) -> Event:
    """`film` is (F, h, w, 3) uint8 of a camera that stands still. Raises Refused when there is nothing to simulate."""
    event = _find(film, fps)
    if event.count < len(film):  # look again without whoever comes in at the end, because the last picture shows them
        event = _find(film[: event.count], fps)
    return event


def _find(film: np.ndarray, fps: float) -> Event:
    count, soon, margin = len(film), round(SOON * fps), max(1, round(MARGIN * fps))
    first, last = (np.median(part, 0).astype(np.uint8) for part in (film[:5], film[-5:]))
    changed = opened(far(first, last) > CHANGED)
    leaves, rests = times(film, first, last, changed)
    old, new = old_places(first, changed, leaves, fps), new_places(last, changed, rests, fps)
    begin = int(min((place.frame for place in old if place.frame > soon and _measurable(place.mask)), default=count))
    soon = min(round(fps / 2), max(3, round(0.6 * begin)))  # a driver may take a while to show all of itself

    bare = most_usual(film, range(begin))
    early = movers(film, range(begin), bare, first, soon)
    from_start, later = [m for m in early if m.first < soon], [m for m in early if m.first >= soon]
    drivers = [m for m in from_start if m.last >= begin - 4]
    waiting = [p for p in old if p.frame > soon and not any(_own(m, p, soon) for m in from_start)]
    whole = joined(waiting, film, first, fps)
    moved = [
        Thing("dynamic", p.color, 0, p.mask, round(p.frame), cut=float(at_border(p.mask)), paints=p.paints)
        for p in whole
        if _measurable(p.mask)
    ]
    guests = [m for m in later if not m.reaches_in() and m.travels()]
    moved += [thing for m in guests if (thing := _as_guest(m, film, bare))]
    loose = _loose([p for p in old if p.frame <= soon and _measurable(p.mask)], new, moved, count - margin)
    if len(loose) > 1 or (loose and not moved):
        raise Refused("already_moving", "things move from the first frames on, and nothing seems to hold them")
    if not moved:
        raise _nothing(waiting, drivers)
    begin = min(thing.first for thing in moved)
    _no_hands(waiting, drivers, [m for m in later if m.reaches_in()], moved, begin)

    for thing in moved:
        _see_out(thing, new, count - margin)
    settled = [int(p.frame) for p in new if p.frame < count - margin]
    end, calm, going = _end(film, max([begin, *settled]), margin, soon)
    count = calm if calm == count else calm - margin
    rest = end + max(margin, (count - end) // 4), count
    moves_on = going > len(drivers) or any(thing.fate == "moves" for thing in moved)
    margin = min(margin, max(1, begin // 4))
    fate = "rests" if loose else "moves"
    return Event(
        things=[_as_driver(m, film, begin, fate) for m in drivers] + sorted(moved, key=lambda thing: thing.first),
        still=(0, begin - margin),
        end=end,
        count=count,
        rest=None if moves_on or rest[1] - rest[0] < 5 else rest,
        left_out=[("too small", p.mask) for p in whole if not _measurable(p.mask) and not _touches(p.mask, moved)],
    )


def _measurable(mask: np.ndarray) -> bool:
    return mask.sum() >= LEAST_THING and half_width(mask) >= THIN


def _loose(at_once: list[Place], new: list[Place], moved: list[Thing], late: int) -> list[Place]:
    """What moves in the first frames and lies somewhere else at the end: nothing seems to hold it."""
    paints = [paint for thing in moved for paint in thing.paints or [thing.color]]
    left = [q for q in new if q.frame < late and not any(alike(q.color, paint) for paint in paints)]
    return [p for p in at_once if 2 * sum(q.mask.sum() for q in left if alike(q.color, p.color, 2.5)) > p.mask.sum()]


def _see_out(thing: Thing, new: list[Place], late: int) -> None:
    """What becomes of it: is a place of its colour taken for good, or is one still changing in the last frames?"""
    mine = [place for place in new if any(alike(place.color, paint) for paint in thing.paints or [thing.color])]
    if settled := [int(place.frame) for place in mine if place.frame < late]:
        thing.last, thing.fate = max(settled), "rests"
    elif sum(place.mask.sum() for place in mine) > thing.mask.sum() / 3:
        thing.fate = "moves"


def _touches(mask: np.ndarray, things: list[Thing], reach: int = 3) -> bool:
    return any((wider(mask, reach) & thing.mask).any() for thing in things)


def _end(film: np.ndarray, end: int, margin: int, soon: int) -> tuple[int, int, int]:
    """The frame from which on nothing moves, the frame in which somebody comes in after that, and how many things still
    move in the last frames. `end` is when the last of the new places is taken; what leaves the picture takes longer."""
    count = len(film)
    usual = most_usual(film, range(end, count))
    late = movers(film, range(count - 1, end - 1, -1), usual, usual, soon)
    for mover in sorted(late, key=lambda m: m.first):
        if mover.first > end + 2 * margin:
            return end, mover.first, sum(m.last > count - 4 and m.first <= end for m in late)
        if mover.last < count - 4:
            end = max(end, mover.last)
    return end, count, sum(m.last > count - 4 for m in late)


def _own(mover: Mover, place: Place, soon: int) -> bool:
    """The place shows what moves from the start: it turns there, or it was there and has begun to leave."""
    frames = [t for t in mover.masks if t < 2 * soon]
    on_it = (mover.swept(frames) & place.mask).sum() > 0.3 * place.mask.sum()
    beside = (wider(place.mask, REACH) & mover.swept(frames)).any() and place.restless > 0.2
    return bool(on_it or beside)


def _no_hands(
    waiting: list[Place], drivers: list[Mover], reaching: list[Mover], moved: list[Thing], begin: int
) -> None:
    held = [p for p in waiting if at_border(p.mask) and p.restless > 0.1]
    if any((wider(p.mask, 3) & q.mask).any() for p in held for q in waiting if q is not p):
        raise Refused(
            "hand", "something that comes from the edge of the picture holds or touches things until they move"
        )
    there = [m.mask(m.last) for m in reaching if m.first <= begin and m.last >= begin - 4]
    if any(m.reaches_in() for m in drivers) or any(_touches(mask, moved, REACH) for mask in there):
        raise Refused("hand", "something that comes from the edge of the picture sets the things in motion")


def _nothing(waiting: list[Place], drivers: list[Mover]) -> Refused:
    if waiting:
        return Refused("too_small", "what moves covers too little of the picture")
    if drivers:
        return Refused("no_event", "one thing moves from the first frame to the last, and nothing reacts to it")
    return Refused("nothing_moves", "nothing in the picture moves")


def _as_driver(mover: Mover, film: np.ndarray, begin: int, fate: str) -> Thing:
    """Shown where most of it is in the picture, away from the border and from the things it will hit."""
    free = [t for t in mover.masks if not mover.borders[t] and t < begin - 4] or list(mover.masks)
    frame = max(free, key=mover.areas.get)
    mask = mover.mask(frame)
    cut = float(np.mean(list(mover.borders.values())))
    return Thing("driver", np.median(film[frame][mask], 0), frame, mask, 0, fate=fate, cut=cut)


def _as_guest(mover: Mover, film: np.ndarray, bare: np.ndarray) -> Thing | None:
    """Something that is not in the first picture, half way between coming into view and meeting something."""
    free = [t for t in mover.masks if not mover.borders[t]] or list(mover.masks)
    frame = free[len(free) // 2]
    mask = unshaded(film[frame], bare, mover.mask(frame))
    if not _measurable(mask):
        return None
    return Thing("dynamic", np.median(film[frame][mask], 0), frame, mask, mover.first, hidden=True)
