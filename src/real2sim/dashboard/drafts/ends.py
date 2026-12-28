"""What the calm pictures at both ends of a film tell about its things, whatever happens in between.

The finder of `intake` follows what moves, and gives up when a hand has a part in it. For a chain that lets a hand roll a ball in this is enough: what has
left its place, and what lies there at the end and did not at first.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from ...intake import places
from ...intake.event import LEAST_THING, THIN, Event, Thing
from ...intake.film import Film
from ...intake.movers import at_border
from ...intake.places import Place

CALM_S = 0.3  # so long nothing may move at the end
MARGIN_S = 0.2  # between any motion and the pictures that are called still, as in `intake.event`
SHOWN = 5  # pictures whose median shows what lies there
MOST_OF = 0.8  # of a thing has to be seen


def by_both_ends(seen: Film) -> Event | None:
    """The things and the moments; None when there is no calm end, when nothing is different then, or when somebody still reaches into the picture. A
    thing that has come in is seen in the last one."""
    film, fps = seen.small, seen.fps
    calm = _calm(film)
    begin = next((stop for first, stop in calm if first == 0), 0)
    end, count = next((one for one in reversed(calm) if one[0] and one[1] - one[0] >= CALM_S * fps), (0, 0))
    if not end:
        return None
    before, after = (_median(part) for part in (film[: min(max(begin, 1), SHOWN)], film[count - SHOWN : count]))
    changed = places.opened(places.far(before, after) > places.CHANGED)
    leaves, rests = places.times(film[:count], before, after, changed)
    left = [place for place in places.old_places(before, changed, leaves, fps) if _is_thing(place.mask)]
    moved = [place for place in left if not at_border(place.mask)]
    new = places.new_places(after, changed, rests, fps)
    if any(_is_thing(place.mask) and at_border(place.mask) for place in new):
        return None
    came = _came_in(new, moved)
    things = [Thing("dynamic", p.color, 0, p.mask, round(p.frame), end, "rests", paints=p.paints) for p in moved]
    things += [Thing("dynamic", colour, count - 1, mask, begin, end, "rests", hidden=True) for colour, mask in came]
    if len(moved) < len(left):
        begin = 0  # a hand is there from the first picture on, and what it holds does not lie
    still, margin = (0, begin - min(round(MARGIN_S * fps), begin // 4)), min(round(MARGIN_S * fps), (count - end) // 4)
    return Event(things, still, end, count, (end + margin, count), []) if things else None


def alone_from(film: np.ndarray, thing: Thing) -> int | None:
    """The first picture that shows all of something that comes in, with nothing that hangs on it: a hand has let go of it then. None when there is none."""
    bare = _median(film[: min(max(thing.first, 1), SHOWN)])
    for frame in range(thing.first, thing.frame + 1):
        moves = places.opened(places.far(film[frame], bare) > places.CHANGED)
        count, part = cv2.connectedComponents(moves.astype(np.uint8))
        for mask in (part == one for one in range(1, count)):
            whole = mask.sum() > MOST_OF * thing.mask.sum() and not at_border(mask)
            if whole and places.alike(np.median(film[frame][mask], 0), thing.color):
                return frame
    return None


def _median(film: np.ndarray) -> np.ndarray:
    return np.median(film, 0).astype(np.uint8)


def _calm(film: np.ndarray) -> list[tuple[int, int]]:
    """All stretches [first, stop) in which nothing moves from one picture to the next."""
    still = [places.opened(places.far(a, b) > places.ALIKE).sum() <= places.LEAST for a, b in itertools.pairwise(film)]
    turns = [t for t in range(1, len(still)) if still[t] != still[t - 1]]
    return [(a, b + 1) for a, b in itertools.pairwise([0, *turns, len(still)]) if still[a]]


def _is_thing(mask: np.ndarray) -> bool:
    return bool(mask.sum() >= LEAST_THING and places.half_width(mask) >= THIN)


def _came_in(new: list[Place], moved: list[Place]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Colour and mask of what has a paint that nothing had before. The faces of one thing are put together."""
    paints = [paint for place in moved for paint in place.paints or [place.color]]
    found: list[tuple[np.ndarray, np.ndarray]] = []
    for place in sorted(new, key=lambda place: -place.mask.sum()):
        if any(places.alike(place.color, paint) for paint in paints):
            continue
        for n, (colour, mask) in enumerate(found):
            if places.alike(place.color, colour) and (places.wider(place.mask, 3) & mask).any():
                found[n] = colour, mask | place.mask
                break
        else:
            found.append((place.color, place.mask))
    return [(colour, mask) for colour, mask in found if _is_thing(mask)]
