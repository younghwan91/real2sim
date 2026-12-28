"""What happens in a run and when: the same lines for the film, for a run, and for a run of the scene as it was.

Which lines there are, and about which things, the film tells, or the scene as it was where nobody can follow the film: a try that ends
otherwise still has the lines of its scene, and one can compare. What happens nowhere is no line.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ...contract import Rollout, geom
from ...evaluate import motion as see
from ..media import slower
from .changes import Case
from .words import Say, named, with_particle

# Seconds of whoever looks at the film: what a fast camera has recorded is seen more slowly
STOOD = 0.02  # s; what touches so soon after the start stood together from the start
SOON = 0.1  # s; what moves so soon after the start moved before it
FAR, FAR_ONES = 0.05, 3  # m that a thing has to get to be worth a line, and so many of them have one
HIGH, HIGH_ONES = 0.01, 2  # the same for one that bounces
DROP = 0.01  # m that a thing comes down before it can bounce
AGAIN = 2e-3  # m; when it is so far below the highest place it comes down again
RAISED = 5e-3  # m; what lies at the end higher above the table than a tracker is wrong lies on something
IN_FILM_AND_RUN = {
    "en": "Measured in the same way in the video and in the simulation.",
    "ko": "영상과 시뮬레이션을 같은 방법으로 쟀습니다.",
}
BY_THE_ENGINE = {"en": "Computed by the physics engine.", "ko": "물리 엔진이 계산한 값입니다."}


@dataclass(frozen=True, eq=False)
class Seen:
    """A run, or the film: that has no contacts, for nobody sees a touch in it."""

    case: Case
    motion: see.Motion | None
    run: Rollout | None = None

    def after_the_start(self, seconds: float) -> float:
        """Clip time when somebody who looks has seen it for so long."""
        return float((self.run or self.motion).t[0]) + seconds / (_slower(self.motion) if self.motion else 1.0)


def as_looked_at(motion: see.Motion) -> see.Motion:
    """On the clock of whoever looks at the film, for `end`: that is the mean place over the last 0.2 s, and the whole film of a fast camera can be
    shorter. Whether something rests is no matter of looking: what hardly moves in slow motion does move."""
    times = _slower(motion)
    return motion if times == 1 else replace(motion, t=times * motion.t)


def _slower(motion: see.Motion) -> float:
    return slower(motion.camera.t)


@dataclass(frozen=True)
class _Line:
    id: str
    say: Say
    what: Callable[[Seen], Any]
    unit: str = "s"
    from_contacts: bool = False


def facts(run: Seen, film: Seen, before: Seen) -> list[dict[str, Any]]:
    """`before`: a run of the scene as it was."""
    made = []
    for line in _lines(run, film, before):
        value, real, original = (line.what(one) for one in (run, film, before))
        if value or real or original:
            by = BY_THE_ENGINE if line.from_contacts else IN_FILM_AND_RUN
            row = {"id": line.id, "say": line.say, "unit": line.unit, "value": value, "real": real}
            made.append(row | {"original": original, "measured_by": by})
    return made


def _lines(run: Seen, film: Seen, before: Seen) -> Iterator[_Line]:
    was, scene = before.case, before.case.scene
    from_the_start = run.run.t[0] <= before.after_the_start(STOOD)  # else some have fallen and others are falling
    yield from _touches(before)
    yield from _lands(before)
    told_by = film if film.motion else before
    if (shows := told_by.motion) is not None:
        if from_the_start and not scene.ropes and (_moves(shows) or 0) > told_by.after_the_start(SOON):
            yield _Line("moves", {"en": "The first thing moves", "ko": "첫 물건이 움직임"}, _of_motion(_moves))
        if from_the_start:
            yield from _falls(was, shows)
            yield from _bounces(was, shows)
            yield from _travels(was, shows)
    on_top = {"en": "Things that end on top of another", "ko": "다른 물건 위에 놓인 물건"}
    yield _Line("on_top", on_top, _of_motion(_on_top), unit="")
    yield _Line("rests", {"en": "All are at rest", "ko": "모두 멈춤"}, _of_motion(lambda m: _time(m, see.all_rest(m))))
    for rope in scene.ropes:
        en, ko = named(was.names, rope.body).values()
        say = {"en": f"The {en} ends this high above the table", "ko": f"{with_particle(ko, '이', '가')} 멈춘 높이"}
        yield _Line(
            "height", say, _of_thing(rope.body, lambda m, n: float(see.end(as_looked_at(m))[0][n, 2])), unit="m"
        )


def _of_motion(what: Callable[[see.Motion], Any]) -> Callable[[Seen], Any]:
    return lambda one: None if one.motion is None else what(one.motion)


def _of_thing(i: str, what: Callable[[see.Motion, int], Any]) -> Callable[[Seen], Any]:
    """`what` of one thing, by its row; None where it is not."""
    return _of_motion(lambda m: what(m, m.ids.index(i)) if i in m.ids else None)


# --- contacts, which only an engine knows ----------------------------------------------------------


def _touches(before: Seen) -> Iterator[_Line]:
    """What comes from outside touches the first thing. In a scene without that: the first two things that meet, and no other two."""
    was = before.case
    if outside := [*was.scene.driver_t, *(r.body for r in was.scene.ropes)]:
        en, ko = named(was.names, outside[0]).values()
        say = {"en": f"The {en} touches", "ko": f"{with_particle(ko, '이', '가')} 처음 닿음"}

        def first(one: Seen) -> float | None:
            free = {i for i, role in one.case.scene.roles.items() if role == "dynamic"}
            return next((t for t, pair in _met(one) if pair <= free | set(outside) and pair & set(outside)), None)

        yield _Line("touches", say, first, from_contacts=True)
        return
    roles = was.scene.roles
    if two := next(
        (pair for _, pair in _met(before) if pair <= set(roles) and "dynamic" in map(roles.get, pair)), None
    ):
        (a_en, a_ko), (b_en, b_ko) = (named(was.names, i).values() for i in sorted(two))
        ko = f"{with_particle(a_ko, '과', '와')} {with_particle(b_ko, '이', '가')} 처음 닿음"
        yield _Line("touches", {"en": f"The {a_en} and the {b_en} meet", "ko": ko}, _when_met(two), from_contacts=True)


def _lands(before: Seen) -> Iterator[_Line]:
    """The first thing that comes down on the table and had not stood on it."""
    was = before.case
    if two := next(
        (pair for _, pair in _met(before) if "support" in pair and pair - {"support"} <= set(was.scene.roles)), None
    ):
        [thing] = two - {"support"}
        en, ko = named(was.names, thing).values()
        say = {"en": f"The {en} lands", "ko": f"{with_particle(ko, '이', '가')} 바닥에 닿음"}
        yield _Line("lands", say, _when_met(two), from_contacts=True)


def _met(one: Seen) -> Iterator[tuple[float, set[str]]]:
    """Who touches whom for the first time after the start, and when."""
    if one.run is not None:
        since = one.after_the_start(STOOD)
        yield from ((float(c["t"]), {c["a"], c["b"]}) for c in one.run.contacts if c["t"] > since)


def _when_met(two: set[str]) -> Callable[[Seen], float | None]:
    return lambda one: next((t for t, pair in _met(one) if pair == two), None)


# --- motions, read the same way in the film and in a run ---------------------------------------------


def _time(motion: see.Motion, frame: float) -> float | None:
    return float(np.interp(frame, motion.frame, motion.t)) if np.isfinite(frame) else None


def _moves(motion: see.Motion) -> float | None:
    row = int(see.starts(motion).min())
    return float(motion.t[row]) if row < len(motion.t) else None


def _fallen(motion: see.Motion) -> np.ndarray:
    """(N,) frame in which each thing falls over; NaN: it does not."""
    return see.passes(motion, see.FALLEN)


def _falls(was: Case, shows: see.Motion) -> Iterator[_Line]:
    def count(motion: see.Motion) -> int:
        return int(np.isfinite(_fallen(motion)).sum())

    def end(which: Callable[..., Any], none: float) -> Callable[[Seen], Any]:
        return _of_motion(lambda m: _time(m, which(_fallen(m), initial=none, where=np.isfinite(_fallen(m)))))

    yield _Line("fall", {"en": "Things that fall over", "ko": "쓰러진 물건"}, _of_motion(count), unit="")
    first, fallen = {"en": "The first one falls", "ko": "처음 쓰러짐"}, np.flatnonzero(np.isfinite(_fallen(shows)))
    if len(fallen) == 1:
        en, ko = named(was.names, shows.ids[fallen[0]]).values()
        first = {"en": f"The {en} falls over", "ko": f"{with_particle(ko, '이', '가')} 쓰러짐"}
    yield _Line("first_falls", first, end(np.min, np.inf))
    if len(fallen) != 1:
        yield _Line("last_falls", {"en": "The last one falls", "ko": "마지막으로 쓰러짐"}, end(np.max, -np.inf))


def _bounces(was: Case, shows: see.Motion) -> Iterator[_Line]:
    for i in _most(shows, _rise, HIGH, HIGH_ONES):
        en, ko = named(was.names, i).values()
        say = {"en": f"The {en} bounces back this high", "ko": f"{with_particle(ko, '이', '가')} 튀어 오른 높이"}
        yield _Line(f"bounces:{i}", say, _of_thing(i, _rise), unit="m")


def _travels(was: Case, shows: see.Motion) -> Iterator[_Line]:
    for i in _most(shows, _way, FAR, FAR_ONES):
        en, ko = named(was.names, i).values()
        say = {"en": f"The {en} gets this far", "ko": f"{with_particle(ko, '이', '가')} 간 거리"}
        seen = np.isfinite(shows.pos[:, shows.ids.index(i), 0])
        way = functools.partial(
            _way, since=float(shows.t[seen.argmax()])
        )  # what comes in later has come from somewhere
        yield _Line(f"travels:{i}", say, _unless_out_of_sight(i, way), unit="m")


def _most(shows: see.Motion, what: Callable[[see.Motion, int], float], least: float, count: int) -> list[str]:
    """The things with the most of it. What falls over has lines of its own."""
    upright = np.flatnonzero(np.isnan(_fallen(shows)))
    found = {shows.ids[n]: far for n in upright if (far := what(shows, n)) >= least}
    return sorted(found, key=found.__getitem__, reverse=True)[:count]


def _unless_out_of_sight(i: str, what: Callable[[see.Motion, int], float]) -> Callable[[Seen], Any]:
    """The film does not say what becomes of a thing that has left the picture. A run does."""
    value = _of_thing(i, what)
    return lambda one: None if one.run is None and _of_thing(i, lambda m, n: m.left[n])(one) else value(one)


def _way(motion: see.Motion, n: int, since: float = -np.inf) -> float:
    """m along the table from where a thing was at that time to where it ends."""
    there = np.isfinite(motion.pos[:, n, 0]) & (motion.t >= since - 1e-6)
    return float(np.hypot(*(see.end(as_looked_at(motion))[0][n] - motion.pos[there.argmax(), n])[:2]))


def _rise(motion: see.Motion, n: int) -> float:
    """m that a thing goes up again after it has come down for the first time, over the lowest place that it is ever seen at."""
    high = motion.pos[:, n, 2]
    high = high[np.isfinite(high)]
    down = np.maximum.accumulate(high) - high > DROP
    if not down.any():
        return 0.0
    since = high[down.argmax() :]
    up = np.flatnonzero(np.diff(since) > 0)
    if not len(up):
        return 0.0
    since = since[up[0] :]
    top = np.maximum.accumulate(since)
    again = top - since > AGAIN
    return float(top[again.argmax() if again.any() else -1] - high.min())


def _on_top(motion: see.Motion) -> int:
    """How many things lie on another one at the end, or on something that never moves."""
    (pos, quat), lie = (of(as_looked_at(motion)) for of in (see.end, see.arrangement))
    turned, still = geom.quat_to_mat(quat), np.isfinite(see.rests(motion))
    count = 0
    for n, i in enumerate(motion.ids):
        low = pos[n][2] + min(float((piece @ turned[n].T)[:, 2].min()) for piece in motion.forms[n].pieces)
        on_a_thing = lie[i] != "gone" and not lie[i].endswith("the table")
        count += low > RAISED and not motion.left[n] and (on_a_thing or bool(still[n]))
    return int(count)
