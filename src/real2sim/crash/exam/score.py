"""All numbers of one course, under the names that the lines of `gates-crash.toml` use."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ...contract import Camera, Course, Impact, Refused, Structure, Tracks
from . import after, film, lab, places, run
from .rules import Rules

Numbers = dict[str, float | None]


@dataclass(frozen=True)
class Given:
    """What is compared."""

    car: Structure
    course: Course
    impact: Impact
    camera: Camera
    tracks: Tracks
    channels: Path | None  # None: no instruments, the film alone
    rules: Rules

    @property
    def trigger(self) -> float:
        """0 s of the channels on the clock of the clip."""
        return float(self.camera.t[self.rules.trigger_picture - 1])

    def check(self) -> None:
        if self.impact.touch_s is None:
            raise Refused(
                "no_touch", "nobody has found the first touch in this film, so nobody knows when both crashes begin"
            )
        if self.camera.t.shape != self.tracks.t.shape or not np.allclose(self.camera.t, self.tracks.t):
            raise Refused("other_clip", "camera and targets have different clocks")
        if not self.camera.metric:
            raise Refused("no_scale", "the camera is not in metres")


@dataclass(frozen=True)
class At:
    """Everything that asks when the touch was, worked out for one moment of it."""

    touch: float  # s after the trigger
    numbers: Numbers
    seen: places.Seen
    way: film.Way
    real: lab.Record | None
    made: lab.Record


def at(given: Given, touch: float) -> At:
    """`touch`: s on the clock of the clip. This one number says when both crashes begin; nothing is shifted to fit."""
    rules, speed = given.rules, given.impact.speed.value
    seen = places.follow(given.car, given.course, given.impact, given.camera, given.tracks, touch)
    way, made = film.way(seen), lab.computed(given.course, given.car, given.impact, rules)
    real = given.channels and lab.measured(given.channels, touch - given.trigger, speed, rules)
    numbers = _named("film", film.compare(seen, rules)) | {"film/clock_off_ms": film.best_clock(way) * 1e3}
    if real:
        numbers |= _named("lab", lab.compare(real, made, rules))
    if changed := lab.change_of_speed(made, lab.SEATS[0]) if lab.SEATS[0] in made.speed else None:
        numbers |= {"crash/change_of_speed_kmh": changed[0] * 3.6, "crash/separation_ms": changed[1] * 1e3}
    return At(touch - given.trigger, numbers, seen, way, real, made)


READ = {
    "crash/six_rms_mm": 2.0,
    "crash/most_off_mm": 5.0,
    "film/bonnet_rms_mm": 10.0,
    "film/outline_before_mm": 10.0,
    "film/outline_rms_mm": 10.0,
}  # by a tape measure, and off a soft edge in a picture


def sigmas(given: Given, clocks: Sequence[tuple[At, Numbers]]) -> Numbers:
    """How sure each number is, 1 sigma: by how much it changes when the touch, the scale of the camera or the instruments are wrong by theirs.
    `clocks`: as the touch was found, one sigma earlier and one later, each with all of its numbers."""
    (here, numbers), *others = clocks
    wrong = [[its for _, its in others]]
    longer = lambda by: replace(here.seen, real=here.seen.real * (1 + by * given.camera.scale_sigma))
    wrong.append([_named("film", film.compare(longer(by), given.rules)) for by in (-1, 1)])
    if here.real:
        wrong.append([_named("lab", lab.compare(lab.misread(here.real, by), here.made, given.rules)) for by in (-1, 1)])
    out: Numbers = {}
    for name, value in numbers.items():
        if value is None or name.startswith("run/"):  # what a computation says of itself has no error of reading
            continue
        moved = [
            max((abs(its[name] - value) for its in pair if its.get(name) is not None), default=0.0) for pair in wrong
        ]
        out[name] = float(np.sqrt(sum(m**2 for m in moved) + READ.get(name, 0.0) ** 2))
    return out


def measured(given: Given, here: At) -> Numbers:
    """The real crash's own numbers, for whoever wants to know what is meant."""
    if here.real is None:
        return {}
    out: Numbers = {}
    for side, sensor in zip(("left", "right"), lab.SEATS):
        lost, when = lab.change_of_speed(here.real, sensor) or (None, None)
        out |= {f"change_of_speed_{side}_kmh": lost and lost * 3.6, f"separation_{side}_ms": when and when * 1e3}
    out |= {f"force_share_{name.replace(' ', '_')}": x for name, x in lab.shares(here.real, given.rules).items()}
    return out | {
        "force_peak_kn": float(np.nanmax(here.real.force)) / 1e3,
        "force_end_ms": _ms(lab.free(here.real, given.rules.quiet_n)),
    }


def _ms(t: float | None) -> float | None:
    return None if t is None else t * 1e3


def always(given: Given) -> Numbers:
    """The numbers that do not ask when the touch was."""
    made = lab.computed(given.course, given.car, given.impact, given.rules)
    return _named("crash", after.compare(given.car, given.course, given.rules)) | _named(
        "run", run.compare(given.car, given.course, made)
    )


def others(given: Given, here: At, second: Path | None) -> tuple[dict[str, lab.Record], dict[str, Numbers]]:
    """What the makers' own run and a second real car score by the same code: their instruments against those of this test, and the way of
    their cabin along the floor against the way in the film."""
    if here.real is None:
        return {}, {}
    rules, records = given.rules, {"makers": lab.published(given.impact.speed.value)}
    if second:
        records["second"] = lab.measured(second, here.touch - rules.second_later_s, rules.second_kmh / 3.6, rules)
    return records, {who: _beside(here, record, rules) for who, record in records.items()}


def _beside(here: At, record: lab.Record, rules: Rules) -> Numbers:
    known = np.isfinite(record.way)
    made = np.interp(here.way.t, record.t[known], record.way[known], right=np.nan)
    of_way = film.of_way(film.Way(here.way.t, here.way.real, made), rules)
    return _named("film", of_way) | _named("lab", lab.compare(here.real, record, rules))


def _named(area: str, numbers: Numbers) -> Numbers:
    return {f"{area}/{name}": value for name, value in numbers.items()}
