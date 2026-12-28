"""A computed crash into a pole against the instruments of the real one: is it worth more than a guess without computing? See `gates-crash-pole.toml`."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ...contract import Course, Impact, Refused, Structure, geom
from ...evaluate import gates
from . import channels
from .lab import BEFORE, DT

FILE = "gates-crash-pole.toml"
TOUCHED = 0.0004  # s after its trigger the car of test 5677 touched the wall, as `crash.camera.solve` found it
DOOR, ENDS = (
    "doorfrontouter",
    ((0.9, 1.0), (0.0, 0.35)),
)  # the left one, and m above the floor: the upper and the lower end of its front edge

TITLES = {
    "ahead": "lost ahead below the rear seat, km/h",
    "turn": "turned to the left, degrees",
    "aside": "gained to the left, km/h",
    "engine": "lost ahead by the engine, km/h",
    "force": "force on the pole, kN",
}
UNITS = {"ahead": (3.6, "km/h"), "turn": (float(np.degrees(1)), "degrees"), "aside": (3.6, "km/h"), "engine": (3.6, "km/h"), "force": (1e-3, "kN"), "door": (1e3, "mm")}  # fmt: skip
# What the instruments add up to, by the name of a line, on one clock from `BEFORE` the touch on
Sums = dict[str, np.ndarray]
Pair = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class Rules:
    span_s: tuple[float, float]
    clock_s: float
    speed_class: float
    force_class: float
    seats_apart_m: float
    door_least_m: float
    other_door_m: tuple[float, float]
    channels: dict

    @classmethod
    def read(cls, file: str = FILE) -> Rules:
        table = tomllib.loads((gates.FOLDER / file).read_text())["clip"]
        return cls(**{f.name: table[f.name] for f in fields(cls)})


@dataclass(frozen=True)
class Seen:
    """What the instruments of one crash say."""

    sums: Sums
    agrees: float  # -1 to 1: how the car turns by the sensors ahead against how it does by those across. Below 0 one of them counts the other way round


def opened(file: str = FILE) -> dict:
    """What picture 1 of the sealed film says of the set-up, and which courses are computed for it."""
    return tomllib.loads((gates.FOLDER / file).read_text())["opened"]


def left(impact: Impact, car: Structure) -> float:
    """m, how far to the left of the car's middle the axis of the pole passes its front axle, along the way of the car."""
    pole, own = np.asarray(impact.obstacle.T_world), geom.invert(np.asarray(impact.T_world_car))
    axis = geom.transform(own, pole[:3, 3] + pole[:3, 0] * impact.obstacle.size_m[0] / 2)
    way, axle = own[:3, :3] @ impact.ahead(), max(axle.place[0] for axle in car.axles)
    return float(axis[1] + (axle - axis[0]) / way[0] * way[1])


def told_right(course: Course, car: Structure, left_mm: float, turned_deg: float) -> None:
    """Refuses a course whose engine was told another place of the pole or another turn of the car."""
    its = course.impact if course.told else None
    if its is None or its.obstacle.kind != "pole":
        raise Refused("other_place", "the engine was told of no pole")
    had = left(its, car) * 1e3, float(np.degrees(its.askew))
    if abs(had[0] - left_mm) > 2 or abs(had[1] - turned_deg) > 0.05:
        why = f"the engine was told {had[0]:.0f} mm at the front axle and {had[1]:.2f} degrees"
        raise Refused("other_place", f"{why}, and not {left_mm} and {turned_deg}")


def _clock(rules: Rules) -> np.ndarray:
    """(M,) s after the touch, every `DT`."""
    return np.arange(round(-BEFORE / DT), round(rules.span_s[1] / DT) + 200) * DT


def _span(rules: Rules) -> np.ndarray:
    t = _clock(rules)
    return (t >= rules.span_s[0]) & (t <= rules.span_s[1])


def _sum(x: np.ndarray, rules: Rules) -> np.ndarray:
    """What an acceleration adds up to since the touch."""
    v = np.cumsum(channels.low_pass(np.nan_to_num(x), DT, rules.speed_class)) * DT
    return np.where(np.isfinite(x), v - v[np.searchsorted(_clock(rules), 0.0)], np.nan)


def _seen(
    ahead: Pair, across: Pair, apart: float, middle: np.ndarray, engine: np.ndarray, force: np.ndarray, rules: Rules
) -> Seen:
    """`ahead`, `across`: m/s^2 at the left and at the right end of the cross-member below the rear seat, `middle` across at the centre of gravity, to the
    left. That lies ahead of the seat, so when the car turns to its left it gains more to the left than the seat does."""
    left, right = (_sum(x, rules) for x in ahead)
    aside, turning = _sum(middle, rules), (right - left) / apart
    more, span = aside - np.mean([_sum(x, rules) for x in across], 0), _span(rules)
    turned = np.cumsum(np.nan_to_num(turning)) * DT
    return Seen(
        {
            "ahead": (left + right) / 2,
            "turn": np.where(np.isfinite(turning), turned - turned[np.searchsorted(_clock(rules), 0.0)], np.nan),
            "aside": aside,
            "engine": _sum(engine, rules),
            "force": np.where(
                np.isfinite(force), channels.low_pass(np.nan_to_num(force), DT, rules.force_class), np.nan
            ),
        },
        float(np.corrcoef(turning[span], more[span])[0, 1]) if turning[span].any() and more[span].any() else 0.0,
    )


def measured(path: Path, touch: float, rules: Rules) -> Seen:
    """A test of the laboratory in question, by the numbers of its channels. `touch`: s after the trigger. Across it counts to the right."""
    given, its, t = {c.number: c for c in channels.read(path)}, rules.channels, _clock(rules) + touch
    at = lambda number, right=np.nan: np.interp(t, given[number].t, given[number].x, right=right)
    force = np.sum([at(number, 0.0) for number in its["pole"]], 0)
    force *= np.sign(force.sum())  # which way a cell counts is for the laboratory to say
    ahead, across = ((at(its[f"seat_left_{axis}"]), at(its[f"seat_right_{axis}"])) for axis in "xy")
    across = (-across[0], -across[1])
    return _seen(ahead, across, rules.seats_apart_m, -at(its["middle_y"]), at(its["engine_top_x"]), force, rules)


def names(path: Path, rules: Rules) -> list[str]:
    """What the laboratory calls the channels that are read, so that everybody can see whether the numbers mean the right ones."""
    given = {c.number: c.name for c in channels.read(path)}
    return [f"{role} is channel {n}, {given[n]}" for role, n in rules.channels.items() if role != "pole"]


SHORT = 0.001  # s: so much may be missing at the end of a course
ASKED = [f"accel:{name}" for name in ("left_rear_seat:x", "right_rear_seat:x", "left_rear_seat:y", "right_rear_seat:y", "cg:y", "engine_top:x")] + ["wall_force_x"]  # fmt: skip


def computed(course: Course, car: Structure, rules: Rules) -> Seen:
    if missing := [name for name in ASKED if name not in course.signals]:
        raise Refused("no_signal", f"the course says nothing of {', '.join(missing)}")
    t = _clock(rules)
    apart = abs(car.nodes[car.sensors["left_rear_seat"], 1] - car.nodes[car.sensors["right_rear_seat"], 1])
    at = lambda name: np.interp(t, *course.signals[name].astype(float), left=0.0, right=np.nan)
    ahead, across = ((at(f"accel:left_rear_seat:{axis}"), at(f"accel:right_rear_seat:{axis}")) for axis in "xy")
    return _seen(ahead, across, float(apart), at("accel:cg:y"), at("accel:engine_top:x"), at("wall_force_x"), rules)


def guessed(wall: Path, rules: Rules) -> Sums:
    """What somebody would say who knows test 5677 and computes nothing: it goes as against the wall, and neither turns nor goes aside."""
    given, t = channels.read(wall), _clock(rules) + TOUCHED
    at = lambda words: np.interp(t, (c := channels.one(given, words)).t, c.x)
    force = -np.sum([np.interp(t, c.t, c.x) for c in given if c.name.startswith("BARRIER FORCE")], 0)
    ahead = (at("LEFT REAR SEAT CROSSMEMBER X") + at("RIGHT REAR SEAT CROSSMEMBER X")) / 2
    still = 0 * t
    return _seen((ahead, ahead), (still, still), 1.0, still, at("TOP OF ENGINE X"), force, rules).sums


def compare(real: Sums, made: Sums, guess: Sums, rules: Rules) -> dict[str, float | None]:
    """How wrong `made` is over how wrong the guess is, and how wrong that is in its unit. None where the real instrument had failed all along, or where
    `made` ends more than `SHORT` before it."""
    span, out = _span(rules), {}
    for name, truth in real.items():
        asked = span & np.isfinite(truth)
        good = asked & np.isfinite(made[name])
        enough = good.any() and (asked & ~good).sum() * DT <= SHORT
        off = [float(np.sqrt(np.mean((its[name] - truth)[good] ** 2))) for its in (made, guess)] if enough else None
        out[f"pole/{name}_share"] = off and off[0] / off[1]
        out[f"pole/{name}_guess_off"] = off and off[1] * UNITS[name][0]
    return out


def door(real: Sequence[float | None], made: Sequence[float | None], rules: Rules) -> dict[str, float | None]:
    """The same for how far the left door was pushed back, m, at the upper and at the lower end of its front edge."""
    off = lambda a, b: float(np.sqrt(np.mean((np.array(a) - np.array(b)) ** 2)))
    if None in real:
        return {"pole/door_share": None, "pole/door_guess_off": None}
    wrong = max(off(real, (0.0, 0.0)), rules.door_least_m)
    return {"pole/door_share": None if None in made else off(made, real) / wrong, "pole/door_guess_off": wrong * 1e3}


def guess_off(numbers: Mapping[str, float | None]) -> dict[str, str]:
    """{line: how far off the guess is, in its unit}, of those of which it is known."""
    known = {name: x for name in UNITS if (x := numbers[f"pole/{name}_guess_off"]) is not None}
    return {f"pole/{name}_share": f"{x:.3g} {UNITS[name][1]}" for name, x in known.items()}


def neighbours(
    counted: Mapping[str, float | None], near: Mapping[int, Mapping[str, float | None]], most: float
) -> dict[str, str]:
    """{line: what the courses with the pole a little nearer and farther score, and whether the line hangs on that}. `near`: {mm: their numbers}."""
    out = {}
    for name in (f"pole/{line}_share" for line in UNITS):
        known = {mm: its[name] for mm, its in near.items() if its[name] is not None}
        said = "".join(f"; with the pole at {mm} mm {x:.3g}" for mm, x in known.items())
        if counted[name] is not None and any(abs(x - counted[name]) > most for x in known.values()):
            said += ". This line tells more about the place of the pole than about the model of the car"
        out[name] = said
    return out


def curves(sums: Mapping[str, Sums], rules: Rules) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """{title: {who: (ms after the touch, value)}}, for the sheet."""
    t = _clock(rules) * 1e3
    return {
        title: {who: (t, its[name] * UNITS[name][0]) for who, its in sums.items()} for name, title in TITLES.items()
    }
