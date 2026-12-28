"""A computed crash into a pole against the instruments of the real one: is it worth more than a guess without computing? See `gates-crash-pole.toml`."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from ...contract import Course, Structure
from ...evaluate import gates
from . import after, channels
from .lab import BEFORE, DT

FILE = "gates-crash-pole.toml"
TOUCHED = 0.0004  # s after its trigger the car of test 5677 touched the wall, as `crash.camera.solve` found it
ACROSS = np.arange(-0.80, 0.81, 0.02)  # m, where the tape measure is held

TITLES = {
    "ahead": "lost ahead below the rear seat, km/h",
    "turn": "turned to the left, degrees",
    "aside": "gained to the left, km/h",
    "engine": "lost ahead by the engine, km/h",
    "force": "force on the pole, kN",
}
# What the instruments add up to, by the name of a line, on one clock from `BEFORE` the touch on
Sums = dict[str, np.ndarray]


@dataclass(frozen=True)
class Rules:
    span_s: tuple[float, float]
    clock_s: float
    speed_class: float
    force_class: float
    sills_apart_m: float
    crush_guess_m: float
    crush_least_m: float
    channels: dict

    @classmethod
    def read(cls, file: str = FILE) -> Rules:
        table = tomllib.loads((gates.FOLDER / file).read_text())["clip"]
        return cls(**{f.name: table[f.name] for f in fields(cls)})


def _clock(rules: Rules) -> np.ndarray:
    """(M,) s after the touch, every `DT`."""
    return np.arange(round(-BEFORE / DT), round(rules.span_s[1] / DT) + 200) * DT


def _sum(x: np.ndarray, t: np.ndarray, rules: Rules) -> np.ndarray:
    """What an acceleration adds up to since the touch."""
    v = np.cumsum(channels.low_pass(np.nan_to_num(x), DT, rules.speed_class)) * DT
    return np.where(np.isfinite(x), v - v[np.searchsorted(t, 0.0)], np.nan)


def _sums(
    left: np.ndarray,
    right: np.ndarray,
    apart: float,
    aside: np.ndarray,
    engine: np.ndarray,
    force: np.ndarray,
    rules: Rules,
) -> Sums:
    t = _clock(rules)
    left, right = _sum(left, t, rules), _sum(right, t, rules)
    turned = np.cumsum((right - left) / apart) * DT
    return {
        "ahead": (left + right) / 2,
        "turn": turned - turned[np.searchsorted(t, 0.0)],
        "aside": _sum(aside, t, rules),
        "engine": _sum(engine, t, rules),
        "force": channels.low_pass(force, DT, rules.force_class),
    }


def measured(path: Path, touch: float, rules: Rules) -> Sums:
    """The pole test, by the numbers of its channels. `touch`: s after the trigger."""
    given, its, t = {c.number: c for c in channels.read(path)}, rules.channels, _clock(rules) + touch
    at = lambda number, right=np.nan: np.interp(t, given[number].t, given[number].x, right=right)
    force = np.sum([at(number, 0.0) for number in its["pole"]], 0)
    force *= np.sign(force.sum())  # which way a cell counts is for the laboratory to say
    engine = np.mean([at(number) for number in its["engine_x"]], 0)
    return _sums(
        at(its["sill_left_x"]), at(its["sill_right_x"]), rules.sills_apart_m, at(its["middle_y"]), engine, force, rules
    )


def computed(course: Course, car: Structure, rules: Rules) -> Sums:
    t = _clock(rules)
    apart = abs(car.nodes[car.sensors["left_rear_seat"], 1] - car.nodes[car.sensors["right_rear_seat"], 1])
    at = lambda name: np.interp(t, *course.signals[name].astype(float), left=0.0, right=np.nan)
    engine = (at("accel:engine_top:x") + at("accel:engine_bottom:x")) / 2
    left, right = at("accel:left_rear_seat:x"), at("accel:right_rear_seat:x")
    return _sums(left, right, float(apart), at("accel:cg:y"), engine, np.nan_to_num(at("wall_force_x")), rules)


def guessed(wall: Path, rules: Rules) -> Sums:
    """What somebody would say who knows test 5677 and computes nothing: it goes as against the wall, and neither turns nor goes aside."""
    given, t = channels.read(wall), _clock(rules) + TOUCHED
    at = lambda words: np.interp(t, (c := channels.one(given, words)).t, c.x)
    force = -np.sum([np.interp(t, c.t, c.x) for c in given if c.name.startswith("BARRIER FORCE")], 0)
    ahead = (at("LEFT REAR SEAT CROSSMEMBER X") + at("RIGHT REAR SEAT CROSSMEMBER X")) / 2
    return _sums(ahead, ahead, 1.0, 0 * t, at("TOP OF ENGINE X"), force, rules)


def compare(real: Sums, made: Sums, guess: Sums, rules: Rules) -> dict[str, float | None]:
    """How wrong the computed crash is, over how wrong the guess is. None where the real instrument had failed all along or the course has ended."""
    t = _clock(rules)
    span, out = (t >= rules.span_s[0]) & (t <= rules.span_s[1]), {}
    for name, truth in real.items():
        good = span & np.isfinite(truth)
        off = (
            [np.sqrt(np.mean((its[name] - truth)[good] ** 2)) for its in (made, guess)]
            if good.sum() > 100
            else [np.nan]
        )
        out[f"pole/{name}_share"] = float(off[0] / off[1]) if np.isfinite(off).all() else None
    return out


def curves(sums: dict[str, Sums], rules: Rules) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """{title: {who: (ms after the touch, value)}}, for the sheet."""
    t, units = _clock(rules) * 1e3, {"ahead": 3.6, "turn": np.degrees(1), "aside": 3.6, "engine": 3.6, "force": 1e-3}
    return {title: {who: (t, its[name] * units[name]) for who, its in sums.items()} for name, title in TITLES.items()}


def crush(car: Structure, course: Course, record_m: float, rules: Rules) -> dict[str, float | None]:
    """The largest static crush across the front against the record's, over how wrong the guess is."""
    shorter = after.shorter(car, course)
    most = max((x for y in ACROSS if (x := shorter(float(y))) is not None), default=None)
    if most is None:
        return {"pole/crush_mm": None, "pole/crush_share": None}
    wrong = max(abs(rules.crush_guess_m - record_m), rules.crush_least_m)
    return {"pole/crush_mm": most * 1e3, "pole/crush_share": abs(most - record_m) / wrong}
