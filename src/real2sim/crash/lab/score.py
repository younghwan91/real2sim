"""How far the small model is from the engine, in millimetres, at the places people look at.

Every run is left out once and asked of the others: where is each part of the car at each time? The same question goes to two simpler ways, so that one
sees what the model is worth: the nearest run as it is, and all runs mixed at equal times, which is what reduced models of crashes
usually do. A run at the border of the settings is not asked for: without it nothing lies around it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np

from ...contract import Structure
from ...contract.crash import STEP as UNIT_M
from .small import Small, between, distinct, kin, placed
from .types import Digest, Setting

PLACES = {  # a word of the page -> groups or parts of the car
    "bumper": ("bumperplastic", "bumper beam"),
    "hood": ("hood",),
    "fenders": ("fenderleft", "fenderright"),
    "windshield": ("windshield",),
    "doors": ("doorfrontouter", "doorfrontouterR"),
    "front wheels": ("tirefrontleft", "tirefrontright"),
    "front rails": ("front rails",),
    "engine": ("engine and gearbox",),
    "firewall": ("firewall",),
}
EACH = 300  # nodes of a place
TIMES = np.arange(0.01, 0.121, 0.01)  # s
BESIDE = 0.1  # `far` below which one run differs from another by chance only

Nodes = Callable[[float], np.ndarray]  # time -> (n, 3) m in the car's own frame at the first touch


def places(car: Structure, rows: np.ndarray) -> dict[str, np.ndarray]:
    """For every place some of its nodes, as rows of a digest."""
    made = {}
    known = set(car.groups) | {part.name for part in car.parts}
    for name, groups in PLACES.items():
        if its := [group for group in groups if group in known]:
            nodes = np.flatnonzero(np.isin(rows, car.nodes_of(car.rows(*its))))
            made[name] = nodes[:: max(1, len(nodes) // EACH)]
    return made


class Way:
    """One way to answer for a setting from some runs, for the nodes `at` of the digests."""

    def __init__(self, car: Structure, runs: list[Digest], at: np.ndarray) -> None:
        self.runs, self.rest = runs, car.nodes[runs[0].rows[at]].astype(np.float64)
        self.move = [its.move[:, at].astype(np.float64) * UNIT_M for its in runs]

    def placed(self, cabin: np.ndarray, move: np.ndarray, first: int | None = None) -> np.ndarray:
        """The nodes, or the `first` ones, that have gone so far from rest in the cabin's frame."""
        return (self.rest[:first] + move) @ cabin[:3, :3].T + cabin[:3, 3]

    def of_run(self, i: int, t: float) -> np.ndarray:
        """Where a run itself has the nodes."""
        its = self.runs[i]
        row = np.interp(t, its.t, np.arange(len(its.t)))
        low = min(int(row), len(its.t) - 2)
        here, there = (self.placed(its.cabin[k], self.move[i][k]) for k in (low, low + 1))
        return (1 - row + low) * here + (row - low) * there

    def mixed(self, terms: dict[tuple[int, int], float]) -> np.ndarray:
        """(n, 3) m, the ways of the nodes in the cabin, from the rows of the runs that `Crash.terms` names."""
        return sum(weight * self.move[i][row] for (i, row), weight in terms.items())


def nearest(way: Way, small: Small, setting: Setting) -> Nodes:
    """The run whose setting is nearest, as it is."""
    known = [run.setting for run in small.runs]
    family = kin(known, setting)
    far = np.linalg.norm(placed([known[i] for i in family]) - placed([setting]), axis=1)
    return lambda t: way.of_run(family[int(np.argmin(far))], t)


def at_equal_times(way: Way, small: Small, setting: Setting) -> Nodes:
    """All runs mixed at the same time, with the same weights as ours."""
    family = kin([run.setting for run in small.runs], setting)
    weights, _ = small.weights(family, setting)
    return lambda t: sum(weight * way.of_run(i, t) for i, weight in zip(family, weights))


def ours(way: Way, small: Small, setting: Setting) -> Nodes:
    """The small model: the cabin at equal times, the shape at equal ways of it."""
    crash = small.at(setting)
    return lambda t: way.placed(crash.cabin(t), way.mixed(crash.terms(t)))


WAYS = {"nearest run": nearest, "mixed at equal times": at_equal_times, "small model": ours}


def errors(car: Structure, runs: dict[str, Digest], checks: tuple[str, ...] = ()) -> dict[str, Any]:
    """`left_out`: the checks, and every other run that lies among the rest, asked of the rest. `off`: what a number, or a place on the car, may be off: beside a
    run, which is chance or another reading of the car, and what comes to it where no run says anything (`far` 1), less in the measure of `far`; None
    as long as only runs beside each other were asked."""
    asked = {}
    for name, truth in runs.items():
        others = [its for other, its in runs.items() if other != name]
        known = [its.setting for its in others]
        if between(truth.setting, known) or (name in checks and kin(known, truth.setting)):
            asked[name] = off(car, truth, others)
    beside = [its for its in asked.values() if its["far"] < BESIDE]
    away = {name: its for name, its in asked.items() if its["far"] >= BESIDE and not its["split"]}
    away = [its for name, its in away.items() if name in checks] or list(away.values())
    names = sorted(set().union(*(its["numbers"] for its in [*beside, *away])))
    return {
        "left_out": asked,
        "off": {name: _grows(name, beside, away) for name in names},
        "times_ms": (TIMES * 1000).round().astype(int).tolist(),
    }


def _grows(name: str, beside: list[dict], away: list[dict]) -> list[float | None]:
    """[a, b] of an error that is the root of a^2 + (b far)^2: a from the runs that stand beside another one, b from those that do not."""
    beside, away = ([its for its in some if name in its["numbers"]] for some in (beside, away))
    chance = float(np.mean([its["numbers"][name] ** 2 for its in beside])) if beside else 0.0
    grown = [max(its["numbers"][name] ** 2 - chance, 0.0) / its["far"] ** 2 for its in away]
    return [round(float(np.sqrt(chance)), 5), round(float(np.sqrt(np.mean(grown))), 5) if grown else None]


def off(car: Structure, truth: Digest, others: list[Digest], more: dict[str, Nodes] | None = None) -> dict[str, Any]:
    """How far each way is from one run when it knows only the others. `more`: what somebody else answers for the nodes `asked_for`."""
    at = places(car, truth.rows)
    every = asked_for(car, truth.rows)
    ends = np.cumsum([0, *(len(rows) for rows in at.values())])
    others = distinct(others)
    small, way, true = Small(others), Way(car, others, every), Way(car, [truth], every)
    times = TIMES[TIMES < truth.t[-1]]
    crash, itself = small.at(truth.setting), Small([truth]).at(truth.setting).numbers()
    made = {}
    for kind, nodes in ({name: its(way, small, truth.setting) for name, its in WAYS.items()} | (more or {})).items():
        far = np.array([np.linalg.norm(nodes(t) - true.of_run(0, t), axis=1) for t in times]) * 1e3
        made[kind] = {
            place: [round(float(np.median(row[a:b])), 1) for row in far] for place, a, b in zip(at, ends, ends[1:])
        }
    numbers = {key: abs(value - itself[key]) for key, value in crash.numbers().items() if key in itself}
    last = min(len(times) - 1, int(np.searchsorted(times, crash.stopped)))
    numbers["car"] = float(np.median([rows[last] for rows in made["small model"].values()])) / 1e3
    return {
        "setting": asdict(truth.setting),
        "far": round(crash.far, 3),
        "split": crash.split,
        "ways_mm": made,
        "numbers": {key: round(value, 4) for key, value in numbers.items()},
    }


def asked_for(car: Structure, rows: np.ndarray) -> np.ndarray:
    """All nodes of `places`, one place after the other."""
    return np.concatenate(list(places(car, rows).values()))
