"""How far the small model is from the engine, in millimetres, at the places people look at.

Every run is left out once and asked of the others: where is each part of the car at each time? The same question goes to two simpler ways, so that one
sees what the model is worth: the nearest run as it is, and all runs mixed at equal times, which is what reduced models of crashes
usually do. A run at the border of the settings is not asked for, because the page does not go beyond them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import numpy as np

from ...contract import Structure
from ...contract.crash import STEP as UNIT_M
from .small import FAMILY, Small, between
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

Nodes = Callable[[float], np.ndarray]  # time -> (n, 3) m in the car's own frame at the first touch


def places(car: Structure, rows: np.ndarray) -> dict[str, np.ndarray]:
    """For every place some of its nodes, as rows of a digest."""
    made = {}
    known = set(car.groups) | {part.name for part in car.parts}
    for name, groups in PLACES.items():
        if its := [group for group in groups if group in known]:
            nodes = np.searchsorted(rows, car.nodes_of(car.rows(*its)))
            made[name] = nodes[:: max(1, len(nodes) // EACH)]
    return made


class Way:
    """One way to answer for a setting from some runs, for the nodes `at` of the digests."""

    def __init__(self, car: Structure, runs: list[Digest], at: np.ndarray) -> None:
        self.runs, self.rest = runs, car.nodes[runs[0].rows[at]].astype(np.float64)
        self.move = [its.move[:, at].astype(np.float64) * UNIT_M for its in runs]

    def _placed(self, cabin: np.ndarray, move: np.ndarray) -> np.ndarray:
        return (self.rest + move) @ cabin[:3, :3].T + cabin[:3, 3]

    def of_run(self, i: int, t: float) -> np.ndarray:
        """Where a run itself has the nodes."""
        its = self.runs[i]
        row = np.interp(t, its.t, np.arange(len(its.t)))
        low = min(int(row), len(its.t) - 2)
        share = row - low
        return (1 - share) * self._placed(its.cabin[low], self.move[i][low]) + share * self._placed(
            its.cabin[low + 1], self.move[i][low + 1]
        )


def nearest(way: Way, small: Small, setting: Setting) -> Nodes:
    """The run whose setting is nearest, as it is."""
    axes = [name for name in small.reach if FAMILY[setting.obstacle] != "pole" or name != "overlap"]
    far = [
        sum(((getattr(run.setting, name) - getattr(setting, name)) / small.reach[name]) ** 2 for name in axes)
        + 1e6 * (FAMILY[run.setting.obstacle] != FAMILY[setting.obstacle])
        for run in small.runs
    ]
    return lambda t: way.of_run(int(np.argmin(far)), t)


def at_equal_times(way: Way, small: Small, setting: Setting) -> Nodes:
    """All runs mixed at the same time, with the same weights as ours."""
    family = [i for i, run in enumerate(small.runs) if FAMILY[run.setting.obstacle] == FAMILY[setting.obstacle]]
    weights, _ = small.weights(family, setting)
    return lambda t: sum(weight * way.of_run(i, t) for i, weight in zip(family, weights))


def at_equal_ways(way: Way, small: Small, setting: Setting) -> Nodes:
    """The small model."""
    crash = small.at(setting)

    def nodes(t: float) -> np.ndarray:
        terms = crash.terms(t)
        cabin = sum(weight * way.runs[i].cabin[row] for (i, row), weight in terms.items())
        return way._placed(cabin, sum(weight * way.move[i][row] for (i, row), weight in terms.items()))

    return nodes


WAYS = {"nearest run": nearest, "mixed at equal times": at_equal_times, "mixed at equal ways": at_equal_ways}


def errors(car: Structure, runs: dict[str, Digest], checks: tuple[str, ...] = ()) -> dict[str, Any]:
    """`left_out`: every run that lies among the others, asked of the others. `off`: what a number, or a place on the car, may be off where a run
    says nothing (`far` 1); so far as the runs do say something it is less in the same measure."""
    asked = {
        name: _asked(car, runs, name)
        for name in runs
        if between(runs[name].setting, [its.setting for other, its in runs.items() if other != name])
    }
    counted = {name: its for name, its in asked.items() if not checks or name in checks} or asked
    off = (
        {
            name: round(
                float(np.sqrt(np.mean([(its["numbers"][name] / its["far"]) ** 2 for its in counted.values()]))), 4
            )
            for name in ("shorter", "hardest", "feet", "stopped", "car")
        }
        if counted
        else {}
    )
    return {"left_out": asked, "off": off, "times_ms": (TIMES * 1000).round().astype(int).tolist()}


def _asked(car: Structure, runs: dict[str, Digest], name: str) -> dict[str, Any]:
    """How far each way is from one run when it knows only the others."""
    truth, others = runs[name], [its for other, its in runs.items() if other != name]
    at = places(car, truth.rows)
    every = np.concatenate(list(at.values()))
    ends = np.cumsum([0, *(len(rows) for rows in at.values())])
    small, way, true = Small(others), Way(car, others, every), Way(car, [truth], every)
    times = TIMES[TIMES < truth.t[-1]]
    crash, itself = small.at(truth.setting), Small([truth]).at(truth.setting)
    made = {}
    for kind, answer in WAYS.items():
        nodes = answer(way, small, truth.setting)
        off = np.array([np.linalg.norm(nodes(t) - true.of_run(0, t), axis=1) for t in times]) * 1e3
        made[kind] = {
            place: [round(float(np.median(row[a:b])), 1) for row in off] for place, a, b in zip(at, ends, ends[1:])
        }
    numbers = {key: abs(value - itself.numbers()[key]) for key, value in crash.numbers().items()}
    last = min(len(times) - 1, int(np.searchsorted(times, crash.stopped)))
    numbers["car"] = float(np.median([rows[last] for rows in made["mixed at equal ways"].values()])) / 1e3
    return {
        "setting": asdict(truth.setting),
        "far": round(crash.far, 3),
        "ways_mm": made,
        "numbers": {key: round(value, 4) for key, value in numbers.items()},
    }
