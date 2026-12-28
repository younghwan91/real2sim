"""The small model: any crash as a weighted sum of the computed ones, in the time it takes to draw a picture.

Runs are laid over each other at equal ways of the cabin, not at equal times: how the front is folded depends mostly on how far the obstacle has come.
Where a slow run has ended, the faster ones go on alone from there. When it is where, follows from the work that the front takes up on the
way: the cabin stands still when its speed is used up; a heavier car goes farther against the same force. The weights are those of kriging over the settings of the page, for something that changes
about evenly with them and smoothly around that.

`web/model.js` does the same sums in the browser; `tests/crash_lab` holds both to the same numbers. This one is for asking how good it is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .digest import HZ
from .types import Digest, Setting

STEP = 0.002  # m between two rows of the tables over the way
LEAST = 1e-3  # a weight below this is none
SHARES = np.linspace(0, 1, 51)  # of the way until the standstill
OVER_M, OVER_S = 0.04, 0.004  # in which what brakes the cabin goes over from the runs that have ended to the others
FAMILY = {"wall": "wall", "block": "wall", "pole": "pole"}  # a wall is a block that all of the front hits
AXES = ("speed_mps", "overlap", "thickness")
REACH = {"speed_mps": 14.0, "overlap": 0.35, "thickness": 0.6}  # how far a run tells something about others


class Run:
    """One computed crash, with what it does as tables over the way of its cabin."""

    def __init__(self, its: Digest) -> None:
        self.its, self.setting = its, its.setting
        self.top, self.stopped = float(its.way[its.stop]), float(its.t[its.stop])
        self.ways = np.minimum(np.arange(int(self.top / STEP) + 2) * STEP, self.top)
        ahead = its.curves["ahead"][: int(self.stopped * HZ) + 1]
        self.when = np.interp(self.ways, np.r_[ahead, self.top], np.r_[np.arange(len(ahead)) / HZ, self.stopped])
        speed = self.at_way("speed", self.ways)
        self.taken = (speed[0] ** 2 - speed**2) / (speed[0] ** 2 - speed[-1] ** 2) * its.setting.speed_mps**2 / 2
        # By how much later the cabin is somewhere than the sums make it: at the end it is so slow that little is much
        ways, when, _ = _to_the_standstill(its.setting.speed_mps, self.taken_at, [self.top])
        reckoned = np.interp(SHARES[1:] * ways[-1], ways, when)
        self.later = np.r_[1.0, np.interp(SHARES[1:] * self.top, self.ways, self.when) / reckoned]

    def taken_at(self, way: np.ndarray | float) -> np.ndarray:
        """J per kg that the front has taken up by then: at the standstill all there was."""
        return np.interp(way, self.ways, self.taken)

    def at_way(self, name: str, way: np.ndarray | float) -> np.ndarray:
        return self._curve(name, np.interp(way, self.ways, self.when))

    def at_after(self, name: str, after: np.ndarray | float) -> np.ndarray:
        return self._curve(name, self.stopped + after)

    def _curve(self, name: str, t: np.ndarray | float) -> np.ndarray:
        values = self.its.curves[name]
        return np.interp(np.asarray(t) * HZ, np.arange(len(values)), values)

    def row_at(self, way: float) -> float:
        """The row of the digest, with a fraction, in which the cabin had gone so far."""
        return float(np.interp(way, self.its.way[: self.its.stop + 1], np.arange(self.its.stop + 1)))

    def row_after(self, after: float) -> float:
        return max(float(self.its.stop), float(np.interp(self.stopped + after, self.its.t, np.arange(len(self.its.t)))))


@dataclass
class Stretch:
    """A part of the way, up to where the next run ends, with the runs that come so far and how much each counts."""

    begin: float
    end: float
    runs: list[int]
    weights: np.ndarray
    far: float


class Small:
    def __init__(self, runs: list[Digest], reach: dict[str, float] | None = None) -> None:
        self.runs, self.reach = [Run(its) for its in runs], reach or REACH

    def weights(self, among: list[int], setting: Setting) -> tuple[np.ndarray, float]:
        """How much each of these runs counts at a setting, and how far they are from it, see `weigh`."""
        weights, far = weigh(placed([self.runs[i].setting for i in among], self.reach), placed([setting], self.reach))
        return weights[0], float(far[0])

    def at(self, setting: Setting) -> Crash:
        return Crash(self, setting)


def placed(settings: list[Setting], reach: dict[str, float]) -> np.ndarray:
    """(n, 3) settings as points: at a distance of 1 one run says little about another."""
    return np.array([[getattr(its, name) / reach[name] for name in AXES] for its in settings])


def weigh(runs: np.ndarray, asked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much each of the runs (n, 3) counts at the points asked for (q, 3): (q, n) weights. They add up to 1, and a run at its own point counts
    alone. And (q,) how far the runs are: 0 at a run, about 1 where they say nothing."""
    middle, n = runs.mean(0), len(runs)
    runs, asked = runs - middle, asked - middle
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = _alike(runs[:, None], runs[None]) + 1e-6 * np.eye(n)
    system[n, n] = 0
    right = np.c_[_alike(asked[:, None], runs[None]), np.ones(len(asked))]
    found = np.linalg.solve(system, right.T).T
    return found[:, :n], np.sqrt(np.maximum(0.0, _alike(asked, asked) - (right * found).sum(1)))


def between(setting: Setting, others: list[Setting]) -> bool:
    """Whether a setting is a mixture of others: beyond them nobody should answer."""
    from scipy.optimize import nnls

    family = [its for its in others if FAMILY[its.obstacle] == FAMILY[setting.obstacle]]
    if not family:
        return False
    at, here = (np.c_[placed(some, REACH), np.ones(len(some))].T for some in (family, [setting]))
    return nnls(at, here[:, 0])[1] < 1e-3


class Crash:
    """A crash at any setting: when it is where, and of which rows of which runs it is made."""

    def __init__(self, small: Small, setting: Setting) -> None:
        self.small, self.setting = small, setting
        family = [i for i, run in enumerate(small.runs) if FAMILY[run.setting.obstacle] == FAMILY[setting.obstacle]]
        tops = sorted({small.runs[i].top for i in family})
        self.stretches = []
        for begin, end in zip([0.0, *tops], tops):
            among = [i for i in family if small.runs[i].top >= end]
            weights, far = small.weights(among, setting)
            kept = np.abs(weights) > LEAST
            its = [i for i, keep in zip(among, kept) if keep]
            self.stretches.append(Stretch(begin, end, its, weights[kept] / weights[kept].sum(), far))
        self.far = self.stretches[0].far
        self._walk()

    def _taken(self, way: np.ndarray) -> np.ndarray:
        """J per kg of this car that the front takes up until the cabin has gone so far."""
        total = np.zeros_like(way)
        for part in self.stretches:
            for i, weight in zip(part.runs, part.weights):
                run = self.small.runs[i]
                heavier = run.setting.kg / self.setting.kg
                total += (
                    weight * heavier * (run.taken_at(np.clip(way, part.begin, part.end)) - run.taken_at(part.begin))
                )
        return total

    def _walk(self) -> None:
        """When it is where, from the first touch until its speed is used up."""
        self.ways, when, self.beyond = _to_the_standstill(
            self.setting.speed_mps, self._taken, [part.end for part in self.stretches]
        )
        self.top = float(self.ways[-1])
        every = self.stretches[0]
        later = sum(weight * self.small.runs[i].later for i, weight in zip(every.runs, every.weights))
        self.when = when * np.interp(self.ways / self.top, SHARES, later)
        self.stopped = float(self.when[-1])

    def where(self, t: float) -> tuple[float, float]:
        """m, how far the cabin has gone, and s since its standstill."""
        return float(np.interp(t, self.when, self.ways)), max(0.0, t - self.stopped)

    def terms(self, t: float) -> dict[tuple[int, int], float]:
        """The rows that make up the picture at a time: (run, row) -> how much it counts."""
        way, after = self.where(t)
        made: dict[tuple[int, int], float] = {}

        def add(i: int, row: float, weight: float) -> None:
            low = int(row)
            for at, share in ((low, 1 - row + low), (low + 1, row - low)):
                if share:
                    made[i, at] = made.get((i, at), 0.0) + share * weight

        for part in self.stretches:
            if way <= part.begin and part.begin:
                break
            for i, weight in zip(part.runs, part.weights):
                add(i, self.small.runs[i].row_at(min(way, part.end)), weight)
                if part.begin:
                    add(i, self.small.runs[i].row_at(part.begin), -weight)
        if after:
            for i, weight in zip(self.stretches[0].runs, self.stretches[0].weights):
                add(i, self.small.runs[i].row_after(after), weight)
                add(i, self.small.runs[i].its.stop, -weight)
        return {key: weight for key, weight in made.items() if abs(weight) > LEAST}

    def value(self, name: str, t: float) -> float:
        """One of the curves of `measure.curves` at a time."""
        way, after = self.where(t)
        if name in ("decel", "force"):
            return self._acts(name, way, after)
        runs = self.small.runs
        last = self.stretches[0]
        made = 0.0  # what has come together until now
        for part in self.stretches:
            if way < part.begin or (way == part.begin and part.begin):
                break
            for i, weight in zip(part.runs, part.weights):
                made += weight * float(
                    runs[i].at_way(name, min(way, part.end)) - (runs[i].at_way(name, part.begin) if part.begin else 0.0)
                )
        if after:
            for i, weight in zip(last.runs, last.weights):
                made += weight * float(runs[i].at_after(name, after) - runs[i].at_way(name, runs[i].top))
        return made

    def _acts(self, name: str, way: float, after: float) -> float:
        """What acts in one moment and does not come together over the way."""

        def mean(part: Stretch, read: Callable[[Run], np.ndarray]) -> float:
            runs = [self.small.runs[i] for i in part.runs]
            heavier = [run.setting.kg / self.setting.kg if name == "decel" else 1.0 for run in runs]
            return sum(weight * more * float(read(run)) for run, weight, more in zip(runs, part.weights, heavier))

        made, left = 0.0, 1.0
        for part in self.stretches:
            over = min(1.0, max(0.0, way - part.end) / OVER_M) if part is not self.stretches[-1] else 0.0
            made += left * (1 - over) * mean(part, lambda run: run.at_way(name, way))
            left *= over
            if not left:
                break
        if not after:
            return made
        begun = mean(self.stretches[0], lambda run: run.at_after(name, 0.0))
        return mean(self.stretches[0], lambda run: run.at_after(name, after)) + max(0.0, 1 - after / OVER_S) * (
            made - begun
        )

    @property
    def seconds(self) -> float:
        """s, how long after the first touch something is known."""
        return self.stopped + min(
            self.small.runs[i].its.t[-1] - self.small.runs[i].stopped for i in self.stretches[0].runs
        )

    def numbers(self) -> dict[str, float]:
        """What the page says about a crash."""
        decel = [self.value("decel", t) for t in np.arange(0, self.stopped + 0.01, 0.0005)]
        end = self.seconds
        return {
            "shorter": self.value("shorter", end),
            "hardest": max(decel),
            "feet": self.value("feet", end),
            "stopped": self.stopped,
        }


def _to_the_standstill(
    speed: float, taken: Callable[[np.ndarray], np.ndarray], ends: list[float]
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Step by step of the way until the speed is used up: m, s, and whether it would go on beyond the last of the `ends` of the runs."""
    energy = speed**2 / 2
    ways = np.union1d(np.arange(np.ceil(ends[-1] / STEP)) * STEP, ends)
    left = energy - np.maximum.accumulate(np.maximum(taken(ways), 0.0))
    beyond = bool(left[-1] > 0.001 * energy)
    left[-1] = min(left[-1], 0.0)
    last = int(np.argmax(left <= 0)) - 1  # from here it comes to a stand within one step
    end = ways[last] + (ways[last + 1] - ways[last]) * left[last] / (left[last] - left[last + 1])
    ways, speeds = np.r_[ways[: last + 1], end], np.r_[np.sqrt(2 * left[: last + 1]), 0.0]
    return ways, np.r_[0.0, np.cumsum(2 * np.diff(ways) / (speeds[:-1] + speeds[1:]))], beyond


def _alike(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How much two settings have in common: Matérn 5/2 for what is smooth, and a part that is even all over the page."""
    far = np.sqrt(5 * ((a - b) ** 2).sum(-1))
    return (1 + far + far**2 / 3) * np.exp(-far) + (a * b).sum(-1)
