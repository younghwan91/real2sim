"""The small model: any crash as a weighted sum of the computed ones, in the time it takes to draw a picture.

Where the cabin is and how hard it is braked changes evenly with the speed at any time after the touch, so that is mixed at equal times. How the
front is folded depends on how far the obstacle has come: at the same time a slow crash and a fast one have different folds, and their mean has
neither. So the shape is mixed at equal ways of the cabin, and where a slow run has ended the faster ones go on alone from there. The
weights are those of kriging over the settings of the page, for something that changes about evenly with them and smoothly around that.

`web/model.js` does the same sums in the browser; `tests/crash_lab` holds both to the same numbers. This one is for asking how good it is.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .digest import HZ
from .types import Digest, Setting

LEAST = 1e-3  # a weight below this is none
BEYOND_M = 0.01  # so much farther than the farthest run it may go, and the shape is held to be that of its end
GROWS = {"ahead": 1, "pushed": 1, "decel": -1}  # power of the time that a heavier car takes longer, by curve
ALIKE_S = 1e-3  # runs that end so near each other know the same
AFTER_S = 0.1  # after the standstill until it has sprung back and is looked at, or as long as the runs know
LATE_S = 0.005  # before the end, over which the speed of a car that goes on is taken
FAMILY = {"wall": "wall", "block": "wall", "pole": "pole"}  # a wall is a block that all of the front hits
# How far a run tells something about others
REACH = {"speed_mps": 14.0, "overlap": 0.35, "thickness": 0.6, "askew": 0.35}
AXES = tuple(REACH)
EVEN = 100.0  # how freely something may grow evenly with a setting: enough that the runs' speeds, weighted, are the speed asked for
SAME = 0.05  # of their reach: runs that differ by less differ by chance
FEW = 0.1  # of all weights: so little does not decide whether the car stops


class Run:
    """One computed crash, and which rows of its digest belong to a way or a time; rows have a fraction."""

    def __init__(self, its: Digest) -> None:
        self.its, self.setting = its, its.setting
        self.top, self.stopped, self.goes_on = float(its.way[its.stop]), float(its.t[its.stop]), its.goes_on

    def row_at(self, way: float) -> float:
        """In which the cabin had gone so far."""
        return float(np.interp(way, self.its.way[: self.its.stop + 1], np.arange(self.its.stop + 1)))

    def row_when(self, t: float) -> float:
        return float(np.interp(t, self.its.t, np.arange(len(self.its.t))))

    def row_after(self, after: float) -> float:
        """So long after the standstill."""
        return max(float(self.its.stop), self.row_when(self.stopped + after))


@dataclass
class Stretch:
    """A part of the way, up to where the next run ends, with the runs that come so far and how much each counts."""

    begin: float
    end: float
    runs: list[int]
    weights: np.ndarray
    far: float


@dataclass
class Share:
    """What one run gives to a crash as a whole. The same front stops a heavier car later, after a longer way: as a spring does, both with the root
    of the weight."""

    i: int
    run: Run
    weight: float
    longer: float  # times what the run took

    @property
    def knows(self) -> float:
        """s after the standstill."""
        return self.longer * (float(self.run.its.t[-1]) - self.run.stopped)


class Small:
    def __init__(self, runs: list[Digest]) -> None:
        self.runs = [Run(its) for its in runs]

    def weights(self, among: list[int], setting: Setting) -> tuple[np.ndarray, float]:
        """How much each of these runs counts at a setting, and how far they are from it, see `weigh`."""
        weights, far = weigh(placed([self.runs[i].setting for i in among]), placed([setting]))
        return weights[0], float(far[0])

    def at(self, setting: Setting) -> Crash:
        return Crash(self, setting)


def kin(settings: list[Setting], setting: Setting) -> list[int]:
    """Which of these crashes are against the same kind of obstacle."""
    return [i for i, its in enumerate(settings) if FAMILY[its.obstacle] == FAMILY[setting.obstacle]]


def placed(settings: list[Setting]) -> np.ndarray:
    """(n, axes) settings as points: at a distance of 1 one run says little about another."""
    return np.array([[getattr(its, name) / REACH[name] for name in AXES] for its in settings])


def apart(a: Setting, b: Setting) -> float:
    """How far two crashes are from each other in the axis in which they differ most, in units of its reach."""
    return float(np.abs(np.subtract(*placed([a, b]))).max()) if kin([a], b) else np.inf


def distinct(runs: list[Digest]) -> list[Digest]:
    """Without those that differ from an earlier one by chance only: weights would take their difference for a slope and go on along it."""
    kept: list[Digest] = []
    for its in runs:
        if all(apart(its.setting, other.setting) > SAME for other in kept):
            kept.append(its)
    return kept


def weigh(runs: np.ndarray, asked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much each of the runs (n, axes) counts at the points asked for (q, axes): (q, n) weights. They add up to 1, and a run at its own point counts
    alone. And (q,) how far the runs are: 0 at a run, more than 1 where they say little."""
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

    family = [others[i] for i in kin(others, setting)]
    if not family:
        return False
    at, here = (np.c_[placed(some), np.ones(len(some))].T for some in (family, [setting]))
    return nnls(at, here[:, 0])[1] < 1e-3


class Crash:
    """A crash at any setting: where its cabin is, and of which rows of which runs its shape is made."""

    def __init__(self, small: Small, setting: Setting) -> None:
        self.small, self.setting = small, setting
        family = kin([run.setting for run in small.runs], setting)
        tops = sorted({small.runs[i].top for i in family})
        self.stretches = []
        for begin, end in zip([0.0, *tops], tops):
            among = [i for i in family if small.runs[i].top >= end]
            weights, far = small.weights(among, setting)
            kept = np.abs(weights) > LEAST
            its = [i for i, keep in zip(among, kept) if keep]
            self.stretches.append(Stretch(begin, end, its, weights[kept] / weights[kept].sum(), far))
        first = self.stretches[0]
        self.all = [
            Share(i, small.runs[i], weight, float(np.sqrt(setting.kg / small.runs[i].setting.kg)))
            for i, weight in zip(first.runs, first.weights)
        ]
        on = sum(abs(its.weight) for its in self.all if its.run.goes_on) / sum(abs(its.weight) for its in self.all)
        self.goes_on = on > 1 - FEW
        self.split = FEW <= on <= 1 - FEW  # some of the runs that count stop and some do not: nobody knows
        if not self.split:
            self.all = [its for its in self.all if its.run.goes_on == self.goes_on]
            whole = sum(its.weight for its in self.all)
            self.all = [replace(its, weight=its.weight / whole) for its in self.all]
        most = max(its.knows for its in self.all) - ALIKE_S
        self.longest = max((its for its in self.all if its.knows > most), key=lambda its: its.weight)
        # Its standstill, or, if it goes on, the moment until which all of them were computed
        ends = [its.longer * its.run.stopped for its in self.all]
        self.stopped = min(ends) if self.goes_on else float(sum(its.weight * end for its, end in zip(self.all, ends)))
        self.clock = np.r_[np.arange(0, self.stopped, 1 / HZ), self.stopped]
        self.ahead = np.maximum.accumulate(self.value("ahead", self.clock))
        self.top = float(self.ahead[-1])
        self.rests = self.stopped + min(AFTER_S, self.longest.knows)  # sprung back, or as far as anybody knows it
        self.beyond = self.top > tops[-1] + BEYOND_M
        gone = [max(0.0, min(part.end, self.top) - part.begin) / self.top for part in self.stretches]
        self.far = sum(share * part.far for share, part in zip(gone, self.stretches))  # the mean over its way

    def _mixed(self, read: Callable[[Share, np.ndarray | float], np.ndarray], t: np.ndarray | float) -> np.ndarray:
        """What `read(share, the run's own time)` gives, weighted. A run that has ended goes on as the one does that knows longest."""

        def at(its: Share, t: np.ndarray | float) -> np.ndarray:
            until = np.minimum(t, self.stopped)  # both clocks begin alike and meet at the standstill, if there is one
            shift = 0 if self.goes_on else (its.longer * its.run.stopped - self.stopped) * (until / self.stopped) ** 2
            return read(its, (t + shift) / its.longer)

        made = sum(its.weight * at(its, t) for its in self.all)
        for its in self.all:
            end = self.stopped + its.knows
            if np.max(t) > end:
                made = made + its.weight * (at(self.longest, np.maximum(t, end)) - at(self.longest, end))
        return made

    def value(self, name: str, t: np.ndarray | float) -> np.ndarray | float:
        """One of the curves of `measure.curves` at a time, or at many."""

        def read(its: Share, own: np.ndarray | float) -> np.ndarray:
            values = its.run.its.curves[name]
            return its.longer ** GROWS.get(name, 0) * np.interp(np.asarray(own) * HZ, np.arange(len(values)), values)

        return self._mixed(read, t)

    def where(self, t: float) -> tuple[float, float]:
        """m, how far the cabin has gone, and s since its standstill."""
        return float(np.interp(t, self.clock, self.ahead)), max(0.0, t - self.stopped)

    def cabin(self, t: float) -> np.ndarray:
        """(4, 4) from the cabin's frame to the page's."""

        def read(its: Share, own: float) -> np.ndarray:
            row, poses = its.run.row_when(float(own)), its.run.its.cabin
            low = min(int(row), len(poses) - 2)
            pose = (1 - row + low) * poses[low] + (row - low) * poses[low + 1]
            pose[:3, 3] *= its.longer
            return pose

        return self._mixed(read, t)

    def terms(self, t: float) -> dict[tuple[int, int], float]:
        """The rows that make up the shape at a time: (run, row) -> how much it counts."""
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
        last = self.longest
        for its in self.all if after else ():
            add(its.i, its.run.row_after(min(after, its.knows)), its.weight)
            add(its.i, its.run.its.stop, -its.weight)
            if after > its.knows:
                add(last.i, last.run.row_after(after), its.weight)
                add(last.i, last.run.row_after(its.knows), -its.weight)
        return {key: weight for key, weight in made.items() if abs(weight) > LEAST}

    def numbers(self) -> dict[str, float]:
        """What the page says about a crash: when it stands still, or how fast it still goes at the end."""
        until = np.arange(0, self.stopped + 0.01, 1 / HZ)
        late = self.stopped - LATE_S
        gone = float(self.value("ahead", self.stopped) - self.value("ahead", late))
        return {
            "pushed": float(self.value("pushed", self.rests)),
            "hardest": float(np.max(self.value("decel", until))),
            "feet": float(self.value("feet", self.rests)),
        } | ({"speed": gone / LATE_S} if self.goes_on else {"stopped": self.stopped})


def _alike(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How much two settings have in common: Matérn 5/2 for what is smooth, and a part that is even all over the page."""
    far = np.sqrt(5 * ((a - b) ** 2).sum(-1))
    return (1 + far + far**2 / 3) * np.exp(-far) + EVEN * (a * b).sum(-1)
