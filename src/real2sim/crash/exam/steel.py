"""The strength of the steel at which the cabin goes its way in the film, from three courses: the procedure of `[fit]` in `gates-crash.toml`, step by step.

It reads the cabin's targets in the film and nothing else that was measured.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ...contract import Refused, Report
from . import film
from .places import Seen
from .rules import Rules

FINE = 0.01  # to which the factor is found
READS = "film/cabin_rms_share"


@dataclass(frozen=True)
class Found:
    factor: float
    foretold: dict[str, float | None]  # what a course at this factor should score in the film
    tried: list[float]  # what each of the three courses scores on `READS`


def allowed(report: Report, makers_most: float) -> None:
    """Refuses unless course A holds together and goes as the makers' own run goes: softer steel must not hide what the engine does wrong."""
    broken = [gate["name"] for gate in report.gates if gate["name"].startswith("run/") and not gate["passed"]]
    if broken or not report.gates:
        raise Refused("engine_first", f"course A does not keep {', '.join(broken) or 'any line, it has no verdict'}")
    apart = report.metrics.get("run/makers_off_share")
    if apart is None or apart > makers_most:
        raise Refused(
            "engine_first",
            f"the cabin of course A is {apart} of its way from the makers' own run, and {makers_most} is allowed",
        )


def find(seen: Sequence[Seen], factors: Sequence[float], rules: Rules, grows_least: float, smooth_most: float) -> Found:
    """`seen`: the same film beside the courses at these three factors, from the strongest steel to the softest."""
    _smooth([film.way(its) for its in seen], rules, grows_least, smooth_most)
    share = lambda its: film.compare(its, rules)[READS.partition("/")[2]]
    between = lambda x: replace(seen[0], made=sum(w * its.made for w, its in zip(_parabola(x, factors), seen)))
    tried = np.round(np.arange(min(factors), max(factors) + FINE / 2, FINE), 2)
    best = float(tried[int(np.argmin([share(between(x)) for x in tried]))])
    if best in (tried[0], tried[-1]):
        raise Refused(
            "at_the_end", f"the best factor is {best}, the end of what was tried: it is no result, and course A counts"
        )
    return Found(best, film.compare(between(best), rules), [share(its) for its in seen])


def _parabola(x: float, at: Sequence[float]) -> list[float]:
    """The weights of three values at the places `at` in the parabola through them, at x."""
    a, b, c = at
    return [
        (x - b) * (x - c) / ((a - b) * (a - c)),
        (x - a) * (x - c) / ((b - a) * (b - c)),
        (x - a) * (x - b) / ((c - a) * (c - b)),
    ]


def _smooth(ways: Sequence[film.Way], rules: Rules, grows_least: float, smooth_most: float) -> None:
    """Refuses when the front folds in another pattern from one course to the next."""
    real = film.furthest(ways[0].t, ways[0].real)
    ends = [film.furthest(way.t, way.made) for way in ways]
    if real is None or None in ends:
        raise Refused("course_too_short", "a course ends before the cabin has stopped")
    grows = [b.x / a.x - 1 for a, b in itertools.pairwise(ends)]
    if min(grows) < grows_least:
        raise Refused(
            "not_smooth",
            f"with softer steel the cabin goes {', '.join(f'{100 * g:.1f} %' for g in grows)} farther from one course to the next",
        )
    t = ways[0].t
    pulse = (t >= rules.pulse_s[0]) & (t <= rules.pulse_s[1])
    off = (ways[1].made - (ways[0].made + ways[2].made) / 2)[pulse]
    jump = float(np.sqrt((off**2).mean())) / real.x
    if jump > smooth_most:
        raise Refused(
            "not_smooth",
            f"the middle course lies {jump:.3f} of the way beside the mean of the others, and {smooth_most} is allowed",
        )
