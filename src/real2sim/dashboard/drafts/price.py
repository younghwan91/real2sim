"""What a run costs and how long it takes, before anything is paid for: the seconds of `measured.toml` at the prices of `core.remote`.

`limits` make the highest price true: with them as the time limits of its containers a recipe costs no more, also when one of them hangs. What is
not counted stands at `remote.at_most`: the first build of an image and what Modal interrupts and repeats, and the page says both.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...contract import Runtime
from ...core import remote
from ...core.recipe import Recipe, Step

MEASURED: dict[str, dict[str, Any]] = tomllib.loads(Path(__file__).with_name("measured.toml").read_text())
FIRST: dict[str, float] = MEASURED.pop("first")  # what the first run in an account takes besides
UNKNOWN = {"start": 60}  # a step that nobody has measured
WAKES_S = 15.0  # until a container is up
PATIENCE, LEAST_S = 2.5, 300  # a step may take so many times as long as it did, and never less than this
ALONE_GB, PROCESS_GB = (
    1.0,
    0.2,
)  # of a step that follows things, and of each process in which it follows one; and it holds the clip twice at first


@dataclass(frozen=True)
class Clip:
    """What the time of a step hangs on."""

    pictures: int
    size: tuple[int, int]
    things: int = 7  # as in the domino, on which most steps were measured

    @property
    def area(self) -> float:
        return self.size[0] * self.size[1] / (1280 * 720)


@dataclass(frozen=True)
class Cost:
    seconds: float  # until its result is there
    usd: float
    at_most_usd: float
    limit_s: int | None  # of its container; None: it runs here


KEPT = Cost(0.0, 0.0, 0.0, None)


@dataclass(frozen=True)
class Price:
    usd: float
    at_most_usd: float
    seconds: float
    steps: dict[str, Cost]
    room: dict[str, dict[str, int]]  # see `room`, for the steps that need another one than their recipe says

    @property
    def runtimes(self) -> dict[str, dict[str, int]]:
        """What a recipe has to say about the computers of its steps, so that this price is true."""
        rented = {name: cost.limit_s for name, cost in self.steps.items() if cost.limit_s is not None}
        return {name: self.room.get(name, {}) | {"timeout_s": limit} for name, limit in rented.items()}


def of(recipe: Recipe, clip: Clip, kept: Collection[str] = ()) -> Price:
    """`kept`: steps that are done already, from an earlier run."""
    more = {name: its for name, step in recipe.steps.items() if (its := room(step.module.name, clip))}
    steps = {
        name: KEPT if name in kept else _cost(step, clip, more.get(name, {})) for name, step in recipe.steps.items()
    }
    needs = {
        name: {producer for producer, _ in step.inputs.values()} & set(steps) for name, step in recipe.steps.items()
    }
    return Price(
        usd=sum(cost.usd for cost in steps.values()),
        at_most_usd=sum(cost.at_most_usd for cost in steps.values()),
        seconds=max(ends(needs, {name: cost.seconds for name, cost in steps.items()}).values(), default=0.0),
        steps=steps,
        room=more,
    )


def ends(needs: Mapping[str, Collection[str]], seconds: Mapping[str, float]) -> dict[str, float]:
    """When each step is over, if each begins as soon as all it needs is there."""

    @functools.cache
    def end(name: str) -> float:
        return seconds[name] + max(map(end, needs[name]), default=0.0)

    return {name: end(name) for name in needs}


def took(module: str, clip: Clip) -> float:
    """Seconds that a step of this kind takes, wherever it runs."""
    measured = MEASURED.get(module, UNKNOWN)
    return _seconds(measured, measured, clip)


def room(module: str, clip: Clip) -> dict[str, int]:
    """The cores and the memory for a step that works on each thing in a process of its own, as many at once as it has cores. Nothing for any other
    step."""
    its = MEASURED.get(module, UNKNOWN)
    if "cores" not in its:
        return {}
    whole_gb = 3 * clip.pictures * clip.size[0] * clip.size[1] / 2**30
    needs_gb = ALONE_GB + 2 * whole_gb + PROCESS_GB * _at_once(its, clip)
    return {"cpu": _cores(its, clip), "memory_gb": max(math.ceil(needs_gb), its["cores"]["memory_gb"])}


def _cores(measured: dict[str, Any], clip: Clip) -> int:
    its = measured["cores"]
    return min(max(math.ceil(clip.things / its["things"]), its["least"]), its["most"])


def _at_once(measured: dict[str, Any], clip: Clip) -> int:
    """On so many things a step works at the same time: on one at least, also before anybody has marked a thing."""
    return max(1, min(clip.things, _cores(measured, clip))) if "cores" in measured else 1


def _seconds(measured: dict[str, Any], part: dict[str, Any], clip: Clip) -> float:
    """`part`: the step itself, or its items."""
    each = part.get("picture", 0.0) + part.get("thing", 0.0) * clip.things / _at_once(measured, clip)
    return part["start"] + each * clip.pictures * (clip.area if measured.get("by_area") else 1)


def rented(runtime: Runtime, seconds: float, items: Runtime | None = None, items_s: float = 0.0) -> Cost:
    """A container in which something runs that takes so long, and those of its items, which take `items_s` together. None runs longer than `runtime`
    allows."""
    limit = min(runtime.timeout_s, round(max(LEAST_S, PATIENCE * seconds)))
    own, theirs = dataclasses.asdict(runtime), dataclasses.asdict(items or runtime)
    usd = seconds * remote.price(own) + items_s * remote.price(theirs)
    return Cost(WAKES_S + seconds, usd, remote.at_most(own, theirs, limit), limit)


def _cost(step: Step, clip: Clip, room: dict[str, int]) -> Cost:
    seconds, items = took(step.module.name, clip), step.module.items
    if step.runtime.where == "local":
        return Cost(seconds, 0.0, 0.0, None)
    measured = MEASURED.get(step.module.name, UNKNOWN)
    items_s = _seconds(measured, measured["items"], clip) if items and "items" in measured else 0.0
    longer = {
        "timeout_s": max(step.runtime.timeout_s, round(PATIENCE * seconds))
    }  # for a long clip, and the recipe says so
    return rented(dataclasses.replace(step.runtime, **room | longer), seconds, items, items_s)
