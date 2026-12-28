"""What a run costs and how long it takes, before anything is paid for: the seconds of `measured.toml`, the prices of `spend.py`.

`limits` make the highest price true: a recipe that sets them as the time limits of its containers cannot cost more, whatever happens.
"""

from __future__ import annotations

import functools
import runpy
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from ...contract import Runtime
from ...core import remote
from ...core.recipe import Recipe, Step

MEASURED: dict[str, dict[str, Any]] = tomllib.loads(Path(__file__).with_name("measured.toml").read_text())
UNKNOWN = {"start": 60}  # a step that nobody has measured
WAKES_S = 15.0  # until a container is up
PATIENCE, LEAST_S = 2.5, 300  # a step may take so many times as long as it did, and never less than this


@dataclass(frozen=True)
class Clip:
    """What the time of a step hangs on."""

    pictures: int
    size: tuple[int, int]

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

    @property
    def limits(self) -> dict[str, int]:
        return {name: cost.limit_s for name, cost in self.steps.items() if cost.limit_s is not None}


def of(recipe: Recipe, clip: Clip, kept: Collection[str] = ()) -> Price:
    """`kept`: steps that are done already, from an earlier run."""
    steps = {name: KEPT if name in kept else _cost(step, clip) for name, step in recipe.steps.items()}
    needs = {
        name: {producer for producer, _ in step.inputs.values()} & set(steps) for name, step in recipe.steps.items()
    }
    return Price(
        usd=sum(cost.usd for cost in steps.values()),
        at_most_usd=sum(cost.at_most_usd for cost in steps.values()),
        seconds=max(ends(needs, {name: cost.seconds for name, cost in steps.items()}).values(), default=0.0),
        steps=steps,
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


def _seconds(measured: dict[str, Any], part: dict[str, Any], clip: Clip) -> float:
    """`part`: the step itself, or its items."""
    return part["start"] + part.get("picture", 0.0) * clip.pictures * (clip.area if measured.get("by_area") else 1)


def rented(runtime: Runtime, seconds: float) -> Cost:
    """A container in which something runs that takes so long."""
    limit = min(runtime.timeout_s, round(max(LEAST_S, PATIENCE * seconds)))
    usd, most = (time * _per_second(runtime) for time in (seconds, limit + remote.AROUND))
    return Cost(WAKES_S + seconds, usd, most, limit)


def _cost(step: Step, clip: Clip) -> Cost:
    seconds = took(step.module.name, clip)
    if step.runtime.where == "local":
        return Cost(seconds, 0.0, 0.0, None)
    cost, measured = rented(step.runtime, seconds), MEASURED.get(step.module.name, UNKNOWN)
    if (items := measured.get("items")) and step.module.items:
        rate = _per_second(step.module.items)
        usd = cost.usd + _seconds(measured, items, clip) * rate
        most = cost.at_most_usd + remote.GPUS_AT_ONCE * cost.limit_s * rate
        return replace(cost, usd=usd, at_most_usd=most)
    return cost


def _per_second(runtime: Runtime) -> float:
    prices = _prices()
    gpu = prices["GPU_PER_SECOND"][runtime.gpu or "none"]
    return gpu + runtime.cpu * prices["CPU_PER_CORE_SECOND"] + runtime.memory_gb * prices["MEMORY_PER_GIB_SECOND"]


@functools.cache
def _prices() -> dict[str, Any]:
    return runpy.run_path(str(remote.SPEND))
