"""What a run costs and how long it takes, before anything is paid for: the seconds of `measured.toml`, the prices of `spend.py`.

`limits` make the highest price true: a recipe that sets them as the time limits of its containers cannot cost more, whatever happens.
"""

from __future__ import annotations

import functools
import runpy
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass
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
class Cost:
    seconds: float  # until its result is there
    usd: float
    at_most_usd: float
    limit_s: int | None  # of its container; None: it runs here


@dataclass(frozen=True)
class Price:
    usd: float
    at_most_usd: float
    seconds: float
    steps: dict[str, Cost]

    @property
    def limits(self) -> dict[str, int]:
        return {name: cost.limit_s for name, cost in self.steps.items() if cost.limit_s is not None}


def of(recipe: Recipe, pictures: int) -> Price:
    steps = {name: _cost(step, pictures) for name, step in recipe.steps.items()}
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


def took(module: str, pictures: int) -> float:
    """Seconds that a step of this kind takes, wherever it runs."""
    return _seconds(MEASURED.get(module, UNKNOWN), pictures)


def _seconds(measured: dict[str, Any], pictures: int) -> float:
    return measured["start"] + measured.get("picture", 0.0) * pictures


def _cost(step: Step, pictures: int) -> Cost:
    seconds = took(step.module.name, pictures)
    if step.runtime.where == "local":
        return Cost(seconds, 0.0, 0.0, None)
    limit = min(step.runtime.timeout_s, round(max(LEAST_S, PATIENCE * seconds)))
    usd, most = (time * _per_second(step.runtime) for time in (seconds, limit + remote.AROUND))
    if (items := MEASURED.get(step.module.name, UNKNOWN).get("items")) and step.module.items:
        rate = _per_second(step.module.items)
        usd, most = usd + _seconds(items, pictures) * rate, most + remote.GPUS_AT_ONCE * limit * rate
    return Cost(WAKES_S + seconds, usd, most, limit)


def _per_second(runtime: Runtime) -> float:
    prices = _prices()
    gpu = prices["GPU_PER_SECOND"][runtime.gpu or "none"]
    return gpu + runtime.cpu * prices["CPU_PER_CORE_SECOND"] + runtime.memory_gb * prices["MEMORY_PER_GIB_SECOND"]


@functools.cache
def _prices() -> dict[str, Any]:
    return runpy.run_path(str(remote.SPEND))
