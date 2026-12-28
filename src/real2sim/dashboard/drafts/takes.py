"""What a chain can take, asked in this one place: a list of conditions, each with its sentences in `says.toml` under `[takes]`.

Nobody pays for a scene that breaks one. A chain that can do more gets a shorter list here, and the page changes with it.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...core import PROJECT
from ...core.recipe import read
from . import price, says

LEAST = 5  # pictures in which all stands still, before and after: fewer are no measurement
SAME = {"still_before", "still_after"}  # conditions of every chain, so they say nothing about which one to take
SMALLEST = 1 / 40  # of the picture's width: nobody can measure what is smaller


@dataclass(frozen=True)
class Thing:
    id: str
    role: str  # dynamic, driver or static, as in a recipe
    shape: str | None = None  # box, sphere, cylinder, cup, or other; None: nobody has said
    size_m: tuple[float, ...] | None = None
    comes_later: bool = False  # not in the first picture
    starter: str | None = None  # of a driver: what kind of thing it is, an id under [[starter]] in common.toml
    begins: int | None = None  # to move or to come in, in this picture; None: nobody knows
    share: float = 1.0  # its longer side in the picture, of the picture's width


@dataclass(frozen=True)
class Scene:
    things: list[Thing]
    still: tuple[int, int]  # [first, stop) before the event
    rest: tuple[int, int] | None  # the same after it; None: something moves until the end
    start: int = 0  # the picture in which the simulation begins

    def role(self, *roles: str) -> list[Thing]:
        return [thing for thing in self.things if thing.role in roles]


Broken = (
    list[str] | None
)  # the ids of the things that stand in the way, or none in particular; None: the condition holds
Condition = Callable[[Scene], Broken]


def _those(things: list[Thing]) -> Broken:
    return [thing.id for thing in things] or None


def _unless(holds: bool) -> Broken:
    return None if holds else []


def _one_size(scene: Scene) -> Broken:
    sized = [thing for thing in scene.role("dynamic", "static") if thing.size_m]
    odd = [thing for thing in sized if sorted(thing.size_m) != sorted(sized[0].size_m)]
    return _those(odd)


CONDITIONS: dict[str, Condition] = {
    "starter": lambda scene: _unless(bool(scene.role("driver"))),
    "one_starter": lambda scene: _those(scene.role("driver")) if len(scene.role("driver")) > 1 else None,
    "turning_stick": lambda scene: _those([t for t in scene.role("driver") if t.starter not in (None, "stick")]),
    "turning_at_first": lambda scene: _those([t for t in scene.role("driver") if (t.begins or 0) > LEAST]),
    "pushed": lambda scene: _unless(bool(scene.role("dynamic"))),
    "boxes": lambda scene: _those([t for t in scene.role("dynamic", "static") if t.shape not in (None, "box")]),
    "one_size": _one_size,
    "no_kind": lambda scene: _those([t for t in scene.things if t.shape == "other"]),
    "too_small": lambda scene: _those([t for t in scene.things if t.share < SMALLEST]),
    "there_at_first": lambda scene: _those([t for t in scene.things if t.comes_later]),
    "there_at_start": lambda scene: _those(
        [t for t in scene.things if t.comes_later and (t.begins or 0) > scene.start]
    ),
    "still_before": lambda scene: _unless(scene.still[1] - scene.still[0] >= LEAST),
    "still_after": lambda scene: _unless(scene.rest is not None and scene.rest[1] - scene.rest[0] >= LEAST),
}


@dataclass(frozen=True)
class Chain:
    recipe: str  # below recipes/
    works: str  # a name under [works]: in one sentence what one can film for it
    conditions: tuple[str, ...]
    shown: tuple[
        str, ...
    ] = ()  # what somebody should know before filming, the most important first: conditions, or names under [rules]
    several: bool = False  # takes several kinds of things: one known size is enough, and things may stand on each other

    @property
    def path(self) -> Path:
        return PROJECT / "recipes" / self.recipe

    @functools.cached_property
    def asks(self) -> frozenset[str]:
        """The names of the facts that its recipe wants."""
        return frozenset(read(self.path)["asks"])


RIGID = Chain(
    "chains/rigid.toml",
    works="row",
    conditions=(
        "starter", "one_starter", "turning_stick", "turning_at_first", "pushed", "boxes", "one_size", "there_at_first", "still_before",
        "still_after",
    ),
    shown=("boxes", "one_size", "turning_stick", "still_before", "still_after"),
)  # fmt: skip
THINGS = Chain(
    "chains/things.toml",
    works="things",
    conditions=("pushed", "no_kind", "too_small", "there_at_start", "still_before", "still_after"),
    shown=("shapes", "stiff", "one_known", "still_first", "untouched", "still_last"),
    several=True,
)


@functools.cache
def chains() -> tuple[Chain, ...]:
    """The first that takes a scene gets it. A chain is offered as soon as its recipe is here and every step of it was measured: nobody shall start
    what the page cannot say a price for."""
    return tuple(chain for chain in (RIGID, THINGS) if chain.path.exists() and _steps(chain) <= set(price.MEASURED))


def _steps(chain: Chain) -> set[str]:
    return {step["use"] for step in read(chain.path)["steps"].values()}


def choose(scene: Scene) -> tuple[Chain, list[dict[str, Any]]]:
    """The chain for this scene, and what still stands in the way: the first one that could take it, else the one that can do most."""
    ways = [(chain, _obstacles(chain, scene)) for chain in chains()]
    return next((way for way in ways if {one["code"] for one in way[1]} <= SAME), ways[-1])


def works() -> says.Say:
    """What works today in one sentence, for somebody who has not filmed anything yet."""
    return says.works(chains()[-1].works)


def rules() -> list[says.Say]:
    """What works today, in words, for somebody who is about to film: what the chain that can do most says."""
    return [says.rule(code) for code in chains()[-1].shown]


def _obstacles(chain: Chain, scene: Scene) -> list[dict[str, Any]]:
    broken = {code: CONDITIONS[code](scene) for code in chain.conditions}
    return [says.obstacle(code) | {"things": things} for code, things in broken.items() if things is not None]
