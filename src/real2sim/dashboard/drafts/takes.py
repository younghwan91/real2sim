"""What a chain can take, asked in this one place: a list of conditions, each with its sentences in `says.toml` under `[takes]`.

Nobody pays for a scene that breaks one. A chain that can do more gets a shorter list here, and the page changes with it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ...core import PROJECT
from . import says

LEAST = 5  # pictures in which all stands still, before and after: fewer are no measurement


@dataclass(frozen=True)
class Thing:
    id: str
    role: str  # dynamic, driver or static, as in a recipe
    shape: str | None = None  # box, sphere or cylinder; None: nobody has said
    size_m: tuple[float, ...] | None = None
    comes_later: bool = False  # not in the first picture
    starter: str | None = None  # of a driver: what kind of thing it is, an id under [[starter]] in common.toml
    begins: int | None = None  # to move, in this picture; None: nobody knows


@dataclass(frozen=True)
class Scene:
    things: list[Thing]
    still: tuple[int, int]  # [first, stop) before the event
    rest: tuple[int, int] | None  # the same after it; None: something moves until the end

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
    "there_at_first": lambda scene: _those([t for t in scene.things if t.comes_later]),
    "still_before": lambda scene: _unless(scene.still[1] - scene.still[0] >= LEAST),
    "still_after": lambda scene: _unless(scene.rest is not None and scene.rest[1] - scene.rest[0] >= LEAST),
}


@dataclass(frozen=True)
class Chain:
    recipe: str  # below recipes/
    works: str  # a name under [works]: in one sentence what one can film for it
    conditions: tuple[str, ...]
    shown: tuple[str, ...] = field(
        default=()
    )  # those that somebody should know before filming, the most important first


# From the one that can do most to the one that can do least: the first that takes a scene gets it.
CHAINS = (
    Chain(
        "chains/rigid.toml",
        works="row",
        conditions=tuple(CONDITIONS),
        shown=("boxes", "one_size", "turning_stick", "still_before", "still_after"),
    ),
)


def choose(scene: Scene) -> tuple[Chain, list[dict[str, Any]]]:
    """The chain for this scene, and what stands in the way: nothing, or what the most able chain says."""
    ways = [(chain, _obstacles(chain, scene)) for chain in CHAINS]
    return next(((chain, []) for chain, obstacles in ways if not obstacles), ways[0])


def works() -> says.Say:
    """What works today in one sentence, for somebody who has not filmed anything yet."""
    return says.works(CHAINS[0].works)


def rules() -> list[says.Say]:
    """What works today, in words, for somebody who is about to film."""
    return [says.rule(code) for code in CHAINS[0].shown]


def path(chain: Chain) -> str:
    return str(PROJECT / "recipes" / chain.recipe)


def _obstacles(chain: Chain, scene: Scene) -> list[dict[str, Any]]:
    broken = {code: CONDITIONS[code](scene) for code in chain.conditions}
    return [says.obstacle(code) | {"things": things} for code, things in broken.items() if things is not None]
