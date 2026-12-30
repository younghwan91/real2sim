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

LEAST = 5  # pictures in which all stands still: fewer are no measurement
WHEN = {
    "still_before",
    "still_after",
    "never_at_rest",
}  # conditions about time: each chain has some, so they say little about which one to take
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
    gone: bool = False  # not in the last picture any more
    on: str | None = None  # the thing on which it stands; None: it stands on the table
    material: str | None = None


@dataclass(frozen=True)
class Scene:
    things: list[Thing]
    still: tuple[int, int]  # [first, stop) before the event, in which nothing moves but what comes from outside
    rest: tuple[int, int] | None  # the same after it; None: something moves until the end
    start: int = 0  # the picture in which the simulation begins
    falls: bool = False  # something falls off the edge of the table
    lens: bool = True  # somebody or something tells the lens of the camera
    measured: bool = True  # not all sizes are guesses

    def role(self, *roles: str) -> list[Thing]:
        return [thing for thing in self.things if thing.role in roles]

    @property
    def windows(self) -> tuple[bool, bool]:
        """Whether all lies still for long enough to be measured, before and after."""
        return tuple(window is not None and window[1] - window[0] >= LEAST for window in (self.still, self.rest))

    def lies(self, thing: Thing) -> bool:
        """Whether it is seen lying still in one of the two."""
        before, after = self.windows
        return (before and not thing.comes_later) or (after and not thing.gone)


Broken = (
    list[str] | None
)  # the ids of the things that stand in the way, or none in particular; None: the condition holds
Condition = Callable[[Scene], Broken]


def _those(things: list[Thing]) -> Broken:
    return [thing.id for thing in things] or None


def _unless(holds: bool) -> Broken:
    return None if holds else []


def _at_rest(scene: Scene) -> Broken:
    """One of the two moments is enough, but each thing has to be there in it."""
    lost = [t for t in scene.role("dynamic", "static") if not scene.lies(t) and not _passes(t)]
    return _those(lost) if any(scene.windows) else []


def _passes(thing: Thing) -> bool:
    """It comes in and is gone again, and the first look has found no moment in between at which it lies still: no answer helps against that."""
    return thing.comes_later and thing.gone


def _sets_out(scene: Scene) -> Broken:
    """Something pushes from outside, or moves when the simulation begins: else nothing would ever happen in it."""
    moving = [t for t in scene.role("dynamic") if t.comes_later or t.begins is None or t.begins <= scene.start]
    return _unless(bool(scene.role("driver") or moving or not scene.role("dynamic")))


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
    "still_before": lambda scene: _unless(scene.windows[0]),
    "still_after": lambda scene: _unless(scene.windows[1]),
    "never_at_rest": _at_rest,
    "passes": lambda scene: _those([t for t in scene.role("dynamic", "static") if _passes(t)]),
    "sets_out": _sets_out,
    "over_the_edge": lambda scene: _unless(not scene.falls),
    "seen_through": lambda scene: _those([t for t in scene.role("dynamic", "static") if t.material == "glass"]),
    "lens": lambda scene: _unless(scene.lens),
    "measured": lambda scene: _unless(scene.measured),
}


@dataclass(frozen=True)
class Chain:
    recipe: str  # below recipes/
    works: str  # a name under [works]: in one sentence what one can film for it
    shapes: frozenset[str]  # of what moves or is touched
    conditions: tuple[str, ...]
    shown: tuple[
        str, ...
    ] = ()  # what somebody should know before filming, the most important first: conditions, or names under [rules]
    better: tuple[str, ...] = ()  # conditions that need not hold, and without which the scene comes out less exact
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
    shapes=frozenset({"box"}),
    conditions=(
        "starter", "one_starter", "turning_stick", "turning_at_first", "pushed", "boxes", "one_size", "there_at_first", "still_before",
        "still_after",
    ),
    better=("measured",),
    shown=("boxes", "one_size", "turning_stick", "still_before", "still_after"),
)  # fmt: skip
THINGS = Chain(
    "chains/things.toml",
    works="things",
    shapes=frozenset({"box", "sphere", "cylinder", "cup"}),
    conditions=(
        "pushed", "passes", "no_kind", "seen_through", "too_small", "over_the_edge", "there_at_start", "sets_out", "never_at_rest",
    ),
    better=("measured", "lens"),
    shown=("shapes", "stiff", "one_known", "never_at_rest", "untouched", "over_the_edge"),
    several=True,
)  # fmt: skip


@functools.cache
def chains() -> tuple[Chain, ...]:
    """The first that takes a scene gets it. A chain is offered as soon as its recipe is here and every step of it was measured: nobody shall start
    what the page cannot say a price for."""
    return tuple(chain for chain in (RIGID, THINGS) if chain.path.exists() and _steps(chain) <= set(price.MEASURED))


def _steps(chain: Chain) -> set[str]:
    return {step["use"] for step in read(chain.path)["steps"].values()}


def choose(scene: Scene) -> tuple[Chain, list[dict[str, Any]]]:
    """The chain for this scene, and what still stands in the way: the first one that takes it, else the first one that would if somebody said when
    it all happens, else the one that can do most."""
    ways = [(chain, _broken(chain.conditions, scene)) for chain in chains()]
    codes = [{one["code"] for one in obstacles} for _, obstacles in ways]
    return next((way for most in (set(), WHEN) for way, those in zip(ways, codes) if those <= most), ways[-1])


def hopeless(scene: Scene) -> dict[str, Any] | None:
    """Why this cannot be made, whatever somebody answers, and what works instead: something is in the way of all chains that only another video helps
    against, and the video is about it. None when it may work."""
    chain, obstacles = choose(scene)
    why = next((one for one in obstacles if one["final"] and _is_about(scene, one["things"])), None)
    if not why:
        return None
    shape = next((thing.shape for thing in scene.things if thing.id in why["things"]), None)
    return why | says.hopeless(why, shape, chain.works)


def _is_about(scene: Scene, things: list[str]) -> bool:
    """Whether the video is about these things, or about none in particular: they are all that moves, or what sets the others going."""
    moving = scene.role("dynamic")
    first = min((thing.begins for thing in moving if thing.begins is not None), default=None)
    starts = scene.role("driver") or [thing for thing in moving if thing.begins == first]
    return {thing.id for thing in moving} <= set(things) or not things or any(thing.id in things for thing in starts)


def better(chain: Chain, scene: Scene) -> list[dict[str, Any]]:
    """What would make it more exact, though it can be made as it is."""
    return _broken(chain.better, scene)


def works() -> says.Say:
    """What works today in one sentence, for somebody who has not filmed anything yet."""
    return says.works(chains()[-1].works)


def rules() -> list[says.Say]:
    """What works today, in words, for somebody who is about to film: what the chain that can do most says."""
    return [says.rule(code) for code in chains()[-1].shown]


def _broken(conditions: tuple[str, ...], scene: Scene) -> list[dict[str, Any]]:
    broken = {code: CONDITIONS[code](scene) for code in conditions}
    return [
        says.obstacle(code, alone=_is_about(scene, things)) | {"things": things}
        for code, things in broken.items()
        if things is not None
    ]
