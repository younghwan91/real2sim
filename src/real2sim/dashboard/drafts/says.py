"""What the page says about steps and refusals: `says.toml`, as {"en": ..., "ko": ...}."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from . import common

Say = dict[str, str]

_TABLE = tomllib.loads(Path(__file__).with_name("says.toml").read_text())
STEPS, REFUSED, ENDED, TAKES = (_TABLE[name] for name in ("steps", "refused", "ended", "takes"))
CHECKS, CHANGES, WORKS, RULES = (_TABLE[name] for name in ("checks", "changes", "works", "rules"))
QUESTIONS = (
    "video",
    "things",
    "ruler",
    "what",
    "size",
    "on",
    "starter",
    "ground",
    "when",
)  # what somebody can be asked again


def step(module: str) -> Say:
    """The name of a step, by its module."""
    return (
        _both(STEPS[module])
        if module in STEPS
        else dict.fromkeys(("en", "ko"), module.replace(".", " ").replace("_", " "))
    )


def now(module: str) -> Say:
    """What happens while it runs."""
    return _both(STEPS[module], "now_") if module in STEPS else step(module)


def refusal(code: str, detail: str, area: str = "") -> dict[str, Any]:
    """`detail`: the step's own words, English, for whoever wants to know exactly. `area`: where it comes from, when a code says something else there."""
    its = REFUSED.get(f"{area}_{code}") or REFUSED.get(code, ENDED["inside"])
    return _trouble(its) | {"code": code, "detail": detail}


def ended(how: str, detail: str = "", **values: Any) -> dict[str, Any]:
    """The run ended without a refusal; `how` is a name under `[ended]`."""
    its = _trouble(ENDED[how])
    return its | {key: _filled(its[key], values) for key in ("say", "next")} | {"code": how, "detail": detail}


def check(name: str, state: str, **values: Any) -> dict[str, Any]:
    """A check of a new film. `state`: good, doubt, bad, or waiting, as long as nobody knows."""
    its = CHECKS[name]
    more = _both(its, f"{state}_") if f"{state}_en" in its else None
    return {"id": name, "state": state, "say": _both(its), "more": more and _filled(more, values)}


def change(name: str, **values: Any) -> tuple[str, Say]:
    """The check beside which something is said that had to be changed in the film, and what."""
    return CHANGES[name]["check"], _filled(_both(CHANGES[name]), values)


def works(name: str) -> Say:
    """What one can film for a chain, in one sentence."""
    return _both(WORKS[name])


def rule(code: str) -> Say:
    """What a chain wants of a scene, for somebody who is about to film."""
    return _both(RULES[code]) if code in RULES else _both(TAKES[code], "rule_")


def obstacle(code: str, alone: bool = False) -> dict[str, Any]:
    """A condition of a chain that a scene breaks. `alone`: the video is about the things that break it, so nobody can be told to do without them.
    `final`: only another video helps."""
    its = TAKES[code]
    said = _trouble(its) | {"code": code, "final": its.get("final", False)}
    return said | {"next": _both(its, "alone_")} if alone and "alone_en" in its else said


def hopeless(obstacle: dict[str, Any], shape: str | None, chain: str) -> dict[str, Say]:
    """What stands in the way before anybody has said what the thing is, for only its look tells its shape; and what one can film instead."""
    its, other = TAKES[obstacle["code"]], instead(chain)
    if "seems_en" in its and shape:
        called = common.in_words(common.SHAPES, shape)
        seems = {language: its[f"seems_{language}"].format(shape=called[language]) for language in ("en", "ko")}
        return {"say": seems, "next": other}  # better filming would not help
    return {"next": {language: f"{obstacle['next'][language]} {other[language]}" for language in ("en", "ko")}}


def instead(name: str) -> Say:
    """What one can film for a chain, for somebody whose video cannot be made."""
    said = works(name)
    return {"en": f"What works today: {said['en']}", "ko": f"지금은 이런 영상만 됩니다. {said['ko']}"}


def _trouble(its: dict[str, str]) -> dict[str, Any]:
    return {"say": _both(its), "next": _both(its, "next_"), "ask": its.get("ask")}


def _filled(both: Say, values: dict[str, Any]) -> Say:
    return {language: text.format(**values) for language, text in both.items()}


def _both(its: dict[str, str], prefix: str = "") -> Say:
    return {language: its[prefix + language] for language in ("en", "ko")}
