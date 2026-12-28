"""What the page says about steps and refusals: `says.toml`, as {"en": ..., "ko": ...}."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

Say = dict[str, str]

_TABLE = tomllib.loads(Path(__file__).with_name("says.toml").read_text())
STEPS, REFUSED, ENDED, TAKES = (_TABLE[name] for name in ("steps", "refused", "ended", "takes"))
QUESTIONS = ("video", "things", "what", "size", "starter", "ground", "when")  # what somebody can be asked again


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


def refusal(code: str, detail: str) -> dict[str, Any]:
    """`detail`: the step's own words, English, for whoever wants to know exactly."""
    return _trouble(REFUSED.get(code, ENDED["inside"])) | {"code": code, "detail": detail}


def ended(how: str, detail: str = "") -> dict[str, Any]:
    """The run ended without a refusal; `how` is a name under `[ended]`."""
    return _trouble(ENDED[how]) | {"code": how, "detail": detail}


def rule(code: str) -> Say:
    """A condition of a chain, for somebody who is about to film."""
    return _both(TAKES[code], "rule_")


def obstacle(code: str) -> dict[str, Any]:
    """A condition of a chain that a scene breaks."""
    return _trouble(TAKES[code]) | {"code": code}


def _trouble(its: dict[str, str]) -> dict[str, Any]:
    return {"say": _both(its), "next": _both(its, "next_"), "ask": its.get("ask")}


def _both(its: dict[str, str], prefix: str = "") -> Say:
    return {language: its[prefix + language] for language in ("en", "ko")}
