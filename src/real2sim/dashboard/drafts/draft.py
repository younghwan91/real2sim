"""What the page shows of a draft: its film with the checks, the things, the questions, what stands in the way, and what it will cost."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .. import names
from . import recipes, says, takes
from .answers import Answers

Found = dict[str, Any]

CHECKED_BY = {  # which check a refusal of the film belongs to
    "too_short": "length",
    "too_long": "length",
    "too_dark": "light",
    "hdr": "light",
    "moving_camera": "camera",
    "cut": "take",
    "repeated_frames": "take",
    "slow_motion": "take",
}
KNOWN_AT = {"reading": 1, "looking": 4, "over": 5}  # so many checks are done when the first look is there
EXAMPLE = {"en": "Example", "ko": "예제"}


def told(folder: Path, about: Found, found: Found, said: Found) -> Found:
    """`found` is what `look` has written so far."""
    its: Found = {
        "id": folder.name,
        "title": named(about),
        "made": about["made"],
        "example": about["name"] is None,
        "job": about["job"],
        "film": _film(folder, found),
        "checks": _checks(found),
        "refused": None,
        **{key: [] for key in ("things", "aside", "questions", "obstacles")},
        "open": None,
        "price": None,
    }
    if found["stage"] != "over":
        return its | {"state": "looking"}
    if found["refused"] and found["refused"]["of"] == "film":
        return its | {"state": "refused", "refused": _refused(found)}
    answers = Answers(found, said)
    if answers.refused:
        return its | {"state": "refused", "refused": _refused(found) | {"may_go_on": True}}
    _, obstacles = takes.choose(answers.scene())
    price = recipes.price(recipes.base(answers, its["example"]), folder / found["clip"], recipes.length(found))
    ready = answers.open() is None and not obstacles
    return its | {
        "title": answers.title() or its["title"],
        "state": "ready" if ready else "open",
        "things": [_thing(folder, answers, thing) for thing in answers.things],
        "aside": [_piece(folder, piece) for piece in answers.aside],
        "questions": answers.questions(),
        "open": answers.open(),
        "obstacles": obstacles,
        "line": said.get("line"),
        "when": answers.when,
        "ground": found["ground"],
        "price": {
            "usd": round(price.usd, 2),
            "at_most_usd": math.ceil(price.at_most_usd * 10) / 10,
            "minutes": round(price.seconds / 60, 1),
        },
    }


def named(about: Found) -> says.Say:
    """What a draft is called before anybody has said what is in it: as its file."""
    return {"en": about["name"], "ko": about["name"]} if about["name"] else EXAMPLE


def _film(folder: Path, found: Found) -> Found:
    at = f"/api/drafts/{folder.name}"
    first = next((name for name in ("frame-0.jpg", "first.jpg") if (folder / name).exists()), None)
    return {
        "seconds": found.get("seconds"),
        "fps": found.get("fps"),
        "size": found.get("size"),
        "count": found.get("count"),
        "part": found.get("part"),
        "strip": f"{at}/strip.jpg" if found.get("strip") else None,
        "first": first and f"{at}/{first}",
        "film": f"{at}/film.mp4" if found.get("preview") else None,
    }


def _checks(found: Found) -> list[Found]:
    """In the order in which they are made. After one that is bad nobody has looked at the others."""
    refused = found["refused"]
    if refused and refused["of"] == "film":
        bad = list(says.CHECKS).index(CHECKED_BY.get(refused["code"], "length"))
        states = ["good"] * bad + ["bad"] + ["waiting"] * (len(says.CHECKS) - bad - 1)
    else:
        known = KNOWN_AT.get(found["stage"], 0)
        states = ["good"] * known + ["waiting"] * (len(says.CHECKS) - known)
        if known == len(states) and refused:
            states[-1] = "doubt"
        if known > 2 and found["camera_moves_px"] is None:
            states[2] = "doubt"
    values = _numbers(found)
    made = [says.check(name, state, **values) for name, state in zip(says.CHECKS, states)]
    notes: dict[str, list[says.Say]] = {name: [] for name in says.CHECKS}
    for change in found.get("changes", ()):
        name, say = says.change(change, **values)
        notes[name].append(say)
    return [check | {"notes": notes[check["id"]]} for check in made]


def _numbers(found: Found) -> Found:
    """For the sentences of the checks."""
    part, fps = found.get("part") or [0, found.get("seconds", 0)], found.get("fps") or 1
    event = found.get("event")
    return {
        "whole": f"{found.get('seconds', 0):.0f}",
        "seconds": f"{part[1] - part[0]:.1f}",
        "fps": f"{fps:.0f}",
        "begin": f"{event[0] / fps:.1f}" if event else f"{part[0]:.0f}",
        "end": f"{part[1]:.0f}",
        "count": sum(piece["role"] != "driver" and not piece["small"] for piece in found["pieces"]),
    }


def _refused(found: Found) -> Found:
    return says.refusal(found["refused"]["code"], found["refused"]["detail"]) | {"may_go_on": False}


def _thing(folder: Path, answers: Answers, thing: Found) -> Found:
    its = {
        key: thing[key]
        for key in (
            "id",
            "role",
            "frame",
            "box",
            "outline",
            "colour",
            "pieces",
            "many_colours",
            "cut_off",
            "comes_later",
        )
    }
    called = names.thing(thing["colour"])  # before anybody has said what it is
    return its | {"say": answers.label(thing["id"]), "called": called, "picture": _picture(folder, thing)}


def _piece(folder: Path, piece: Found) -> Found:
    return {key: piece[key] for key in ("id", "frame", "box", "outline", "small")} | {
        "picture": _picture(folder, piece)
    }


def _picture(folder: Path, its: Found) -> str:
    return f"/api/drafts/{folder.name}/{its['picture']}"
