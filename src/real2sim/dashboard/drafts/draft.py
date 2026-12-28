"""What the page shows of a draft: its film with the checks, the things, the questions, what stands in the way, and what it will cost."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any

from .. import names
from . import price as prices
from . import questions, recipes, says, takes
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
ASKS_FOR_A_PART = {"too_long"}  # refusals after which somebody can go on with a part of the same film
KNOWN_AT = {"reading": 1, "looking": 4, "over": 5}  # so many checks are done when the first look is there
EXAMPLE = {"en": "Example", "ko": "예제"}
SHORT = 24  # letters of a file's name behind what is in the video
LEAST_CHOICE_S = 3.0  # of a shorter film there is no part to choose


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
        **{key: [] for key in ("things", "aside", "questions", "obstacles", "better")},
        "open": None,
        "price": None,
    }
    if found["stage"] != "over":
        return its | {"state": "looking"}
    if found["refused"] and found["refused"]["of"] == "film":
        return its | {"state": "refused", "refused": _refused(found)}
    answers = Answers(found, said)
    if answers.refused:
        return its | {"state": "refused", "refused": _refused(found, answers) | {"may_go_on": True}}
    if not set(said) - {"part"} and (why := takes.hopeless(answers.seeming)):
        meant = [_thing(folder, answers, thing) for thing in answers.things if thing["id"] in why["things"]]
        return its | {"state": "refused", "refused": why | {"detail": "", "may_go_on": True}, "things": meant}
    chain, obstacles = takes.choose(answers.scene)
    asked = questions.asked(answers)
    still_open = questions.first_open(asked, obstacles)
    ready = still_open is None and not obstacles
    return its | {
        "title": named(about, answers.title()),
        "state": "ready" if ready else "open",
        "things": [_thing(folder, answers, thing) for thing in answers.things],
        "aside": [_piece(folder, piece) for piece in answers.aside],
        "questions": asked,
        "open": still_open,
        "obstacles": obstacles,
        "better": takes.better(chain, answers.scene),
        "when": answers.when,
        "ground": {"wall": found["ground"]["wall"] if "wall" in chain.asks else None},
        "several": chain.several,
        "price": _price(folder, answers, its, ready),
    }


def _price(folder: Path, answers: Answers, its: Found, ready: bool) -> Found:
    """What the run would cost, without the steps that an earlier one has done with the same answers."""
    chain, found = recipes.base(answers, its["example"]), answers.found
    asked = chain, folder / found["clip"], recipes.length(answers)
    whole = left = recipes.price(*asked)
    kept: frozenset[str] = frozenset()
    if ready and its["job"]:
        with tempfile.TemporaryDirectory() as place:
            kept = recipes.kept(recipes.write(Path(place), folder, answers, its["example"]))
        left = recipes.price(*asked, kept)
    return {
        "usd": round(left.usd, 2),
        "at_most_usd": max(math.ceil(left.at_most_usd * 10), 1) / 10 if whole.runtimes else 0.0,
        "minutes": round(left.seconds / 60, 1),
        "kept": len(kept),
        "first": prices.FIRST,
    }


def named(about: Found, shows: says.Say | None = None) -> says.Say:
    """What a draft is called: as its file, and before that what is in it as soon as somebody has said so. Many a video shows six wooden blocks, and so
    does the example."""
    number = f" {about['number']}" if about.get("number", 1) > 1 else ""
    if about["name"] is None:
        return {way: f"{word}{number}" + (f": {shows[way]}" if shows else "") for way, word in EXAMPLE.items()}
    file = f"{about['name']}{number}"
    short = file if len(file) <= SHORT else f"{file[:SHORT].rstrip()}…"
    return {way: f"{shows[way]} ({short})" if shows else file for way in ("en", "ko")}


def _at(folder: Path, name: str) -> str:
    """The address of a file. Another part of the film gives other pictures under the same names, and a browser asks for none of them twice."""
    file = folder / name
    return f"api/drafts/{folder.name}/{name}" + (f"?{file.stat().st_mtime_ns // 10**6}" if file.exists() else "")


def _film(folder: Path, found: Found) -> Found:
    first = next((name for name in ("frame-0.jpg", "first.jpg") if (folder / name).exists()), None)
    chosen = first is not None and found.get("seconds", 0) > LEAST_CHOICE_S
    refused = found["refused"] and found["refused"]["of"] == "film"  # then it is made when somebody wants to see it
    return {
        "seconds": found.get("seconds"),
        "fps": found.get("fps"),
        "size": found.get("size"),
        "count": found.get("count"),
        "part": found.get("part"),
        "strip": f"api/drafts/{folder.name}/strip.jpg" if chosen else None,
        "first": first and _at(folder, first),
        "film": _at(folder, "film.mp4") if found.get("preview") or (refused and first) else None,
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
        "seconds": f"{found['count'] / fps if 'count' in found else part[1] - part[0]:.1f}",
        "late": f"{part[0] + found.get('late_s', 0):.1f}",
        "fps": f"{fps:.0f}",
        "from": f"{part[0]:.0f}",
        "to": f"{part[1]:.0f}",
        "begin": f"{event[0] / fps:.1f}" if event else "",
        "count": sum(piece["role"] != "driver" and not piece["small"] for piece in found["pieces"]),
    }


def _refused(found: Found, answers: Answers | None = None) -> Found:
    area = "things" if answers and answers.chain.several else ""  # what to film instead hangs on the chain
    return says.refusal(found["refused"]["code"], found["refused"]["detail"], area) | {"may_go_on": False}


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
    alike = answers.like.get(thing["id"])  # None: it drives
    return its | {
        "like": alike,
        "say": answers.label(thing["id"]),
        "called": called,
        "picture": _picture(folder, thing),
    }


def _piece(folder: Path, piece: Found) -> Found:
    return {key: piece[key] for key in ("id", "frame", "box", "outline", "small")} | {
        "picture": _picture(folder, piece)
    }


def _picture(folder: Path, its: Found) -> str:
    return _at(folder, its["picture"])
