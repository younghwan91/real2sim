"""The recipe of a new clip: its things, its video, and what a program can find out about it. The steps are those of a chain."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..core import PROJECT
from ..core.recipe import DRAFTED, is_draft, read

CHAIN = "chains/rigid.toml"
BESIDE_S = 0.2  # s before and after the event that the film shows slowly as well

HEAD = f"""\
{DRAFTED}. `r2s check` names what is still missing: nobody can tell it without looking at the pictures. Only what
# moves is listed: whatever stands still and could be touched has to be added.
#   label    what the thing is and what it is made of, such as "purple wooden block": the friction is guessed from it
#   surface  one word for all things of one material and finish, such as "block"
#   kind     box, sphere or cylinder
#   size_m   metres, of one thing at least: the three edges of a box, diameter and length of a cylinder, diameter of a sphere
"""
NEEDED = "label", "surface", "kind", "size_m"  # of a driver the first two


def recipe_text(video: Path, folder: Path, facts: dict[str, Any]) -> str:
    """The file, to be written into `folder`. What somebody has already said stands in it as well: about a thing in its row of
    `facts["things"]`, under the names of the recipe, and what the chain asks for in `facts["said"]`."""
    lines = [
        *HEAD.splitlines(),
        *(f"# Careful: {warning}." for warning in facts["warnings"]),
        "",
        f"extends = {_toml(CHAIN)}",
        "",
        *(line for thing in facts["things"] for line in _thing(thing)),
        "[inputs]",
        f"clip = {_toml(_path(video, folder))}",
        "",
        "[facts]",
        *(f"{name} = {_toml(value)}" for name, value in _answers(facts).items()),
    ]
    if part := _part(facts):
        lines += ["", "[steps.film]", f"params = {_toml(part)}"]
    return "\n".join(lines) + "\n"


def missing(recipe: Path) -> list[str]:
    """What a person or an agent still has to say in a draft before it can run."""
    raw, wanting = read(recipe), {}
    for thing in raw["objects"]:
        needed = {"label": "what it is and what it is made of"}
        if thing.get("role") in ("dynamic", "static"):
            needed["kind"] = "box, sphere or cylinder"
        if lacks := ", ".join(f"{key} ({what})" for key, what in needed.items() if key not in thing):
            wanting.setdefault(lacks, []).append(str(thing.get("id")))
    gaps = [f"{', '.join(ids)}: {lacks}" for lacks, ids in wanting.items()]
    if not any("size_m" in thing for thing in raw["objects"]):
        gaps.append("size_m of at least one thing, in metres: nothing in a video tells how large it is")
    return gaps + [f"{name}: {words}" for name, words in raw["asks"].items() if name not in raw["facts"]]


def drafted(video: Path, recipes: Path) -> Path | None:
    """The draft that was made of this video, whatever its name."""
    for recipe in sorted(recipes.glob("*.toml")):
        if is_draft(recipe) and Path(read(recipe)["inputs"]["clip"]["path"]).resolve() == video.resolve():
            return recipe
    return None


def _path(video: Path, folder: Path) -> str:
    """Relative inside the project, so that the recipe holds in every copy of it, and without the name of a home folder."""
    if video.is_relative_to(PROJECT):
        return os.path.relpath(video, folder)
    return f"~/{video.relative_to(Path.home())}" if video.is_relative_to(Path.home()) else str(video)


def _thing(thing: dict[str, Any]) -> list[str]:
    prompt, needed = f"prompt = {_toml({'frame': thing['frame'], 'box': thing['box']})}", NEEDED
    if thing["role"] == "driver":  # a box around a stick gives its bare wood without the tape on it
        prompt, needed = f"# `segment.track` finds it by its motion; only if that goes wrong: {prompt}", NEEDED[:2]
    lines = [f"[[objects]] # {thing['story']}", f"id = {_toml(thing['id'])}", f"role = {_toml(thing['role'])}", prompt]
    lines += [f"{key} = {_toml(thing[key])}" for key in (*NEEDED, "size_sigma", "mass_kg") if key in thing]
    if open_ones := [key for key in needed if key not in thing]:
        lines.append(f"# needed: {', '.join(open_ones)}")
    return [*lines, ""]


def _answers(facts: dict[str, Any]) -> dict[str, Any]:
    """What the pictures alone say of what the chain asks for, and what somebody has said, which counts more."""
    (first, stop), (begin, end), last = facts["still"], facts["event"], facts["frames"] - 1
    beside = round(BESIDE_S * facts["video"]["fps"])
    found = {
        "still": facts["still"],
        "driver": [first, stop - 1],
        "rest": facts["rest"],  # None: something moves until the end, and somebody has to decide
        "event": [max(begin - beside, 0), min(end + beside, last)],
    }
    return {name: value for name, value in found.items() if value} | facts.get("said", {})


def _part(facts: dict[str, Any]) -> dict[str, float]:
    """What `ingest.clip` has to cut off."""
    first, count, fps = facts["first_frame"], facts["frames"], facts["video"]["fps"]
    part = {"start_s": round(first / fps, 4)} if first else {}
    return part | ({"duration_s": round(count / fps, 4)} if first + count < facts["video"]["frames"] else {})


def _toml(value: Any) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(v)}" for key, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml, value)) + "]"
    return json.dumps(value, ensure_ascii=False)  # texts, numbers and truth values are written alike in both
