"""Writes the recipe of a new clip: the steps of the domino recipe, with this clip's inputs, things and frame numbers.

A copy, not `extends`: whoever extends a recipe keeps its inputs, and the second take or a stage entry of the domino would
reach the new clip without a word.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from ..core import PROJECT

MODEL = PROJECT / "recipes" / "domino.toml"
# Phases of the domino clip: nothing but the stick moves up to frame 80, the blocks move in 88 to 128, all rest from 160 on.
STILL, BEGIN, END, REST, COUNT = 81, 88, 128, 160, 240
FRAMES = {"still", "driver", "driver_frames", "rest", "event", "sheet"}  # params that are frames of the clip
# Params that describe the domino clip and mean nothing here.
OWN = {"tape", "pieces", "rounding_mm", "credit", "wall", "exposure_s", "readout_s"}

DRAFTED = "# Drafted by `r2s new`"
HEAD = f"""\
{DRAFTED}: the steps of recipes/domino.toml with the things and the frame numbers of this clip. What nobody can tell
# without looking at the pictures is missing. `r2s check` names it and docs/new-clip.md explains it. Only what moves is listed:
# whatever stands still and could be touched has to be added.
#   label    what the thing is and what it is made of, such as "purple wooden block": the friction is guessed from it
#   surface  one word for all things of one material and finish, such as "block"
#   kind     box, sphere or cylinder
#   size_m   metres, of one thing at least: the three edges of a box, diameter and length of a cylinder, diameter of a sphere
"""
NEEDED = "# needed: label, surface", "# needed: label, surface, kind, size_m"
SUPPORT = 'needed: params = {{ materials = {{ support = "..." }} }}, what the table or floor is made of; in the domino it is {}'
SHUTTER = (
    "needed: exposure_s and readout_s among the params, in seconds: how long the shutter was open, and how much later the last row "
    "was read than the first. The smear and the bend of fast edges show them; in the domino they are 0.015 and 0.031"
)
WALL = "wall = true, when a wall stands behind the table and its foot is the strongest line above the things"
LIMITS = "The limits are the domino's. A clip that needs others gets a file gates-<clip>.toml beside them, before its first result."


def recipe_text(video: Path, folder: Path, facts: dict[str, Any]) -> str:
    """The file, to be written into `folder`."""
    steps, results = _steps(facts)
    lines = [
        *HEAD.splitlines(),
        *(f"# Careful: {warning}." for warning in facts["warnings"]),
        "",
        *(line for thing in facts["things"] for line in _thing(thing)),
        "[inputs]",
        f"clip = {_toml(_path(video, folder))}",
    ]
    for name, step in steps.items():
        lines += ["", f"[steps.{name}]", f"use = {_toml(step['use'])}"]
        lines += [f"{key} = {_toml(step[key])}" for key in ("inputs", "params", "runtime", "seed") if step.get(key)]
        lines += [f"# {remark}" for remark in step.get("remarks", ())]
    lines += ["", "[results]", *(f"{name} = {_toml(ref)}" for name, ref in results.items())]
    return "\n".join(lines) + "\n"


def missing(recipe: Path) -> list[str]:
    """What a person or an agent still has to say in a draft before it can run."""
    text = recipe.read_text()
    if not text.startswith(DRAFTED):
        return []
    raw = tomllib.loads(text)
    things, wanting = raw.get("objects", []), {}
    for thing in things:
        needed = {"label": "what it is and what it is made of"}
        if thing.get("role") in ("dynamic", "static"):
            needed["kind"] = "box, sphere or cylinder"
        if needed := ", ".join(f"{key} ({what})" for key, what in needed.items() if key not in thing):
            wanting.setdefault(needed, []).append(str(thing.get("id")))
    gaps = [f"{', '.join(ids)}: {needed}" for needed, ids in wanting.items()]
    if not any("size_m" in thing for thing in things):
        gaps.append("size_m of at least one thing, in metres: nothing in a video tells how large it is")
    for name, step in raw.get("steps", {}).items():
        if step.get("use") == "sysid.priors" and "support" not in step.get("params", {}).get("materials", {}):
            gaps.append(f"step {name}: params.materials.support (what the table or floor is made of)")
        if step.get("use") == "track.poses" and not {"exposure_s", "readout_s"} <= step.get("params", {}).keys():
            gaps.append(f"step {name}: params.exposure_s and params.readout_s (the comment there says what they are)")
    return gaps


def _path(video: Path, folder: Path) -> str:
    """Relative inside the project, so that the recipe holds in every copy of it, and without the name of a home folder."""
    if video.is_relative_to(PROJECT):
        return os.path.relpath(video, folder)
    return f"~/{video.relative_to(Path.home())}" if video.is_relative_to(Path.home()) else str(video)


def _thing(thing: dict[str, Any]) -> list[str]:
    prompt = f"prompt = {_toml({'frame': thing['frame'], 'box': thing['box']})}"
    lines = [f"[[objects]] # {thing['story']}", f"id = {_toml(thing['id'])}", f"role = {_toml(thing['role'])}"]
    if thing["role"] == "driver":  # a box around a stick gives its bare wood without the tape on it
        return [*lines, f"# `segment.track` finds it by its motion; only if that goes wrong: {prompt}", NEEDED[0], ""]
    return [*lines, prompt, NEEDED[1], ""]


# --- the steps -------------------------------------------------------------------------------------


def _steps(facts: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    model = tomllib.loads(MODEL.read_text())
    steps = _without(model["steps"], {name for name in model["inputs"] if name != "clip"})
    drivers = [thing["id"] for thing in facts["things"] if thing["role"] == "driver"]
    if not drivers and "dress" in steps:  # it gives a turning stick its looks
        del steps["dress"]
        steps = {name: step | {"inputs": _instead(step["inputs"], "dress", "register")} for name, step in steps.items()}
    steps = {name: _for_clip(step, facts, drivers) for name, step in steps.items()}
    steps["film"]["params"] = _part(facts)
    return steps, {name: ref for name, ref in model["results"].items() if ref.split(".")[0] in steps}


def _without(steps: dict[str, Any], gone: set[str]) -> dict[str, Any]:
    """The steps that need none of these inputs, directly or through others."""
    left = {}
    for name, step in steps.items():
        if any(str(ref).split(".")[0] in gone for ref in step.get("inputs", {}).values()):
            gone = gone | {name}
        else:
            left[name] = step
    return left


def _instead(inputs: dict[str, str], old: str, new: str) -> dict[str, str]:
    return {key: new if ref == old else ref for key, ref in inputs.items()}


def _part(facts: dict[str, Any]) -> dict[str, float]:
    """What `ingest.clip` has to cut off."""
    first, count, fps = facts["first_frame"], facts["frames"], facts["video"]["fps"]
    part = {"start_s": round(first / fps, 4)} if first else {}
    return part | ({"duration_s": round(count / fps, 4)} if first + count < facts["video"]["frames"] else {})


def _for_clip(step: dict[str, Any], facts: dict[str, Any], drivers: list[str]) -> dict[str, Any]:
    params, remarks = {}, []
    for name, value in step.get("params", {}).items():
        if name == "materials":
            remarks.append(SUPPORT.format(value["support"]))
        elif name in FRAMES:
            frames = None if name.startswith("driver") and not drivers else _moved(value, facts)
            params |= {} if frames is None else {name: frames}
        elif name not in OWN:
            params[name] = value
    if step["use"] == "shapes.dress":
        params["thing"] = drivers[0]
    remarks += {"register.solve": [WALL], "track.poses": [SHUTTER], "evaluate.summary": [LIMITS]}.get(step["use"], [])
    return step | {"params": params, "remarks": remarks}


def _moved(value: Any, facts: dict[str, Any]) -> Any:
    """Frame numbers of the domino clip, however nested, in the same phase of this clip. None: it has no such phase."""
    if isinstance(value, list):
        moved = [_moved(v, facts) for v in value]
        if None in moved:
            return (
                None
                if all(isinstance(v, int) for v in value) and len(value) == 2
                else [v for v in moved if v is not None]
            )
        return sorted(set(moved)) if all(isinstance(v, int) for v in moved) and len(moved) > 2 else moved
    still, (begin, end), rest, count = facts["still"][1], facts["event"], facts["rest"], facts["frames"]
    if value >= REST - 1 and not rest:
        return None
    first = rest[0] if rest else count
    here = [0, 4, STILL - 1, STILL, BEGIN, END, REST - 1, REST, COUNT - 1, COUNT]
    there = [0, min(4, still - 2), still - 1, still, begin, end, first - 1, first, count - 1, count]
    return round(float(np.interp(value, here, there)))


# --- TOML ------------------------------------------------------------------------------------------


def _toml(value: Any) -> str:
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{key} = {_toml(v)}" for key, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_toml, value)) + "]"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return repr(value)
