"""What the page says about a run on its way: a function of the run's folder and of whether its process lives.

run.json       written by `r2s run` after every change
job.json, output.log, stopped.json     written by `jobs`: before the run, by the process, and when it was stopped
"""

from __future__ import annotations

import datetime
import math
import os
import re
import tomllib
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ...contract import Clip, media
from ...core import remote
from .. import Trouble, kept, notes
from . import pictures, price, says

STATES = {
    "cached": "kept",
    "refused": "refused",
    "failed": "failed",
}  # those that the page calls otherwise or looks for
OVER = {"done", "kept"}
LAST_WORDS = 1200  # characters of what a run printed
UNSEEN = price.Clip(240, (1280, 720))  # of a clip that is not here yet
DRAWN = price.Clip(60, (384, 216))  # that of recipes/offline.toml
CAP = re.compile("STOP: ")  # what `core.remote` says when the sum for this run is used up, and `spend.py` at its limits
TOTAL = re.compile(
    r"everything (\d+\.\d+) of (\d+\.\d+); this may cost (\d+\.\d+)"
)  # `spend.py`, about all runs on this computer

EMPTY: dict[str, Any] = {
    "state": "failed", "usd": 0.0, "seconds": 0.0, "left_s": None, "scene": None, "draft": None, "size": None, "trouble": None, "steps": []
}  # fmt: skip


def told(folder: Path, alive: bool, now: datetime.datetime | None = None) -> dict[str, Any]:
    """Everything the page shows about the run in this folder."""
    record, draft = notes.found(folder / "run.json"), (notes.found(folder / "job.json") or {}).get("draft")
    stopped = notes.found(folder / "stopped.json")
    going = "stopping" if stopped else "running"  # it ends its containers before it ends itself
    if record is None:
        trouble = None if alive else _stopped(stopped) or says.ended("never_began", _last_words(folder))
        state = going if alive else trouble.pop("state", "failed")
        return EMPTY | {"state": state, "trouble": trouble, "draft": draft}
    began = datetime.datetime.fromisoformat(record["started"])
    passed = ((now or datetime.datetime.now(datetime.UTC)) - began).total_seconds()
    clip, needs = _clip(folder, record), _needs(record)
    steps = [_step(name, row, alive) for name, row in record["steps"].items()]
    since = price.ends(needs, {step["step"]: step["seconds"] for step in steps})
    for step in steps:
        its = record["steps"][step["step"]]["module"]
        step["expected_s"] = round(price.took(its, clip), 1)
        if step["state"] == "running":
            step["seconds"] = round(
                max(passed - max((since[need] for need in needs[step["step"]]), default=0.0), 0.0), 1
            )
    steps = [next(step for step in steps if step["step"] == name) for name in _in_turn(needs)]
    trouble = None if alive else _trouble(record, steps, stopped)
    state = going if alive else trouble.pop("state") if trouble else "done"
    return {
        "state": state,
        "usd": record["cost_usd"] if "cost_usd" in record else sum(step["usd"] for step in steps),
        "seconds": round(passed if alive else record.get("seconds", 0.0), 1),
        "left_s": _left(needs, steps) if state == "running" else None,
        "scene": folder.name if state == "done" else None,
        "draft": draft,
        "size": list(clip.size),
        "trouble": trouble,
        "steps": steps,
    }


def picture(folder: Path, step: str) -> Path:
    """A JPEG of what the step has made, drawn at the first call."""
    record = notes.found(folder / "run.json")
    row = record and record["steps"].get(step)
    if not row or not (kind := _pictured(row)):
        raise Trouble(404, "no_such_picture", "There is no picture of this step.", "이 단계에는 그림이 없습니다.")
    output = next(name for name, its in row["outputs"].items() if its["type"] == kind)
    made = (folder / "artifacts" / f"{step}.{output}").resolve().parent.name  # in the store: the key of the step
    target = kept("steps", f"{made}-{step}.jpg")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{uuid.uuid4().hex}.jpg")
        media.write_image(part, np.ascontiguousarray(pictures.draw(folder, record, step)))
        os.replace(part, target)
    return target


# --- the steps --------------------------------------------------------------------------------------


def _step(name: str, row: dict[str, Any], alive: bool) -> dict[str, Any]:
    state = STATES.get(row["status"], row["status"])
    if not alive and state in ("running", "waiting"):
        state = "stopped"
    return {
        "step": name,
        "state": state,
        "say": says.step(row["module"]),
        "now": says.now(row["module"]),
        "seconds": 0 if state == "kept" else row["seconds"],
        "usd": row.get("cost_usd", 0.0),
        "picture": state in OVER and _pictured(row) is not None,
    }


def _pictured(row: dict[str, Any]) -> str | None:
    return pictures.kind(row) if row["status"] in ("done", "cached") else None


def _needs(record: dict[str, Any]) -> dict[str, set[str]]:
    steps = record["steps"]
    return {name: {ref.partition(".")[0] for ref in row["inputs"].values()} & set(steps) for name, row in steps.items()}


def _in_turn(needs: dict[str, set[str]]) -> list[str]:
    """The order of the recipe, but none before a step that it needs."""
    turn: list[str] = []
    while len(turn) < len(needs):
        turn.append(next(name for name, its in needs.items() if name not in turn and its <= set(turn)))
    return turn


def _left(needs: dict[str, set[str]], steps: list[dict[str, Any]]) -> int:
    """Seconds, if what is left takes as long as it did in earlier runs. A step that takes longer than that is nearly done."""
    rest = {step["step"]: max(step["expected_s"] - step["seconds"], step["expected_s"] / 10) for step in steps}
    rest |= {step["step"]: 0.0 for step in steps if step["state"] not in ("running", "waiting")}
    return round(max(price.ends(needs, rest).values(), default=0.0))


# --- how it ended ----------------------------------------------------------------------------------


def _trouble(
    record: dict[str, Any], steps: list[dict[str, Any]], stopped: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Why the run is over without being through: what the first step in the way says, or who stopped it."""
    for step in steps:
        row = record["steps"][step["step"]]
        if step["state"] == "refused":
            area = row["module"].partition(".")[0]
            refusal = says.refusal(row["refusal"]["code"], _public(row["refusal"]["detail"]), area)
            return refusal | {"state": "refused", "step": step["step"]}
        if step["state"] == "failed":
            how, values = _whose(row["error"])
            return says.ended(how, _public(row["error"]), **values) | {"state": "failed", "step": step["step"]}
    if all(step["state"] in OVER for step in steps):
        return None
    return _stopped(stopped) or says.ended("gone") | {"state": "stopped", "step": None}


def _stopped(stopped: dict[str, Any] | None) -> dict[str, Any] | None:
    return stopped and says.ended(stopped["why"]) | {"state": "stopped", "step": None}


def _whose(error: str) -> tuple[str, dict[str, Any]]:
    """A name under `[ended]`, and the numbers in its words."""
    if CAP.search(error):
        used, most, may = map(float, found.groups()) if (found := TOTAL.search(error)) else (0.0, math.inf, 0.0)
        if used + may < most:
            return "cap", {}
        return "total", {"usd": f"{most:g}", "more": 10 * math.ceil(most / 5)}
    return "account" if remote.CLOSED.search(error) else "broke", {}


def _last_words(folder: Path) -> str:
    log = folder / "output.log"
    return _public(log.read_text(errors="replace")[-LAST_WORDS:].strip()) if log.exists() else ""


def _public(text: str) -> str:
    """Without the name of the home folder."""
    return text.replace(str(Path.home()), "~")


# --- its files --------------------------------------------------------------------------------------


def _clip(folder: Path, record: dict[str, Any]) -> price.Clip:
    """How long the clip is and how large its pictures are: as it lies here, or as it was found before the run. And how many things the recipe names."""
    draft = (notes.found(folder / "job.json") or {}).get("draft")
    recipe = folder / f"{draft}.toml"
    things = len(tomllib.loads(recipe.read_text()).get("objects", ())) if recipe.exists() else UNSEEN.things
    here = sorted((folder / "artifacts").glob("*clip/clip.json"), key=lambda file: file.parent.name != "film.clip")
    if here:
        clip = Clip.load(here[0].parent)
        return price.Clip(len(clip), clip.size, things)
    if found := notes.found(folder.parent / "drafts" / str(draft) / "found.json"):
        return price.Clip(found["count"], tuple(found["size"]), things)
    return DRAWN if any(row["module"] == "synth.film" for row in record["steps"].values()) else UNSEEN
