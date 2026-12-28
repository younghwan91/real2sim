"""The recipe of a draft: a chain, and what is true of this film. `r2s run` takes the file as it is."""

from __future__ import annotations

import functools
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from ...contract import media
from ...core import discover
from ...core.recipe import load
from ...core.store import Store, digest, step_key
from . import price as prices
from . import takes
from .answers import Answers

HEAD = "# Made in the dashboard: a chain, and what somebody has said about the film. Change it there."
EXAMPLE = Path(__file__).with_name("example.toml")
BESIDE_S = 0.2  # before and after the event, shown slowly as well
# A fact of the right kind for everything that a chain asks, to know its price before anybody has answered.
ANY = {
    "exposure_s": 0.01,
    "readout_s": 0.01,
    "still": [0, 9],
    "driver": [0, 8],
    "rest": [20, 30],
    "wall": False,
    "support": "wood",
}
ANY |= {"event": [9, 20]}


def base(answers: Answers, example: bool) -> Path:
    """What the recipe extends: the chain that takes the scene, or the stand-ins of the example."""
    return EXAMPLE if example else Path(takes.path(takes.choose(answers.scene())[0]))


@functools.lru_cache(maxsize=256)
def price(chain: Path, clip: Path, its: prices.Clip, kept: frozenset[str] = frozenset()) -> prices.Price:
    discover.discover()
    facts = [f"facts.{name}={json.dumps(value)}" for name, value in ANY.items()]
    return prices.of(load(chain, clip, facts), its, kept)


def kept(recipe: Path) -> frozenset[str]:
    """The steps that a run would take from the store, because an earlier one has done them with the same answers."""
    discover.discover()
    its, store = load(recipe), Store()
    keys: dict[tuple[str, str], str] = {}  # of what is there, by step or source and output
    for name, source in its.sources.items():
        if entry := store.load("source", _digest(source.path, source.path.stat().st_mtime_ns)):
            keys |= {(name, output): made["key"] for output, made in entry.record["outputs"].items()}
    found, waiting = set(), dict(its.steps)
    while ready := [name for name, step in waiting.items() if all(ref in keys for ref in step.inputs.values())]:
        for name in ready:
            step = waiting.pop(name)
            inputs = {asked: keys[ref] for asked, ref in step.inputs.items()}
            key = step_key(step.module, step.params, step.runtime.image, step.seed, inputs)
            if (entry := store.load(step.module.name, key)) and not entry.record["refusal"]:
                found.add(name)
                keys |= {(name, output): made["key"] for output, made in entry.record["outputs"].items()}
    return frozenset(found)


@functools.lru_cache(maxsize=64)
def _digest(video: Path, changed: int) -> str:
    return digest(video)


def length(found: dict[str, Any]) -> prices.Clip:
    return prices.Clip(found["count"], tuple(found["size"]))


def place(folder: Path) -> Path:
    """Where the recipe of a draft lies. A run, and with it the scene, is called after it."""
    return folder / f"{folder.name}.toml"


def write(path: Path, answers: Answers, example: bool) -> Path:
    """Writes the recipe, with the time limits that make its highest price true."""
    found, chain, clip = answers.found, base(answers, example), path.parent / answers.found["clip"]
    lines = [HEAD, "", f"extends = {_toml(os.path.relpath(chain, path.parent))}", ""]
    for thing in sorted(answers.things, key=lambda thing: thing["role"] != "driver"):
        lines += ["[[objects]]", *_rows(_object(answers, thing)), ""]
    lines += ["[inputs]", *_rows({"clip": found["clip"]}), "", "[facts]", *_rows(_facts(answers))]
    if not example:
        lines += ["", "[steps.film.params]", *_rows(_part(clip, found))]
        lines += ["", "[steps.prior.params.materials]", *_rows(_materials(answers))]
    for step, limit in price(chain, clip, length(found)).limits.items():
        lines += ["", f"[steps.{step}.runtime]", *_rows({"timeout_s": limit})]
    part = path.with_name(f".{uuid.uuid4().hex}.toml")  # a run may read the old one now
    part.write_text("\n".join(lines) + "\n")
    return part.replace(path)


def _object(answers: Answers, thing: dict[str, Any]) -> dict[str, Any]:
    """A thing as the chain wants it. What sets it all going is found by its motion, unless somebody has drawn a box around it."""
    name, driver, label = thing["id"], thing["role"] == "driver", answers.label(thing["id"])
    its = {
        "id": name,
        "label": label["ko" if re.search("[가-힣]", label["en"]) else "en"],
        "role": thing["role"],
        "surface": _surfaces(answers)[name],
    }
    if not driver:
        size = answers.size(name)
        its |= {"kind": answers.what(name)["shape"], "size_m": size["size_m"], "size_sigma": size["sigma"]}
    if not driver or not thing["pieces"]:
        its["prompt"] = {"frame": thing["frame"], "box": thing["box"]}
    return its


def _surfaces(answers: Answers) -> dict[str, str]:
    """One plain word for all things that are called the same and are made of the same: they share friction."""
    words = {thing["id"]: answers.starter["kind"] for thing in answers.things if thing["role"] == "driver"}
    given: dict[tuple[str, str], str] = {}
    for name in answers.like:
        what = answers.what(name)
        if (its := (what["name"], what["material"])) not in given:
            word = (re.findall("[a-z]+", what["name"].casefold()) or [what["material"].replace(" ", "_")])[-1]
            taken = {"support", *words.values()}
            given[its] = next(one for one in (word, *(f"{word}_{n}" for n in range(2, 99))) if one not in taken)
        words[name] = given[its]
    return words


def _materials(answers: Answers) -> dict[str, str]:
    """Of every surface: the words of a label might leave it open."""
    surfaces, said = _surfaces(answers), {"support": "$support"}
    for thing in answers.things:
        its = answers.starter if thing["role"] == "driver" else answers.what(thing["id"])
        said[surfaces[thing["id"]]] = its["material"]
    return said


def _facts(answers: Answers) -> dict[str, Any]:
    found, when, last = answers.found, answers.when, answers.found["count"] - 1
    begin, end = found["event"] or (when["still"], when["rest"])
    beside = round(BESIDE_S * found["fps"])
    return {
        **found["shutter"],
        "still": [0, when["still"]],
        "driver": [0, when["still"] - 1],
        "rest": [when["rest"], found["count"]],
        "wall": answers.ground["wall"],
        "support": answers.ground["material"],
        "event": [max(begin - beside, 0), min(end + beside, last)],
    }


def _part(clip: Path, found: dict[str, Any]) -> dict[str, float]:
    """Which part of the file is used, on its own clock."""
    times, first = media.probe(clip)["times"], found["first"]
    last = min(first + found["count"], len(times)) - 1
    long = float(times[last] - times[first] + np.median(np.diff(times)))
    return {"start_s": round(float(times[first]), 4), "duration_s": round(long, 4)}


def _rows(table: dict[str, Any]) -> list[str]:
    return [f"{key} = {_toml(value)}" for key, value in table.items()]


def _toml(value: Any) -> str:
    """What JSON writes is TOML as well, but for tables."""
    return "{ " + ", ".join(_rows(value)) + " }" if isinstance(value, dict) else json.dumps(value, ensure_ascii=False)
