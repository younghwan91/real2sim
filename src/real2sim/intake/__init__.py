"""From a bare video to a draft of its recipe: what a program can find out, and a list of what it cannot.

`new` is the command `r2s new`. `docs/new-clip.md` tells an agent how to go on from there.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..contract import media
from .advice import refusal as refusal
from .event import Event, Thing, find_event
from .film import Film, open_film
from .names import ids, word
from .recipe import missing as missing
from .recipe import recipe_text
from .sheet import Tile, draw


@dataclass
class Draft:
    recipe: Path
    folder: Path  # with facts.json and sheet.jpg
    facts: dict[str, Any]

    def __str__(self) -> str:
        facts = self.facts
        rest = "never again" if facts["rest"] is None else "from {} to {}".format(*facts["rest"])
        lines = [f"careful: {warning}" for warning in facts["warnings"]]
        lines += [
            f"{len(facts['things'])} things; all but a driver are still up to frame {facts['still'][1]} and {rest}"
        ]
        lines += [
            f"  {t['id']:10} {t['role']:8} frame {t['frame']:3}, box {t['box']}, {t['story']}" for t in facts["things"]
        ]
        lines += [f"look at {self.folder / 'sheet.jpg'}, then complete {self.recipe}, see docs/new-clip.md. Missing:"]
        return "\n".join([*lines, *(f"  {gap}" for gap in missing(self.recipe))])


def new(video: Path, name: str | None, recipes: Path, runs: Path) -> Draft:
    """Writes `recipes/<name>.toml` and `runs/new/<name>/`. Raises Refused when the clip cannot be used."""
    name = re.sub(r"[^\w-]+", "-", name or video.stem).strip("-")
    recipe, folder = recipes / f"{name}.toml", runs / "new" / name
    if recipe.exists():
        raise ValueError(f"{recipe} is there already: delete it, or choose another name with --name")
    film = open_film(Path(os.path.abspath(video)))
    event = find_event(film.small, film.fps)
    facts = _facts(film, event)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False) + "\n")
    media.write_image(folder / "sheet.jpg", _sheet(film, event, facts))
    recipe.parent.mkdir(parents=True, exist_ok=True)
    recipe.write_text(recipe_text(film.path, recipes, facts))
    return Draft(recipe, folder, facts)


# --- what goes into facts.json and sheet.jpg ---------------------------------------------------------


def _facts(film: Film, event: Event) -> dict[str, Any]:
    things = [_row(name, thing, film.scale) for name, thing in zip(ids(event.things), event.things)]
    return {
        "video": film.facts,
        "first_frame": film.first,  # of the file; every frame number below counts from it
        "frames": event.count,
        "still": list(event.still),  # [first, stop) like `rest`
        "event": [min(thing.first for thing in event.things if thing.role != "driver"), event.end],
        "rest": event.rest and list(event.rest),
        "things": things,
        "left_out": [{"why": why, "box": _box(mask, film.scale)} for why, mask in event.left_out],
        "warnings": film.warnings + _warnings(film, event, [row["id"] for row in things]),
    }


def _warnings(film: Film, event: Event, names: list[str]) -> list[str]:
    """What the later steps, or whoever completes the recipe, must not find out by themselves."""
    rows = list(zip(names, event.things))
    drivers = [name for name, thing in rows if thing.role == "driver"]
    hidden = [name for name, thing in rows if thing.hidden]
    cut = [name for name, thing in rows if thing.cut and thing.role != "driver"]
    found = []
    if len(drivers) > 1:
        found.append(f"{' and '.join(drivers)} move by themselves, and the later steps can follow only one such thing")
    if any(thing.cut > 0.5 for _, thing in rows if thing.role == "driver"):
        found.append(
            "the driver hangs over the edge of the picture most of the time; if it is a hand, the clip cannot be used"
        )
    if hidden:
        found.append(
            f"{' and '.join(hidden)} cannot be seen in the first picture, and no later step can let a thing come in yet"
        )
    if many := [name for name, thing in rows if len(thing.paints) > 1]:
        found.append(
            f"parts of different colours move as one in {' and '.join(many)}; if they are several things, split them"
        )
    if cut:
        found.append(f"the edge of the picture cuts {' and '.join(cut)} off")
    if event.still[1] < film.fps / 2:
        found.append(
            f"nothing but the driver may move before the event, and that holds for {event.still[1]} frames only"
        )
    if any(thing.fate == "rests" for _, thing in rows if thing.role == "driver"):
        found.append("the driver lies still at the end; if nothing holds it, the clip starts too late to be used")
    if event.rest is None:
        found.append("something moves until the last frame, so nobody can say where the things come to rest")
    if event.count < len(film.small):
        found.append(f"somebody comes into the picture after the event; the frames from {event.count} on are left out")
    if event.left_out:
        found.append("something too small to be measured moves as well; it is outlined in grey on the sheet")
    return found


def _row(name: str, thing: Thing, scale: float) -> dict[str, Any]:
    return {
        "id": name,
        "role": thing.role,
        "color": word(thing.color),
        "rgb": thing.color.astype(int).tolist(),
        "frame": thing.frame,
        "box": _box(thing.mask, scale),
        "moves_from": thing.first,
        "rests_from": thing.last,
        "in_first_picture": not thing.hidden,
        "story": _story(thing),
    }


def _story(thing: Thing) -> str:
    if thing.role == "driver":
        return "moves by itself from the first frame on"
    comes = "is not in the first picture, " if thing.hidden else ""
    ends = {"rests": f"rests from frame {thing.last} on", "gone": "is not in the last picture", "moves": "never rests"}
    return f"{comes}moves from frame {thing.first} on, {ends[thing.fate]}"


def _box(mask: np.ndarray, scale: float) -> list[int]:
    """x0, y0, x1, y1 on the working grid."""
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    return [round(v * scale) for v in (x, y, x + width, y + height)]


def _sheet(film: Film, event: Event, facts: dict[str, Any]) -> np.ndarray:
    shown: dict[int, dict[str, np.ndarray]] = {0: {}}
    for row, thing in zip(facts["things"], event.things):
        shown.setdefault(thing.frame, {})[row["id"]] = thing.mask
    tiles = [Tile(0, "the first picture, with all that moves", shown.pop(0), dict(event.left_out))]
    tiles += [Tile(frame, " and ".join(marks), marks, {}) for frame, marks in sorted(shown.items())]
    begin, end = facts["event"]
    tiles += [Tile(round(begin + part * (end - begin)), "during the event", {}, {}) for part in (0.35, 0.75)]
    tiles.append(Tile(event.count - 1, "the last picture", {}, {}))
    return draw(film.frames, tiles)
