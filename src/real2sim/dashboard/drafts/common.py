"""What the page offers when it asks what a thing is, what it is made of and how large it is: `common.toml`, with the sizes of
`intake/known_sizes.toml`. And which of it fits what is seen in the picture."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ... import intake

Name = dict[str, Any]

_TABLE = tomllib.loads(Path(__file__).with_name("common.toml").read_text())
_SIZES = tomllib.loads(Path(intake.__file__).with_name("known_sizes.toml").read_text())
KNOWN = {row["name"]: row for row in (*_SIZES["thing"], *_SIZES["sheet"])}


def _say(row: dict[str, Any]) -> dict[str, str]:
    return {"en": row["en"], "ko": row["ko"]}


def _choices(kind: str) -> list[dict[str, Any]]:
    return [{"id": row["id"], "say": _say(row)} for row in _TABLE[kind]]


def _name(row: dict[str, Any]) -> Name:
    size, hollow = KNOWN[row["known"]] if "known" in row else {}, row.get("hollow", False)
    its = {"name": _say(row), "shape": row["shape"], "material": row["material"], "many": row.get("many")}
    its |= {"size_m": size.get("size_m"), "sigma": size.get("size_sigma"), "hollow": None if hollow == "?" else hollow}
    return its | {key: row.get(key) for key in ("mass_kg", "empty_kg", "wall_m", "usual_m")}


NAMES: list[Name] = [_name(row) for row in _TABLE["name"]]
SHAPES, MATERIALS, GROUNDS, STARTERS = (_choices(kind) for kind in ("shape", "material", "ground", "starter"))
PUSHERS = {row["id"]: row["label"] for row in _TABLE["starter"]}
LENGTHS = [
    {"id": row["known"], "say": _say(row), "m": KNOWN[row["known"]]["size_m"][: 2 if row.get("sheet") else 1]}
    for row in _TABLE["length"]
]  # `m`: both sides of a sheet of paper, of anything else its long side
SHEETS = {its["id"]: its["m"] for its in LENGTHS if len(its["m"]) == 2}
EDGES = {
    "box": 3,
    "cylinder": 2,
    "sphere": 1,
    "cup": 3,
    "other": 0,
}  # how many numbers a size has; a cup is wider at its upper rim
CLOSED = {"box", "cylinder", "sphere"}  # shapes that may be hollow
FITS = 0.15  # by so much of itself what is seen of a thing may differ from what one of a known size would show


def in_words(choices: Sequence[dict[str, Any]], name: str) -> dict[str, str]:
    """One of `MATERIALS` or `GROUNDS` in the middle of a sentence."""
    say = next((row["say"] for row in choices if row["id"] == name), {"en": name, "ko": name})
    return {"en": say["en"].lower(), "ko": say["ko"]}


def named(text: str) -> Name | None:
    """The common thing that somebody means, in either language."""
    said = text.strip().casefold()
    return next(
        (name for name in NAMES if said in (name["name"]["en"].casefold(), name["name"]["ko"].casefold())), None
    )


def fitting(shape: str, high: float, wide: float, scale: float | None) -> list[Name]:
    """All names, those first that can be a thing that is so many pixels high and wide. `scale`: metres of a pixel, when somebody has
    drawn a line of known length."""
    seen = high, wide, scale
    return sorted(NAMES, key=lambda name: (name["shape"] != shape, off(name, *seen) > FITS))


def sizes(shape: str, high: float, wide: float, scale: float | None) -> list[Name]:
    """Those of this shape whose size is known, the one that fits best first."""
    known = [name for name in NAMES if name["shape"] == shape and name["size_m"]]
    return sorted(known, key=lambda name: round(off(name, high, wide, scale), 1 if scale is None else 3))


def usual(name: Name | None, shape: str, high: float, wide: float) -> tuple[list[float], Name | None]:
    """How large a thing probably is that nobody can measure: as things of its name mostly are, or as large as that known thing which looks most like it.
    The second is that thing, if it was one."""
    if name and (size := name["size_m"] or name["usual_m"]):
        return size, None
    if known := sizes(shape, high, wide, None):
        return known[0]["size_m"], known[0]
    return next(other["usual_m"] for other in NAMES if other["shape"] == shape and other["usual_m"]), None


def off(name: Name, high: float, wide: float, scale: float | None) -> float:
    """How far what is seen is from such a thing, whichever side it stands on: 0.1 is a tenth. A camera on a table looks down by 10 to 40
    degrees, so a thing seems lower than it is, and its top adds to that; and it shows one or two of its sides."""
    if not name["size_m"]:
        return 0.0
    if name["shape"] == "sphere":
        far = abs(math.log(high / wide))
        return far + (abs(math.log(high * scale / name["size_m"][0])) if scale else 0.0)
    edges = sorted(name["size_m"] if name["shape"] == "box" else [name["size_m"][0], *name["size_m"]])
    ways = []
    for k, up in enumerate(edges):
        thin, deep = edges[:k] + edges[k + 1 :]
        least, most = 0.77 * up / math.hypot(thin, deep), (up + 0.6 * deep) / thin
        far = max(math.log(least * wide / high), math.log(high / wide / most), 0.0)
        ways.append(far + (abs(math.log(high * scale / up)) if scale else 0.0))
    return min(ways)


def size_from(shape: str, high: float, wide: float, scale: float) -> list[float]:
    """A first size of a thing beside which a line of known length lies, in whole millimetres. How deep it is nobody sees."""
    deep = 0.75 * wide  # most show a part of a second side
    round_ones = {"cylinder": (wide, high), "sphere": ((wide + high) / 2,), "cup": (wide, deep, high), "other": ()}
    metres = round_ones.get(shape, (deep, deep, high))
    return [max(round(length * scale, 3), 0.001) for length in metres]


def weight(name: Name, hollow: bool | None) -> float | None:
    """kg, where all things of this name weigh the same."""
    return name["empty_kg"] if hollow and name["empty_kg"] else name["mass_kg"]


def many(name: Name, count: int) -> str:
    """`6 wooden blocks`, `wooden block`."""
    word = name["name"]["en"]
    return (
        word if count == 1 else f"{count} {name['many'] or word + ('es' if word.endswith(('x', 's', 'ch')) else 's')}"
    )


def ids(choices: Sequence[dict[str, Any]]) -> set[str]:
    return {choice["id"] for choice in choices}
