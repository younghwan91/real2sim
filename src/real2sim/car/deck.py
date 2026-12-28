"""Reads the text files of an LS-DYNA model: cards of fixed columns under a `*KEYWORD`; `$` begins a comment.

Only what pictures and wiring need is read; an engine reads the files itself. An option of these keywords that is not known here has other
columns, so it is refused and never passed over.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from ..contract import Refused

READ = ("*NODE", "*ELEMENT_SHELL", "*ELEMENT_SOLID", "*PART", "*SECTION_SHELL")
YIELDS = ("*MAT_PIECEWISE_LINEAR_PLASTICITY", "*MAT_MODIFIED_PIECEWISE_LINEAR_PLASTICITY")
SPRINGS = ("*MAT_SPRING", "*MAT_DAMPER")  # a stiffness stands where the others have their density


@dataclass
class Model:
    """In the units and with the numbers of the files."""

    title: str = ""
    nodes: list[tuple[float, ...]] = field(default_factory=list)  # number, x, y, z
    shells: list[list[int]] = field(default_factory=list)  # part, then four nodes
    solids: list[list[int]] = field(default_factory=list)  # part, then eight nodes
    parts: dict[int, tuple[str, int, int]] = field(default_factory=dict)  # name, section, material
    thickness: dict[int, float] = field(default_factory=dict)  # of a section of shells
    density: dict[int, float] = field(default_factory=dict)  # of a material
    modulus: dict[int, float] = field(default_factory=dict)  # Young's, of a material that has one
    strength: dict[int, float] = field(default_factory=dict)  # stress at which a material begins to yield
    part_sets: dict[int, list[int]] = field(default_factory=dict)
    turning: list[tuple[int, list[float]]] = field(
        default_factory=list
    )  # a set of parts, a point of the axis it turns about
    recorded: dict[str, int] = field(default_factory=dict)  # the makers' word for a sensor -> its node


def read(archive: Path) -> Model:
    """All files of a zip as one model, without what a file of it only sets up beside the model: a wall, another car."""
    decks = {}
    with zipfile.ZipFile(archive) as packed:
        for name in sorted(packed.namelist()):
            if name.lower().endswith((".key", ".k")):
                with io.TextIOWrapper(packed.open(name), "latin-1") as text:
                    decks[Path(name).name] = list(_cards(text.read()))
    if not decks:
        raise Refused("no_deck", f"{archive.name} holds no .key file")
    beside = {lines[0].strip() for deck in decks.values() for word, lines in deck if word == "*INCLUDE_TRANSFORM"}
    model = Model()
    for name, deck in decks.items():
        for keyword, lines in deck if name not in beside else ():
            _take(model, keyword, lines)
    return model


def _cards(text: str) -> Iterator[tuple[str, list[str]]]:
    """Every keyword with the lines under it, without comments."""
    keyword, lines = "", []
    for line in text.splitlines():
        if line.startswith("*"):
            yield keyword, lines
            keyword, lines = line.split()[0].upper(), []
        elif not line.startswith("$"):
            lines.append(line)
    yield keyword, lines


def _take(model: Model, keyword: str, lines: list[str]) -> None:
    """One card into the model. A line may be empty: then all its values are the defaults."""
    if keyword in READ and any("," in line for line in lines):
        raise Refused("free_format", f"{keyword} has commas between its values; only fixed columns are read")
    if keyword.startswith(tuple(f"{name}_" for name in READ)):
        raise Refused(
            "unknown_card", f"{keyword}: with this option the columns are others than those of {', '.join(READ)}"
        )
    if keyword == "*TITLE":
        model.title = model.title or lines[0].strip()
    elif keyword == "*NODE":
        filled = (line for line in lines if line.strip())
        model.nodes += [(int(line[:8]), *(_float(line[at : at + 16]) for at in (8, 24, 40))) for line in filled]
    elif keyword == "*ELEMENT_SHELL":
        model.shells += [_element(line, 4) for line in lines if line.strip()]
    elif keyword == "*ELEMENT_SOLID":
        model.solids += [_element(line, 8) for line in lines if line.strip()]
    elif keyword == "*PART":
        for name, numbers in zip(lines[::2], lines[1::2]):
            part, section, material = _ints(numbers, 10)[:3]
            model.parts[part] = name.strip(), section, material
    elif keyword == "*SECTION_SHELL":
        for numbers, thick in zip(lines[::2], lines[1::2]):
            model.thickness[int(numbers[:10])] = _float(thick[:10])
    elif keyword.startswith("*MAT_") and not keyword.startswith(SPRINGS):
        number = int(lines[0][:10])
        model.density[number] = _float(lines[0][10:20])
        if keyword in (*YIELDS, "*MAT_ELASTIC", "*MAT_RIGID"):
            model.modulus[number] = _float(lines[0][20:30])
        if keyword in YIELDS:
            model.strength[number] = _float(lines[0][40:50])
    elif keyword == "*SET_PART_LIST_TITLE":
        model.part_sets[int(lines[1][:10])] = [part for line in lines[2:] for part in _ints(line, 10) if part]
    elif keyword == "*INITIAL_VELOCITY_GENERATION":
        for what, where in zip(lines[::2], lines[1::2]):
            if what[10:20].strip() == "1" and what[20:30].strip(" 0.+-"):  # a number, or the name of one
                model.turning.append((int(what[:10]), [_float(where[at : at + 10]) for at in (0, 10, 20)]))
    elif keyword == "*DATABASE_HISTORY_NODE_ID":
        model.recorded.update({line[10:].strip(): int(line[:10]) for line in lines if line[10:].strip()})


def _element(line: str, corners: int) -> list[int]:
    """Part and nodes. One with fewer corners repeats its last node."""
    _, part, *nodes = _ints(line, 8)[: corners + 2]
    given = [node for node in nodes if node]
    return [part, *given, *given[-1:] * (corners - len(given))]


def _ints(line: str, width: int) -> list[int]:
    return [int(line[at : at + width].strip() or 0) for at in range(0, len(line.rstrip()), width)]


def _float(text: str) -> float:
    return float(text.strip() or 0)
