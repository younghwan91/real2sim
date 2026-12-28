"""The text of an LS-DYNA model: cards with their lines, and tables of numbers in fixed columns."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from ...car.deck import cards


@dataclass
class Card:
    keyword: str  # with its options, "*ELEMENT_SHELL"
    lines: list[str] = field(default_factory=list)  # without comments. An empty one holds defaults


@dataclass(frozen=True)
class Part:
    """The deck's numbers of a part and of what stands behind it."""

    number: int
    title: str
    section: int
    material: int


def read(text: str) -> list[Card]:
    return [Card(keyword, [line.rstrip() for line in lines]) for keyword, lines in cards(text) if keyword]


def write(written: Iterable[Card]) -> str:
    return "".join(f"{card.keyword}\n" + "".join(f"{line}\n" for line in card.lines) for card in written)


def words(line: str, width: int = 10) -> list[str]:
    return [line[at : at + width].strip() for at in range(0, len(line), width)]


def ints(line: str, width: int = 10) -> list[int]:
    return [int(word or 0) for word in words(line, width)]


def number(line: str, column: int, width: int = 10) -> float:
    return float(line[column * width : (column + 1) * width].strip() or 0)


def table(given: Iterable[Card], keyword: str, columns: int, width: int = 8) -> np.ndarray:
    """(rows, columns) whole numbers of all cards of this keyword; what is left empty is 0."""
    lines = [line for card in given if card.keyword == keyword for line in card.lines if line.strip()]
    text = np.array([line[: columns * width] for line in lines], f"S{columns * width}").view(f"S{width}")
    text = np.char.strip(text)
    return np.where(text == b"", b"0", text).astype(np.int64).reshape(len(lines), columns)


def numbered(given: Iterable[Card], keyword: str) -> dict[int, Card]:
    """The cards whose keyword begins like this, by the number in their first column."""
    return {int(card.lines[0][:10]): card for card in given if card.keyword.startswith(keyword)}


def made_of(
    parts: dict[int, tuple[str, int, int]], given: list[Card], elements: np.ndarray, laws: tuple[str, ...]
) -> list[Part]:
    """The parts of these elements whose material is of one of these laws."""
    materials = numbered(given, "*MAT")
    mine = [Part(number, *parts[number]) for number in np.unique(elements[:, 1]).tolist()]
    return [part for part in mine if materials[part.material].keyword in laws]


def without(given: list[Card], parts: list[Part]) -> list[Card]:
    """The makers' cards without those that the engine gets in its own format."""
    numbers = {part.number for part in parts}
    gone = {"*SECTION_SHELL": {part.section for part in parts}, "*MAT": {part.material for part in parts}}
    gone["*SECTION_SOLID"] = gone["*SECTION_SHELL"]
    return [new for card in given if (new := _without(card, numbers, gone))]


def _without(card: Card, parts: set[int], gone: dict[str, set[int]]) -> Card | None:
    if card.keyword in ("*ELEMENT_SHELL", "*ELEMENT_SOLID"):
        return Card(card.keyword, [line for line in card.lines if line.strip() and int(line[8:16]) not in parts])
    if card.keyword == "*PART":
        pairs = zip(card.lines[::2], card.lines[1::2])
        kept = [line for name, numbers in pairs if int(numbers[:10]) not in parts for line in (name, numbers)]
        return Card(card.keyword, kept) if kept else None
    for keyword, numbers in gone.items():
        if card.keyword.startswith(keyword) and int(card.lines[0][:10]) in numbers:
            return None
    return card


def reckoned(text: str, known: dict[str, float]) -> float:
    """The value of a number, or of an expression of parameters such as `&DUM_1*.035+1e-3`."""
    return _reckon(ast.parse(re.sub(r"&(\w+)", r"\1", text).strip(), mode="eval").body, known)


def _reckon(node: ast.expr, known: dict[str, float]) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        return known[node.id.upper()]
    if isinstance(node, ast.UnaryOp):
        return -_reckon(node.operand, known)
    does = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    return does[type(node.op)](_reckon(node.left, known), _reckon(node.right, known))
