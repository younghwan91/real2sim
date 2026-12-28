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
