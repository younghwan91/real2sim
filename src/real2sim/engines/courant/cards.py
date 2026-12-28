"""The text of an LS-DYNA model: cards with their lines, and tables of numbers in fixed columns."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

COMMENT = "$"


@dataclass
class Card:
    keyword: str  # with its options, "*ELEMENT_SHELL"
    lines: list[str] = field(default_factory=list)  # without comments. An empty one holds defaults


def read(text: str) -> list[Card]:
    cards: list[Card] = []
    for line in text.splitlines():
        if line.startswith("*"):
            cards.append(Card(line.split()[0].upper()))
        elif cards and not line.startswith(COMMENT):
            cards[-1].lines.append(line.rstrip())
    return cards


def write(cards: Iterable[Card]) -> str:
    return "".join(f"{card.keyword}\n" + "".join(f"{line}\n" for line in card.lines) for card in cards)


def words(line: str, width: int = 10) -> list[str]:
    return [line[at : at + width].strip() for at in range(0, len(line), width)]


def ints(line: str, width: int = 10) -> list[int]:
    return [int(word or 0) for word in words(line, width)]


def number(line: str, column: int, width: int = 10) -> float:
    return float(line[column * width : (column + 1) * width].strip() or 0)


def table(cards: Iterable[Card], keyword: str, columns: int, width: int = 8) -> np.ndarray:
    """(rows, columns) whole numbers of all cards of this keyword; what is left empty is 0."""
    lines = [line for card in cards if card.keyword == keyword for line in card.lines if line.strip()]
    text = np.array([line[: columns * width] for line in lines], f"S{columns * width}").view(f"S{width}")
    text = np.char.strip(text)
    return np.where(text == b"", b"0", text).astype(np.int64).reshape(len(lines), columns)
