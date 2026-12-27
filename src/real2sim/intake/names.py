"""Names for things nobody has named yet: the word for their colour."""

from __future__ import annotations

import colorsys
from collections import Counter

import numpy as np

from .event import Thing

HUES = (
    (20, "red"),
    (40, "orange"),
    (75, "yellow"),
    (165, "green"),
    (255, "blue"),
    (320, "purple"),
    (345, "pink"),
    (360, "red"),
)


def word(color: np.ndarray) -> str:
    """For a median sRGB colour, 0..255."""
    hue, saturation, value = colorsys.rgb_to_hsv(*(np.asarray(color, float) / 255))
    hue *= 360
    if value < 0.2:
        return "black"
    if saturation < 0.25:
        return "white" if value > 0.7 else "grey"
    name = next(name for end, name in HUES if hue <= end)
    if name == "red" and saturation < 0.62 and value > 0.5:
        return "pink"
    if name in ("red", "orange") and (value < 0.5 or (name == "orange" and saturation < 0.5)):
        return "brown" if hue > 10 or value < 0.35 else name
    return name


def ids(things: list[Thing]) -> list[str]:
    """One id per thing; things of one colour are numbered in the order of the list."""
    words = ["driver" if thing.role == "driver" else word(thing.color) for thing in things]
    count, seen = Counter(words), Counter()
    names = []
    for name in words:
        seen[name] += 1
        names.append(name if count[name] == 1 else f"{name}_{seen[name]}")
    return names
