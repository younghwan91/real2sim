"""Draws the pairs of a screen. Simulated, damaged and real sides come out of the same lines, whichever process draws a pair, so that
nothing but their content can tell them apart."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .picture import beside, cut, sheet
from .protocol import Pair
from .takes import Take

Panes = list[np.ndarray]


def shows(pair: Pair) -> set[int]:
    """The takes in the picture."""
    return {1, 2} if pair.kind == "real" else {pair.take} - {0}


def sides(pair: Pair, takes: Mapping[int, Take], design: Mapping[str, Any]) -> tuple[Panes, Panes]:
    """(the real side, the other one) of a test, a damaged or a real pair. `design` holds `windows`, `crops` and `levels`."""
    moments, take = design["windows"][pair.window], takes.get(pair.take)
    if pair.kind == "real":
        both = takes[1].real(moments), takes[2].real(moments)
    elif pair.kind == "sight":
        both = take.real(moments), take.damaged(moments, pair.damage, design["levels"][pair.damage])
    else:
        both = take.real(moments), take.simulated(moments)
    real, other = ([cut(frame, design["crops"][pair.crop]) for frame in side] for side in both)
    return real, other


def file(folder: Path, pair: Pair) -> Path:
    return folder / f"{pair.judge:02d}" / f"{pair.name}.png"


def save(folder: Path, pair: Pair, real: Panes, other: Panes) -> None:
    left, right = (other, real) if pair.side == "left" else (real, other)
    file(folder, pair).parent.mkdir(parents=True, exist_ok=True)
    picture = Image.fromarray(beside(sheet(left), sheet(right)))
    picture.save(file(folder, pair), compress_level=1)  # three times faster than the default
