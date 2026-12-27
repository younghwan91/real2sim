"""The table and the wall around things that never left them: no frame of such a clip shows them empty.

A look whose plate had to be guessed under the things also holds what the film showed beside them while everything lay still, `filmed`.
At rest the picture is that film. Where our light changes since then, it changes with it, and what our light got wrong at rest is
forgotten there: a shadow that has moved on must not leave the edge of the old one behind.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..contract import Appearance
from ..contract.look import Layers

FILE = "filmed.npz"  # in the look's textures, until the contract has a place for it
AROUND = (
    12.0  # px, sigma of the neighbourhood whose change of light counts: so far beside its place a drawn shadow may end
)
FORGET = 12.0  # a change of light by a tenth leaves a third of what was wrong at rest
SOFT = 1.2  # px: drawn light is smoothed by this much, or its noise would show in the still parts of the picture
DARK = 0.02


def keep(folder: Path, picture: np.ndarray, known: np.ndarray) -> None:
    """Stores the surfaces as filmed: linear scene light (H, W, 3), and (H, W) bool where they are seen."""
    np.savez_compressed(folder / FILE, picture=np.asarray(picture, np.float16), known=np.asarray(known, bool))


def filmed(look: Appearance) -> tuple[np.ndarray, np.ndarray] | None:
    path = Path(look.textures) / FILE if look.textures else None
    if path is None or not path.is_file():
        return None
    with np.load(path) as stored:
        return stored["picture"].astype(np.float32), stored["known"].astype(np.float32)


def settled(now: Layers, rest: Layers, look: Appearance) -> Layers:
    """`now` with a light on the surfaces that makes `rest`, drawn at a time when everything lay still, look as filmed."""
    given = filmed(look)
    if given is None:
        return now
    picture, known = given
    height, width = now.alpha.shape
    if picture.shape[:2] != (height, width):
        picture, known = (cv2.resize(x, (width, height), interpolation=cv2.INTER_AREA) for x in (picture, known))
    smooth = lambda x, s: cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), s)
    before, after = smooth(rest.shadow, SOFT), smooth(now.shadow, SOFT)
    base = np.maximum(look.plate - np.minimum(rest.gloss0, look.plate), 1e-4)
    share = np.clip((picture - np.minimum(rest.gloss1, picture)) / base, 0, 4)
    change = np.abs(np.log((after + DARK) / (before + DARK))).mean(-1)
    weight = known * (1 - np.clip(rest.alpha, 0, 1)) * np.exp(-FORGET * smooth(change, AROUND))
    lit = after + weight[..., None] * (share - before)
    return replace(now, lit=np.maximum(lit, 0) * np.maximum(now.open, 1e-6), open=np.maximum(now.open, 1e-6))
