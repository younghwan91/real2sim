"""A clip and drawn frames whose pictures say which one they are, so that a test reads it back out of a film or a screen: the number
stands in 8 black and white cells at the left end of a band and once more at its right end. The film is dark, the drawing light."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from real2sim.contract import Clip, Frames, media

SIZE = W, H = 384, 216
CELLS, CELL = 8, W // 24
BAND = slice(H // 9, 2 * H // 9)
FILM, DRAWING = 70, 150  # grey level around the band
FPS = 30
BEFORE = 3  # pictures of the file before the clip begins


def picture(number: int, grey: int) -> np.ndarray:
    made = np.full((H, W, 3), grey, np.uint8)
    cells = np.repeat([[235 if number >> bit & 1 else 20 for bit in range(CELLS)]], CELL, axis=1)[..., None]
    made[BAND, : CELLS * CELL] = made[BAND, W - CELLS * CELL :] = cells
    return made


def read(made: np.ndarray) -> tuple[int, int, int]:
    """The number at the left end, the one at the right end, and the grey level of the middle: which side it is."""
    row = made[(BAND.start + BAND.stop) // 2, :, 1]
    left, right = (row[start + CELL // 2 :: CELL][:CELLS] > 128 for start in (0, W - CELLS * CELL))
    return *(int(sum(1 << bit for bit in np.flatnonzero(end))) for end in (left, right)), int(
        made[H // 2 :, :, 1].mean()
    )


def clip(folder: Path, count: int = 40) -> Clip:
    file = folder / "real.mp4"
    media.write_video(file, np.stack([picture(max(n, 0), FILM) for n in range(-BEFORE, count)]), FPS)
    return Clip.load(Clip(file, SIZE, np.arange(count) / FPS, first_frame=BEFORE).save(folder / "clip"))


def drawing(folder: Path, numbers: Sequence[int]) -> Frames:
    """Drawn pictures of these frames of the clip."""
    images = folder / "drawn" / "images"
    images.mkdir(parents=True)
    for k, number in enumerate(numbers):
        media.write_image(images / f"{k:06d}.png", picture(number, DRAWING))
    return Frames.load(Frames(images, SIZE, np.asarray(numbers) / FPS, renderer="test@1").save(folder / "frames"))
