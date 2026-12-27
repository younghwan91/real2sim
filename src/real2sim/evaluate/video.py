"""Real and simulated beside each other. In the video both panes are one picture, through one encoder and nothing else."""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from ..contract import Clip, Frames, Refused

COLUMNS, COLUMN = 4, 480  # of the sheet: pictures beside each other, and the width of one in px


def same_moments(clip: Clip, frames: Frames) -> np.ndarray:
    """The clip frame that belongs to each rendered frame. A render may cover a part of the clip."""
    if tuple(frames.size) != tuple(clip.size):
        raise Refused("other_grid", f"the frames are {frames.size}, the clip's working grid is {clip.size}")
    index = np.abs(clip.t[None] - frames.t[:, None]).argmin(1)
    if np.abs(clip.t[index] - frames.t).max() > 0.1 / clip.fps or np.any(np.diff(index) <= 0):
        raise Refused("other_clock", "a rendered frame belongs to no frame of the clip")
    return index


def side_by_side(clip: Clip, frames: Frames, swap: bool = False, number: bool = False) -> Iterator[np.ndarray]:
    """(H, 2 W, 3) pictures: real and simulated, untouched. `swap` puts the simulated one on the left."""
    index = same_moments(clip, frames)
    real = clip.read(int(index[0]), int(index[-1]) + 1)
    for k, f in enumerate(index):
        panes = [real[f - index[0]], frames.read(k, k + 1)[0]]
        if number:
            panes = [_numbered(pane, int(f)) for pane in panes]
        yield np.concatenate(panes[::-1] if swap else panes, axis=1)


def _numbered(pane: np.ndarray, number: int) -> np.ndarray:
    pane = pane.copy()
    for color, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
        cv2.putText(pane, str(number), (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, width, cv2.LINE_AA)
    return pane


def sheet(clip: Clip, frames: Frames, numbers: list[int]) -> np.ndarray:
    """These frames of the clip as one picture: real above simulated, four such pairs to a row."""
    rendered = {int(f): k for k, f in enumerate(same_moments(clip, frames))}
    if missing := [f for f in numbers if f not in rendered]:
        raise Refused("bad_frame", f"no pair for {missing}: the render has frames {min(rendered)} to {max(rendered)}")
    pairs = []
    for f in numbers:
        pair = clip.read(f, f + 1)[0], frames.read(rendered[f], rendered[f] + 1)[0]
        size = (COLUMN, round(COLUMN * clip.size[1] / clip.size[0]))
        pairs.append(np.concatenate([_numbered(cv2.resize(p, size, interpolation=cv2.INTER_AREA), f) for p in pair]))
    if len(pairs) > COLUMNS:
        pairs += [np.zeros_like(pairs[0])] * (-len(pairs) % COLUMNS)
    rows = [np.concatenate(pairs[i : i + COLUMNS], axis=1) for i in range(0, len(pairs), COLUMNS)]
    return np.concatenate(rows)
