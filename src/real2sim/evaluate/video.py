"""Real and simulated beside each other. In the video both panes are one picture, through one encoder and nothing
else."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np

from ..contract import Clip, Frames, Refused, media

COLUMNS, COLUMN = 4, 480  # of the sheet: pictures beside each other, and the width of one in px
AT_ONCE = 64  # frames of the clip in memory


class Cut:
    """A film, or drawn frames, of which only a part of every picture is shown: `box` is x, y, width and height."""

    def __init__(self, source: Clip | Frames, box: list[int]) -> None:
        x, y, width, height = box
        if (
            not (0 <= x and 0 <= y and x + width <= source.size[0] and y + height <= source.size[1])
            or width % 2
            or height % 2
        ):
            raise Refused("bad_crop", f"{box} is no part of a picture of {source.size}, with an even width and height")
        self._source, self._part, self.size = source, np.s_[:, y : y + height, x : x + width], (width, height)

    def __getattr__(self, name: str):
        return getattr(self._source, name)

    def __len__(self) -> int:
        return len(self._source)

    def read(self, *args: int, **more: int) -> np.ndarray:
        return self._source.read(*args, **more)[self._part]


def same_moments(clip: Clip, frames: Frames) -> np.ndarray:
    """The clip frame that belongs to each rendered frame. A render may cover a part of the clip."""
    if tuple(frames.size) != tuple(clip.size):
        raise Refused("other_grid", f"the frames are {frames.size}, the clip's working grid is {clip.size}")
    index = np.abs(clip.t[None] - frames.t[:, None]).argmin(1)
    if np.abs(clip.t[index] - frames.t).max() > 0.1 / clip.fps or np.any(np.diff(index) <= 0):
        raise Refused("other_clock", "a rendered frame belongs to no frame of the clip")
    return index


def moments_of(clip: Clip, frames: Frames, crop: list[int]) -> np.ndarray:
    """`same_moments` for pictures that show the whole frame or just this part of it."""
    whole = tuple(frames.size) == tuple(clip.size)
    return same_moments(clip if whole else Cut(clip, crop), frames)


def reader(source: Clip | Frames, number: np.ndarray | None = None, like: Clip | None = None) -> Callable:
    """Pictures by the clip's frame numbers, (n, H, W, 3). `number`: which frame of the clip each drawn one belongs
    to. `like`: a film, whose file keeps colour more coarsely than brightness; the pictures get their colours as
    coarse as it."""
    coarse = _colour_grid(like) if like else None

    def read(frames: np.ndarray) -> np.ndarray:
        rows = frames if number is None else np.searchsorted(number, frames)
        steps = np.unique(np.diff(rows))
        if len(steps) == 1:
            pictures = source.read(int(rows[0]), int(rows[-1]) + 1, int(steps[0]))
        else:
            pictures = np.concatenate([source.read(int(k), int(k) + 1) for k in rows])
        return np.stack([_coarse_colour(p, coarse) for p in pictures]) if coarse else pictures

    return read


def _colour_grid(clip: Clip) -> tuple[int, int] | None:
    """(width, height) in which the film keeps its colours, when that is less than the working grid."""
    file = media.probe(clip.video)
    grid = tuple(file[side] // (2 if half else 1) for side, half in zip(("width", "height"), file["chroma"]))
    return grid if grid[0] < clip.size[0] or grid[1] < clip.size[1] else None


def _coarse_colour(picture: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    size, whole = picture.shape[1::-1], picture.astype(np.float32)
    grey = whole @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    tint = cv2.resize(
        cv2.resize(whole - grey[..., None], grid, interpolation=cv2.INTER_AREA), size, interpolation=cv2.INTER_LINEAR
    )
    return np.clip(np.round(tint + grey[..., None]), 0, 255).astype(np.uint8)


def unbroken(frames: np.ndarray, count: int) -> np.ndarray:
    """The last so many of these frames that follow each other without a gap."""
    gaps = np.flatnonzero(np.diff(frames) != 1)
    return frames[gaps[-1] + 1 if len(gaps) else 0 :][-count:]


def identical(
    real: np.ndarray, drawn: np.ndarray, still: np.ndarray, folder: Path, fps: float, crf: int
) -> tuple[float, float]:
    """Share of the `still` pixels, film and drawing, that do not change from one frame to the next once both have
    gone through one encoder beside each other, as in the video that people see."""
    path, width = folder / "still.mp4", real.shape[2]
    media.write_video(path, np.concatenate([real, drawn], 2), fps, crf)
    green = media.read_video(path, (2 * width, real.shape[1]))[..., 1]
    same = green[1:] == green[:-1]
    return tuple(float(same[:, :, part][:, still].mean()) for part in (slice(width), slice(width, None)))


def pairs(clip: Clip, frames: Frames, which: np.ndarray | None = None) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """The clip's frame number, the real picture and the drawn one, pair after pair: `which` of the drawn frames, or
    all of them."""
    index = same_moments(clip, frames)
    which = np.arange(len(index)) if which is None else which
    for part in (which[k : k + AT_ONCE] for k in range(0, len(which), AT_ONCE)):
        first = index[part[0]]
        real = clip.read(int(first), int(index[part[-1]]) + 1)
        for k in part:
            yield int(index[k]), real[index[k] - first], frames.read(int(k), int(k) + 1)[0]


def side_by_side(clip: Clip, frames: Frames, swap: bool = False, number: bool = False) -> Iterator[np.ndarray]:
    """(H, 2 W, 3) pictures: real and simulated, untouched. `swap` puts the simulated one on the left."""
    for f, *panes in pairs(clip, frames):
        if number:
            panes = [_numbered(pane, f) for pane in panes]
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
