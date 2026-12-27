"""One take of the event: its real frames, the simulated ones, and damaged copies of the real ones, by clip frame number."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ..contract import Clip, Frames, Masks, Refused
from ..evaluate.video import same_moments
from .damage import damage


@dataclass
class Take:
    first: int
    video: np.ndarray  # (N, H, W, 3) the real frames from `first` on
    masks: Masks
    frames: Frames | None
    place: dict[int, int]  # clip frame -> its number among the simulated frames

    @classmethod
    def load(cls, clip: Clip, masks: Masks, frames: Frames | None, moments: Iterable[int]) -> Take:
        """From the first to the last of `moments`."""
        first, last = min(moments := list(moments)), max(moments)
        if not 0 <= first <= last < len(clip):
            raise Refused("clip_too_short", f"frames {first} to {last} are asked for, the clip has {len(clip)}")
        if tuple(masks.size) != tuple(clip.size):
            raise Refused("other_grid", f"the masks are {masks.size}, the clip's working grid is {clip.size}")
        index = [] if frames is None else same_moments(clip, frames)
        return cls(first, clip.read(first, last + 1), masks, frames, {int(f): k for k, f in enumerate(index)})

    @property
    def span(self) -> range:
        """All clip frames of `video`."""
        return range(self.first, self.first + len(self.video))

    def real(self, moments: Sequence[int]) -> list[np.ndarray]:
        return [np.array(self.video[f - self.first]) for f in moments]

    def simulated(self, moments: Sequence[int]) -> list[np.ndarray]:
        missing = [f for f in moments if f not in self.place]
        if missing:
            raise Refused("frames_missing", f"clip frames {missing} were not rendered")
        return [self.frames.read(self.place[f], self.place[f] + 1)[0] for f in moments]

    def damaged(self, moments: Sequence[int], name: str, level: float) -> list[np.ndarray]:
        return [damage(name, frame, self.things(f), level) for frame, f in zip(self.real(moments), moments)]

    def things(self, f: int) -> np.ndarray:
        """(H, W) bool: the pixels of everything that physics moves."""
        rows = np.flatnonzero(self.masks.frames == f)
        if not len(rows):
            raise Refused("masks_missing", f"clip frame {f} was not segmented")
        bits = [self.masks.bits[i][rows[0]] for i in self.masks.ids("dynamic")]
        return np.logical_or.reduce([np.unpackbits(b, axis=-1, count=self.masks.size[0]) for b in bits]).astype(bool)
