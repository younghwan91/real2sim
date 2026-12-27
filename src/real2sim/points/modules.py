"""Where marked places on the surface of things are in every frame. One word in the recipe says who follows them:

- `points.track`: CoWTracker2, the most exact one on our test films (`cowtracker2/`). **Its licence allows noncommercial
  research only, and the same holds for its results: these tracks and whatever is made from them.**
- `points.robotracker`: RoboTracker, Apache-2.0 (`robotracker/`).
- `points.lucas_kanade`: OpenCV, no network and no GPU. A place that something passes in front of is lost to it for good.

All else is the same for the three: which places are chosen (`choose.py`), how they are put right (`match.py`) and what their
sigma means (`trust.py`).
"""

from __future__ import annotations

import time
from importlib import import_module

import cv2
import numpy as np

from ..contract import Clip, Job, Masks, Refused, Runtime, Tracks, module
from . import choose, lucas_kanade, network
from .match import soften
from .trust import settle

SEEN = 0.6  # how surely a network must see a place; its makers scored both with this
OUTLINE = 3  # px by which the masks may be too small
FEWEST = 4  # with fewer places nothing can be said about neighbours

PARAMS = {
    "things": None,  # ids out of the masks; None: all but the background
    "start": None,  # the frame in which the places are chosen; None: for every thing the first calm one
    "count": 200,  # squares a thing is divided into, for a place each; up to four in one with much to see
    "hold": 0.1,  # px: no place where noise alone would move its window by more
    "least": 12,  # places a thing has to keep
}
FILES = {"inputs": {"clip": Clip, "masks": Masks}, "outputs": {"tracks": Tracks}, "params": PARAMS}


@module(
    "points.track",
    **FILES,
    runtime=Runtime(where="modal", image="points.cowtracker2", gpu="L40S", cpu=4, memory_gb=16, timeout_s=900),
)
def with_cowtracker2(job: Job) -> None:
    """CoWTracker2 (arXiv 2612.37752), FAIR Noncommercial Research License. 18 GB of GPU memory for 240 frames."""
    _track(job, "cowtracker2")


@module(
    "points.robotracker",
    **FILES,
    runtime=Runtime(where="modal", image="points.robotracker", gpu="T4", cpu=4, memory_gb=16, timeout_s=900),
)
def with_robotracker(job: Job) -> None:
    """RoboTracker (arXiv 2611.35306), Apache-2.0. 4 GB of GPU memory for 240 frames."""
    _track(job, "robotracker")


@module("points.lucas_kanade", **FILES)
def with_lucas_kanade(job: Job) -> None:
    """The pyramid of Lucas and Kanade in OpenCV 5.1, Apache-2.0."""
    _track(job, "lucas_kanade")


def _track(job: Job, tracker: str) -> None:
    clip, masks, asked = job.load("clip"), job.load("masks"), job.params
    if clip.static_camera is False:
        raise Refused("moving_camera", "a place that only seems to move cannot be told from one that does")
    if len(masks.frames) != len(clip):
        raise Refused("masks_missing", f"{len(masks.frames)} of {len(clip)} frames have masks")
    things = list(asked["things"] or masks.ids("dynamic", "driver", "static"))
    if unknown := sorted(set(things) - set(masks.ids())):
        raise ValueError(f"the masks do not name {', '.join(unknown)}; they name {', '.join(masks.ids())}")
    if asked["start"] is not None and not 0 <= asked["start"] < len(clip):
        raise ValueError(f"start is {asked['start']}; the clip has the frames 0 to {len(clip) - 1}")

    frames = clip.read()
    shown = {thing: masks.mask(thing) for thing in things}
    uv, start, of, refused = _choose(frames, shown, asked)
    began = time.perf_counter()
    path, sure, own = _follow(tracker, frames, uv, start, np.any(list(shown.values()), axis=0))
    terms = import_module(f"{__package__}.{tracker}").TERMS  # they go along with the result: see the licences above
    job.note(tracker=tracker, terms=terms, follow_seconds=round(time.perf_counter() - began, 1))

    grey, seen, sigma = [soften(frame) for frame in frames], sure >= SEEN, np.empty(sure.shape)
    alike = np.empty(sure.shape, bool)
    for n, (thing, mask) in enumerate(shown.items()):
        on = of == n
        seen[:, on] &= _on(mask, path[:, on])
        path[:, on], sigma[:, on], alike[:, on] = settle(
            grey, mask, uv[on], int(start[on][0]), path[:, on], seen[:, on], own
        )
    outside = ((path < 0) | (path > clip.size)).any(-1)
    path[outside], sigma[outside], seen[outside] = np.nan, np.nan, False
    far = np.linalg.norm(path - uv, axis=-1) > 3 * sigma + 1
    kept = _kept(shown, of, seen & alike, asked["least"])
    job.save(
        "tracks",
        Tracks(
            size=clip.size,
            objects=things,
            frames=np.arange(len(clip)),
            t=clip.t,
            uv=path,
            visible=seen,
            sigma=sigma,
            object=of,
            start=start,
            moves=(far & seen).sum(0) >= 3,
            terms=terms,
        ),
    )
    each = [(thing, of == n) for n, thing in enumerate(things)]
    job.note(
        start={thing: int(start[on][0]) for thing, on in each},
        chosen={thing: int(on.sum()) for thing, on in each},
        refused=refused,
        kept=kept,
        sigma_px={thing: round(float(np.median(sigma[seen & on])), 3) for thing, on in each},
    )


def _choose(frames: np.ndarray, shown: dict[str, np.ndarray], asked: dict) -> tuple:
    """The places (N, 2), the frame of each, the number of its thing, and how many squares of each thing were refused."""
    if absent := [thing for thing, mask in shown.items() if not mask.any()]:
        raise Refused("not_seen", f"the masks show nothing of {', '.join(absent)}")
    noise, masks = choose.noise(frames), list(shown.values())
    starts = choose.still(frames, masks) if asked["start"] is None else [int(asked["start"])] * len(masks)
    uv, refused = [], {}
    for (thing, mask), f in zip(shown.items(), starts):
        blurred = choose.blur(frames[f], mask[f], noise)
        found, plain = choose.places(blurred, mask[f], asked["count"], asked["hold"])
        refused[thing] = len(plain)
        if len(found) < max(asked["least"], FEWEST):
            raise Refused(
                "too_few_points",
                f"{thing} is too plain: in frame {f} only {len(found)} places can be held, {asked['least']} are needed",
            )
        uv.append(found)
    counts = [len(found) for found in uv]
    return np.concatenate(uv), np.repeat(starts, counts), np.repeat(np.arange(len(uv)), counts), refused


def _follow(tracker: str, frames: np.ndarray, uv: np.ndarray, start: np.ndarray, shown: np.ndarray) -> tuple:
    """Where the tracker puts the places, how surely it sees them, and how many px it is off in general."""
    if tracker == "lucas_kanade":
        return *lucas_kanade.follow(frames, uv, start), lucas_kanade.OWN
    package = import_module(f"{__package__}.{tracker}")
    box = network.around(shown, package.SIZE)
    path, sure = network.follow(package.load(), package.SIZE, frames, uv, start, box)
    return path, sure, package.OWN * (box[2] - box[0]) / package.SIZE[0]


def _on(mask: np.ndarray, path: np.ndarray) -> np.ndarray:
    """(F, N) whether a place lies on what the mask shows of the thing in that frame, or next to it."""
    height, width = mask.shape[1:]
    wide = np.ones((2 * OUTLINE + 1, 2 * OUTLINE + 1), np.uint8)
    x, y = (np.nan_to_num(path[..., n], nan=-1).clip(-1, side).astype(int) for n, side in enumerate((width, height)))
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    for f, frame in enumerate(mask):
        grown = cv2.dilate(frame.astype(np.uint8), wide)
        inside[f] &= grown[y[f].clip(0, height - 1), x[f].clip(0, width - 1)] > 0
    return inside


def _kept(shown: dict[str, np.ndarray], of: np.ndarray, seen: np.ndarray, least: int) -> dict[str, int]:
    """How many places of each thing were seen, and looked as they did, in at least half of the frames that show it."""
    kept = {}
    for n, (thing, mask) in enumerate(shown.items()):
        there = mask.any((1, 2))
        kept[thing] = int((seen[np.ix_(there, of == n)].mean(0) >= 0.5).sum())
        if kept[thing] < least:
            raise Refused(
                "too_few_points",
                f"of {(of == n).sum()} places on {thing} only {kept[thing]} could be told in half of its frames, {least} are needed",
            )
    return kept
