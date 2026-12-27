"""Can this video be used, and which part of it?"""

from __future__ import annotations

import itertools
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..contract import Refused, media
from ..ingest import checks

SMALL = 640  # px, the longer side of the pictures in which things are looked for; every number in px below them holds for it
LEAST_S = 1.0  # s; a shorter clip has no time to be still, to move and to come to rest
SHAKE = 1.5  # px of the working grid; a camera that moves this far has been touched
HOLD = 0.5  # px, what `ingest.clip` allows


@dataclass
class Film:
    path: Path
    size: tuple[int, int]  # working grid, as `ingest.clip` makes it
    fps: float
    first: int  # frame of the file that is frame 0 of everything below
    frames: np.ndarray  # (F, H, W, 3) on the working grid
    small: np.ndarray  # (F, h, w, 3), the same smaller
    facts: dict
    warnings: list[str]

    @property
    def scale(self) -> float:
        """Working pixels per pixel of `small`."""
        return self.frames.shape[2] / self.small.shape[2]


def open_film(path: Path) -> Film:
    """Reads the video and refuses what nobody could measure in. Only the part in which the camera stands still is kept."""
    info = _probe(path)
    size = checks.working_size(info["width"], info["height"], 720)
    count, fps, warnings = info["n_frames"], 1 / float(np.median(np.diff(info["times"]))), []
    if info["times"][-1] < LEAST_S:
        raise Refused("too_short", f"the video lasts {info['times'][-1]:.1f} s, and {LEAST_S:.0f} s are the least")
    if count * size[0] * size[1] * 3 > media.CACHE_BYTES[1]:
        most = int(media.CACHE_BYTES[1] / (size[0] * size[1] * 3 * fps))
        raise Refused(
            "too_long",
            f"the video lasts {info['times'][-1]:.0f} s, and at {fps:.0f} frames per second {most} s are the most",
        )
    slowed = _recorded_fps(path)
    if slowed and slowed > 1.1 * fps:
        raise Refused("slow_motion", f"it was filmed at {slowed:.0f} frames per second and plays at {fps:.0f}")
    frames = media.read_video(path, size)
    if np.percentile(frames[:: max(1, count // 8)].max(-1), 95) < 50:
        raise Refused("too_dark", "even the brightest parts of the picture are nearly black")
    first, stop, motion = _steady(frames, fps)
    frames = frames[first:stop]
    small = _smaller(frames)
    _no_cut(small, first)
    again = checks.repeated(frames)
    if len(again) > max(2, 0.02 * len(frames)):
        raise Refused("repeated_frames", f"{len(again)} of {len(frames)} frames repeat the one before")
    _, even = checks.steady_times(info["times"])
    if not even:
        warnings.append("the time between frames is not constant; the times in the file are used")
    if np.isnan(motion):
        warnings.append("there is too little texture to see whether the camera stands still")
    elif motion > HOLD:
        warnings.append(f"the camera moves by {motion:.1f} px; `ingest.clip` refuses more than {HOLD} px")
    if first or stop < count:
        warnings.append(f"the camera shakes in the frames before {first} and from {stop} on; they are left out")
    facts = {
        "file": str(path),
        "width": info["width"],
        "height": info["height"],
        "frames": count,
        "fps": round(fps, 3),
        "seconds": round(float(info["times"][-1]), 2),
        "even_clock": even,
        "working_size": list(size),
        "camera_moves_px": None if np.isnan(motion) else round(motion, 2),
    }
    return Film(path, size, fps, first, frames, small, facts, warnings)


def _probe(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"there is no file {path}")
    try:
        return media.probe(path)
    except ValueError as error:
        raise Refused("hdr" if "HDR" in str(error) else "unreadable", str(error)) from None
    except subprocess.CalledProcessError as error:
        raise Refused("unreadable", f"ffprobe says: {error.stderr.strip()[-200:]}") from None


def _recorded_fps(path: Path) -> float | None:
    """Android writes into slow motion how fast it was really filmed."""
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format_tags=com.android.capture.fps",
        "-of",
        "json",
        str(path),
    ]
    tags = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)["format"].get(
        "tags", {}
    )
    return float(next(iter(tags.values()))) if tags else None


def _steady(frames: np.ndarray, fps: float) -> tuple[int, int, float]:
    """The part around the middle in which the camera stands still, and how far it moves there. Whoever starts and stops the
    recording by hand shakes it at both ends."""
    count = len(frames)
    picks = np.unique(np.linspace(0, count - 1, max(9, round(count / fps * 4)) | 1).astype(int))
    middle = len(picks) // 2
    sample = np.stack([frames[t] for t in (picks[middle], *picks)])
    motion = checks.camera_motion(sample, range(1, len(sample)))
    motion[(motion > SHAKE) & (_rim(sample) < 0.005)] = np.nan  # a large thing moves, and little else has texture
    moved = np.flatnonzero(motion > SHAKE)
    before, behind = moved[moved < middle], moved[moved > middle]
    first = int(picks[before[-1] + 1]) if len(before) else 0
    stop = int(picks[behind[0] - 1]) + 1 if len(behind) else count
    held = motion[(picks >= first) & (picks < stop)]
    level = float(np.nanpercentile(held, 80)) if np.isfinite(held).mean() > 0.5 else float("nan")
    if stop - first < LEAST_S * fps or level > 2 * HOLD:
        raise Refused(
            "moving_camera", f"the whole picture moves, by up to {np.nanmax(motion):.0f} px of {frames.shape[2]}"
        )
    return first, stop, level


def _rim(sample: np.ndarray) -> np.ndarray:
    """The share of the edge of the picture that looks different from the first one, for each of the others. A camera that
    moves changes it."""
    height, width = sample.shape[1:3]
    wide = max(2, round(0.04 * width))
    rim = np.ones((height, width), bool)
    rim[wide:-wide, wide:-wide] = False
    smooth = [cv2.GaussianBlur(picture, (0, 0), 0.8) for picture in sample]
    return np.array([(cv2.absdiff(picture, smooth[0]).max(-1)[rim] > 10).mean() for picture in smooth[1:]])


def _smaller(frames: np.ndarray) -> np.ndarray:
    scale = SMALL / max(frames.shape[1:3])
    size, how = (
        (round(frames.shape[2] * scale), round(frames.shape[1] * scale)),
        cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    return np.stack([cv2.resize(frame, size, interpolation=how) for frame in frames])


def _no_cut(small: np.ndarray, first: int) -> None:
    """A cut shows as one step from frame to frame that is far larger than the steps before and after it."""
    steps = np.array([(cv2.absdiff(a, b).max(-1) > 25).mean() for a, b in itertools.pairwise(small)])
    around = np.max([steps[:-4], steps[1:-3], steps[3:-1], steps[4:]], axis=0)
    step = steps[2:-2]
    jumps = np.flatnonzero((step > 0.005) & (step > 4 * around + 0.008) | (step > 0.15) & (step > 2.5 * around)) + 3
    if len(jumps):
        raise Refused("cut", f"the picture jumps at frame {first + int(jumps[0])}: the video is cut there")
