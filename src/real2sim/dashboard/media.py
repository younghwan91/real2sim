"""A scene's films for a browser, which can seek them to the very picture: H.264, a key frame at least every half second, no picture
that waits for a later one, and on both sides the same moment at the same number.

`both.mp4` is the one to play. It has real above simulated in one picture, because two films that are started together are a
picture apart now and then, and one film is not. `real.mp4` and `simulated.mp4` are the sides alone, `preview.mp4` is the event as one picture, real left
of the middle and simulated right of it, and `both.jpg` is what to show until the film is there. Each is made when it is first asked for.

`contract.media.write_video` sets no key frames, and a change of the contract would run every step of every recipe again.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import threading
import uuid
from collections import defaultdict
from collections.abc import Callable, Iterable
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from ..contract import Clip, Frames, media
from ..evaluate import video

CRF, PREVIEW_CRF, PREVIEW_WIDTH = 14, 21, 960
KEYS_PER_S = 2
AROUND = 0.6, 0.8  # seconds that the preview shows before the event and after it
VERSION = 1  # of everything above: another one makes all films anew

Pair = Callable[[np.ndarray, np.ndarray], np.ndarray]
Event = tuple[float, float]  # the clip's time of the first and of the last thing that happens

_asked: dict[Path, threading.Lock] = defaultdict(threading.Lock)  # who asks for a file that is being made waits for it
_encoder = threading.Lock()  # one film at a time, so that the computer stays usable


def _above(real: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    return np.concatenate([real, drawn])


def _halves(real: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    middle = real.shape[1] // 2
    return np.concatenate([real[:, :middle], drawn[:, middle:]], axis=1)


SIDES: dict[str, Pair] = {
    "both.mp4": _above,
    "real.mp4": lambda real, _: real,
    "simulated.mp4": lambda _, drawn: drawn,
}
FILES = (*SIDES, "preview.mp4", "both.jpg")


def rate(frames: Frames) -> Fraction:
    """Pictures per second, as the fraction that is meant: 30, 30000/1001."""
    return Fraction((len(frames.t) - 1) / float(frames.t[-1] - frames.t[0])).limit_denominator(1001)


def file(clip: Clip, frames: Frames, name: str, event: Event | None = None) -> Path:
    """One of `FILES`. `event` is what the preview shows; without one it shows everything."""
    if name == "both.jpg":
        return _kept(clip, frames, name, lambda path: _still(clip, frames, path))
    if name == "preview.mp4":
        shown = _around(frames, event)
        size = _preview_size(frames.size)
        name = f"{shown[0]}-{shown[-1]}-{name}"
        return _kept(clip, frames, name, lambda path: _film(clip, frames, shown, _halves, path, PREVIEW_CRF, size))
    return _kept(clip, frames, name, lambda path: _film(clip, frames, None, SIDES[name], path, CRF))


def _around(frames: Frames, event: Event | None) -> np.ndarray:
    first, last = event or (-np.inf, np.inf)
    return np.flatnonzero((frames.t > first - AROUND[0] - 1e-6) & (frames.t < last + AROUND[1] + 1e-6))


def _preview_size(size: tuple[int, int]) -> tuple[int, int]:
    width = min(PREVIEW_WIDTH, size[0])
    return width, 2 * round(width * size[1] / size[0] / 2)


def _film(
    clip: Clip,
    frames: Frames,
    which: np.ndarray | None,
    pair: Pair,
    path: Path,
    crf: int,
    size: tuple[int, int] | None = None,
) -> None:
    pictures = (pair(real, drawn) for _, real, drawn in video.pairs(clip, frames, which))
    _encode(pictures, rate(frames), path, crf, size)


def _still(clip: Clip, frames: Frames, path: Path) -> None:
    [(_, real, drawn)] = video.pairs(clip, frames, np.array([0]))
    Image.fromarray(_above(real, drawn)).save(path, quality=92, subsampling=0)


def _kept(clip: Clip, frames: Frames, name: str, make: Callable[[Path], None]) -> Path:
    """The file of that name in the cache. Nobody ever finds half of one."""
    path = media.cache_dir() / "dashboard" / "films" / _stamp(clip, frames) / name
    with _asked[path]:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(f".{uuid.uuid4().hex}{path.suffix}")
            try:
                make(part)
                os.replace(part, path)
            finally:
                part.unlink(missing_ok=True)
    return path


def _stamp(clip: Clip, frames: Frames) -> str:
    """Another one as soon as a file behind the films is another. Reads none of them."""
    files = [Path(clip.video), *sorted(Path(frames.images).iterdir())]
    seen = [(str(one.resolve()), its.st_size, its.st_mtime_ns) for one in files for its in [one.stat()]]
    says = [VERSION, seen, clip.first_frame, clip.t.tolist(), list(clip.size), frames.t.tolist()]
    return hashlib.sha256(json.dumps(says).encode()).hexdigest()[:24]


def _encode(
    pictures: Iterable[np.ndarray], fps: Fraction, path: Path, crf: int, size: tuple[int, int] | None = None
) -> None:
    """(H, W, 3) uint8 pictures of one even size -> an mp4 of BT.709 colours, scaled to `size`."""
    pictures = iter(pictures)
    first = next(pictures)
    height, width = first.shape[:2]
    to = f"{size[0]}:{size[1]}:flags=area+accurate_rnd+full_chroma_int:" if size else ""
    right, down = media.CHROMA["left"]
    scale = f"scale={to}out_color_matrix=bt709:out_range=tv:out_h_chr_pos={right}:out_v_chr_pos={down}"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    command += ["-r", str(fps), "-i", "-", "-vf", scale, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]
    command += ["-threads", "2", "-bf", "0", "-g", str(max(1, int(fps / KEYS_PER_S)))]
    command += ["-pix_fmt", "yuv420p", "-chroma_sample_location", "left", "-colorspace", "bt709"]
    command += ["-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart"]
    # When ffmpeg gives up, its pipe breaks; its message is on stderr and its exit code is asked for below.
    with (
        _encoder,
        contextlib.suppress(BrokenPipeError),
        subprocess.Popen([*command, str(path)], stdin=subprocess.PIPE) as encoder,
    ):
        encoder.stdin.write(np.ascontiguousarray(first).data)
        for picture in pictures:
            encoder.stdin.write(np.ascontiguousarray(picture).data)
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)
