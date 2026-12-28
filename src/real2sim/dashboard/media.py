"""A scene's films for a browser, which can seek them to the very picture: H.264, a key frame at least every half second, no picture
that waits for a later one, and on both sides the same moment at the same number.

`both.mp4` is the one to play. It has real above simulated in one picture, because two films that are started together are a
picture apart now and then, and one film is not. `real.mp4` and `simulated.mp4` are the sides alone, and `both.jpg` is what to show until the film is there.
`preview.mp4` is the event as a small loop, real and simulated beside each other, and `preview.jpg` its middle. Each is made when it is first asked for.

`contract.media.write_video` sets no key frames, and a change of the contract would run every step of every recipe again.
"""

from __future__ import annotations

import contextlib
import functools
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
from . import kept

CRF, PREVIEW_CRF, PREVIEW_WIDTH = 14, 21, 640  # px of one side
KEYS_PER_S = 2
# Pictures a second. More than the first no screen shows; a film that was recorded with more is played with about the second
FASTEST, SLOWED = 61, 30
# Rows between the two sides of `both.mp4`, those of either edge, and cells of the number between them
SEAM, EDGE, BITS = 32, 12, 16
AROUND = 0.6, 0.8  # seconds as they are played that the preview shows before the event and after it
MADE_BY = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # other code makes other films

Pair = Callable[[np.ndarray, np.ndarray, int], np.ndarray]  # real, drawn, number of the picture
Event = tuple[float, float]  # the clip's time of the first and of the last thing that happens

_asked: dict[Path, threading.Lock] = defaultdict(threading.Lock)  # who asks for a file that is being made waits for it
_encoder = threading.Lock()  # one film at a time, so that the computer stays usable


def _above(upper: np.ndarray, lower: np.ndarray, number: int) -> np.ndarray:
    """Between the two both edges go on for a few rows: a codec keeps colour coarsely, and whoever scales a picture looks at the rows
    beside it, so the last row of one would take on colours of the other. In the middle stands the number of the picture as black and
    white cells, the lowest bit first, for browsers that do not know which one they show."""
    bit = np.arange(upper.shape[1]) * BITS // upper.shape[1]
    cells = np.uint8(255 * (number >> bit & 1))[None, :, None]
    code = np.broadcast_to(cells, (SEAM - 2 * EDGE, *upper.shape[1:]))
    end, begin = (np.repeat(edge, EDGE, axis=0) for edge in (upper[-1:], lower[:1]))
    return np.concatenate([upper, end, code, begin, lower])


def _beside(real: np.ndarray, drawn: np.ndarray, _: int) -> np.ndarray:
    return np.concatenate([real, drawn], axis=1)


SIDES: dict[str, Pair] = {
    "both.mp4": _above,
    "real.mp4": lambda real, _, __: real,
    "simulated.mp4": lambda _, drawn, __: drawn,
}
FILES = (*SIDES, "both.jpg", "preview.mp4", "preview.jpg")


def is_film(t: np.ndarray) -> bool:
    """Whether pictures of these times follow each other evenly. A renderer also draws single ones from here and there."""
    steps = np.diff(t)
    return len(steps) > 0 and bool(np.ptp(steps) < 0.1 * steps.mean())


def rate(t: np.ndarray) -> Fraction:
    """Pictures per second as they were recorded at these times, as the fraction that is meant: 30, 30000/1001."""
    return Fraction((len(t) - 1) / float(t[-1] - t[0])).limit_denominator(1001)


def plays(t: np.ndarray) -> Fraction:
    """Pictures per second of the files. A crash of a tenth of a second, recorded a hundred times, is seen as slowly as it needs: slower by
    a number of one digit, 30 times and not 33.3, because that is what the page says."""
    its = rate(t)
    return its if its <= FASTEST else its / Fraction(f"{float(its / SLOWED):.0e}")


def slower(t: np.ndarray) -> float:
    """How many times longer the file lasts than what it shows."""
    return float(rate(t) / plays(t))


def file(clip: Clip, frames: Frames, name: str, event: Event | None = None) -> Path:
    """One of `FILES`. The previews show the event, and without one everything."""
    if name in SIDES:
        return _kept(clip, frames, name, lambda path: _film(clip, frames, None, SIDES[name], path, CRF))
    if name == "both.jpg":
        return _kept(clip, frames, name, lambda path: _still(clip, frames, 0, _above, path))
    first, last = event or (frames.t[0], frames.t[-1])
    size = _small(frames.size)
    if name == "preview.jpg":
        middle = int(np.abs(frames.t - (first + last) / 2).argmin())
        return _kept(clip, frames, f"{middle}-{name}", lambda path: _still(clip, frames, middle, _beside, path, size))
    before, after = (seconds / slower(frames.t) + 1e-6 for seconds in AROUND)
    shown = np.flatnonzero((frames.t > first - before) & (frames.t < last + after))
    make = functools.partial(_film, clip, frames, shown, _beside, crf=PREVIEW_CRF, size=size)
    return _kept(clip, frames, f"{shown[0]}-{shown[-1]}-{name}", make)


def piece(clip: Clip, frames: Frames, first: int, last: int, real_above: bool) -> Path:
    """These drawn pictures and the film's own at the same moments, above each other: as a film, or a single one as a still."""
    order = _above if real_above else lambda real, drawn, number: _above(drawn, real, number)
    name = f"{first}-{last}-{'real' if real_above else 'simulated'}-above"
    if first == last:
        return _kept(clip, frames, f"{name}.jpg", lambda path: _still(clip, frames, first, order, path))
    make = functools.partial(_film, clip, frames, np.arange(first, last + 1), order, crf=CRF)
    return _kept(clip, frames, f"{name}.mp4", make)


def _small(size: tuple[int, int]) -> tuple[int, int]:
    """Of the two sides beside each other."""
    width = min(PREVIEW_WIDTH, size[0])
    return 2 * width, 2 * round(width * size[1] / size[0] / 2)


def _film(
    clip: Clip,
    frames: Frames,
    which: np.ndarray | None,
    pair: Pair,
    path: Path,
    crf: int,
    size: tuple[int, int] | None = None,
) -> None:
    pictures = (pair(real, drawn, n) for n, (_, real, drawn) in enumerate(video.pairs(clip, frames, which)))
    encode(pictures, plays(frames.t), path, crf, size)


def _still(
    clip: Clip, frames: Frames, number: int, pair: Pair, path: Path, size: tuple[int, int] | None = None
) -> None:
    [(_, real, drawn)] = video.pairs(clip, frames, np.array([number]))
    picture = Image.fromarray(pair(real, drawn, 0))
    (picture.resize(size, Image.Resampling.BOX) if size else picture).save(path, quality=96, subsampling=0)


def _kept(clip: Clip, frames: Frames, name: str, make: Callable[[Path], None]) -> Path:
    """The file of that name in the cache. Nobody ever finds half of one."""
    path = kept("films", _stamp(clip, frames), name)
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
    says = [MADE_BY, seen, clip.first_frame, clip.t.tolist(), list(clip.size), frames.t.tolist()]
    return hashlib.sha256(json.dumps(says).encode()).hexdigest()[:24]


def encode(
    pictures: Iterable[np.ndarray], fps: Fraction, path: Path, crf: int, size: tuple[int, int] | None = None
) -> None:
    """(H, W, 3) uint8 pictures of one even size -> an mp4 of BT.709 colours, scaled to `size`."""
    pictures = iter(pictures)
    first = next(pictures)
    height, width = first.shape[:2]
    to = f"{size[0]}:{size[1]}:flags=area+accurate_rnd+full_chroma_int:" if size else ""
    right, down = media.CHROMA["left"]
    scale = f"scale={to}out_color_matrix=bt709:out_range=tv:out_h_chr_pos={right}:out_v_chr_pos={down}"
    # ffmpeg 8 takes the names of the colours from the pictures and passes over the options that stand for them.
    named = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    command += ["-r", str(fps), "-i", "-", "-vf", f"{scale},{named}", "-c:v", "libx264", "-preset", "veryfast"]
    command += ["-crf", str(crf), "-bf", "0", "-g", str(max(1, int(fps / KEYS_PER_S))), "-threads", "2"]
    command += ["-pix_fmt", "yuv420p", "-chroma_sample_location", "left", "-movflags", "+faststart"]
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
