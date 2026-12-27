"""Films in the form the benchmark takes: 150 pictures, 30 a second, exactly 5 seconds."""

from __future__ import annotations

import itertools
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from ..contract import Frames, Refused
from .benchmark import ASKED, FPS, SHOWN

SIZE = 1280, 720  # of the films others handed in; any size goes, the scorer makes 960 x 540 of it
THREADS = "-threads", "2"  # the encoder's own choice follows the cores of the computer, and the file changes with it


def cut(film: Frames, path: Path) -> Path:
    """The five seconds that are asked for, out of a drawing on the clock of the take."""
    number = np.round(film.t * FPS).astype(int)
    if np.abs(film.t * FPS - number).max() > 0.1:
        raise Refused("other_clock", f"the pictures are not taken {FPS} times a second")
    wanted = np.arange(SHOWN, SHOWN + ASKED)
    if missing := sorted(set(wanted.tolist()) - set(number.tolist())):
        raise Refused(
            "part_of_film",
            f"frames {wanted[0]} to {wanted[-1]} are scored; {len(missing)} are not drawn, first {missing[0]}",
        )
    if film.size[0] * 9 != film.size[1] * 16:
        raise Refused("other_picture", f"the benchmark's pictures are 16 to 9 and whole, the film is {film.size}")
    rows = np.searchsorted(number, wanted)
    return write(path, (film.read(int(k), int(k) + 1)[0] for k in rows))


def write(path: Path, pictures: Iterable[np.ndarray]) -> Path:
    """(H, W, 3) uint8 RGB as `contract.media` reads it -> H.264, crf 14, without a word on its colours.

    The benchmark's own files say nothing either. Its reader, OpenCV, then takes BT.601, where `contract.media` takes BT.709 as players
    do. With the numbers of BT.709 in a silent file the scorer sees our pictures the way it sees its own.
    """
    silent = "setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown:range=unknown"
    scale = "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+bicubic"
    return _encode(path, pictures, "rgb24", ["-vf", f"{scale},format=yuv420p,{silent}"])


def baselines(shown: Path, name: str, folder: Path) -> dict[str, Path]:
    """The two films that know nothing: the last picture of the input held still, and the input played again and again.

    Made with the commands of Laplace (`real2sim/physiq_score.py` in github.com/InviscidAI/laplace at 5274da4, MIT), so that its
    published scores of them have to come out here as well. Their way through OpenCV makes them 2 to 3 grey levels darker.
    """
    small = folder / "input.mp4"
    command = ["ffmpeg", "-v", "error", "-y", "-i", str(shown), "-vf", f"scale={SIZE[0]}:{SIZE[1]}:flags=area"]
    command += ["-r", str(FPS), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "14", *THREADS, str(small)]
    subprocess.run(command, check=True)
    pictures = list(_read(small))
    films = {"frozen": [pictures[-1]] * ASKED, "looped": [pictures[k % len(pictures)] for k in range(ASKED)]}
    made = {}
    for kind, film in films.items():
        (folder / kind).mkdir()
        made[kind] = _encode(folder / kind / name, film, "bgr24", ["-pix_fmt", "yuv420p"])
    return made


def _read(path: Path) -> Iterator[np.ndarray]:
    """(H, W, 3) BGR pictures as the scorer sees them."""
    import cv2

    video = cv2.VideoCapture(str(path))
    while (got := video.read())[0]:
        yield got[1]


def _encode(path: Path, pictures: Iterable[np.ndarray], order: str, how: list[str]) -> Path:
    rows = iter(pictures)
    first = next(rows)
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", order]
    command += ["-s", f"{first.shape[1]}x{first.shape[0]}", "-r", str(FPS), "-i", "-"]
    command += [*how, "-c:v", "libx264", "-crf", "14", *THREADS, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for picture in itertools.chain([first], rows):
            encoder.stdin.write(np.ascontiguousarray(picture).data)
        encoder.stdin.close()
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, command)
    return path
