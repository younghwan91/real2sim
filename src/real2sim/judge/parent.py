"""The pairs of another project, cut from the videos on its page, and our own pictures brought into the same state.

A web video hides what gives a simulation away: it is small, and most of its fine detail went into the compression. So ours are shown
to the same judges once more at the size of such a pair and with as few bits per pixel. Without that, winning or losing against
the other project could be the work of the encoder.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Clip, Frames, Report, media
from .picture import fill
from .takes import Take

SIDES = ("real", "simulated")
Panes = list[np.ndarray]


def gather(pairs: Path, folder: Path) -> Report:
    """The four pictures of each side of every `<name>/{clip, frames, pair.json}` in `pairs`, as they are on the page. They go into
    `folder`; a note for each pair says how it was compressed."""
    lines = []
    for file in sorted(pairs.glob("*/pair.json")):
        about, name = json.loads(file.read_text()), file.parent.name
        (x, y, width, height), moments = about["box"], about["moments"]
        real = Clip.load(file.parent / "clip").read(moments[0], moments[-1] + 1)  # one decode for all four
        simulated = Frames.load(file.parent / "frames")
        (folder / name).mkdir(parents=True)
        for n, f in enumerate(moments):
            for side, frame in zip(SIDES, (real[f - moments[0]], simulated.read(f, f + 1)[0])):
                media.write_image(folder / name / f"{side}_{n}.png", frame[y : y + height, x : x + width])
        source = {key: about["source"][key] for key in ("bits_per_pixel", "key_frame_every")}
        lines.append(json.dumps({"name": name, "scene": about["scene"], "size": [width, height], **source}))
    scenes = len({json.loads(line)["scene"] for line in lines})
    return Report({"pairs": len(lines), "scenes": scenes}, compare=folder, notes=lines)


def theirs(folder: Path, name: str) -> tuple[Panes, Panes]:
    real, simulated = ([media.read_image(folder / name / f"{side}_{n}.png") for n in range(4)] for side in SIDES)
    return real, simulated


def matched(
    take: Take, moments: Sequence[int], like: Mapping[str, Any], fps: float, scratch: Path
) -> tuple[Panes, Panes]:
    """Our real and simulated pictures of `moments` at the size and compression of the pair `like`: both sides in one video, all
    of the take in it, as on the page."""
    rows, columns = np.nonzero(np.logical_or.reduce([take.things(f) for f in moments]))
    center = (columns.min() + columns.max()) / 2, (rows.min() + rows.max()) / 2
    width, height = like["size"]

    def picture(f: int) -> np.ndarray:
        both = take.real([f])[0], take.simulated([f])[0]
        return np.concatenate([fill(frame, (width, height), center) for frame in both], 1)

    clean, small = scratch / "clean.mp4", scratch / "small.mp4"
    media.write_video(clean, map(picture, take.span), fps, crf=1)
    _compress(clean, small, like["bits_per_pixel"] * 2 * width * height * fps, like["key_frame_every"])
    seen = media.read_video(small)
    shown = [seen[f - take.span[0]] for f in moments]
    return [frame[:, :width] for frame in shown], [frame[:, width:] for frame in shown]


def _compress(video: Path, out: Path, bits_per_second: float, key_frame_every: int) -> None:
    """In two passes, so that the short clip gets the bit rate it is meant to have."""
    log = out.with_suffix("")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(video),
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
    ]
    cmd += ["-b:v", str(round(bits_per_second)), "-g", str(key_frame_every), "-passlogfile", str(log)]
    subprocess.run([*cmd, "-pass", "1", "-f", "null", "-"], check=True)
    subprocess.run([*cmd, "-pass", "2", str(out)], check=True)
