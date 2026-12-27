"""Ten pairs of real and simulated footage that the makers of Narcissus show side by side, cut out for blind judges.

    python -m real2sim.parents.pairs runs/parents/narcissus/web/media runs/parents/narcissus/pairs [NAME ...]

Narcissus (https://jin-cao-tma.github.io/narcissus/, seen on 28 Dec 2026) is a paper with a project page and no code, so the page's own
videos stand for it. The page names no licence: the footage stays on this computer and is passed on to nobody.

The page shows eight scenes in which the simulation replays the recorded motion on the same clock. All eight are here, each in the view
that shows most; the two in the largest pictures, toast and plush, give two pairs. Left out: the 35 tiles and the paper cups, where the two
sides move differently, and the OpenGL preview.

Both sides of a pair are the same rectangle of the same decoded pictures, without labels and bars, and nothing is scaled. A pair is a
folder with `clip/` (`Clip`, the recording, stored without loss), `frames/` (`Frames`, the simulation) and `pair.json`. The box in it,
what a judge sees, stays 4 px away from the panes beside it, whose colours the compression mixes into the outermost rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from statistics import mode

import cv2
import numpy as np
from scipy.stats import rankdata

from ..contract import Clip, Frames, media

PAGE = "https://jin-cao-tma.github.io/narcissus/"
AT_ONCE = 600e6  # bytes of decoded pictures held at a time


@dataclass(frozen=True)
class Cut:
    """Where a pair is in a video of the page. Places in pixels, x to the right and y down; frames as numbered in that video."""

    name: str
    scene: str
    shows: str
    view: str
    source: str
    real: tuple[int, int]  # top left corner of the recorded side
    simulated: tuple[int, int]
    size: tuple[int, int]  # width and height of either side
    box: tuple[int, int, int, int]  # x, y, width, height inside a side: what a judge sees, 1:1
    moments: tuple[int, int, int, int]
    frames: tuple[int, int | None] = (0, None)  # the piece that is cut, first and one past the last; None: to the end
    renderer: str = "not named"
    speed: float = 1.0  # times real time, both sides
    plate: bool = False  # the background of the simulated side comes from the recording
    remarks: tuple[
        str, ...
    ] = ()  # what differs between the sides and is not the simulation; what else a judge should know


TOAST, PLUSH = "bear/toast_real_vs_sim_rtx.mp4", "bear/03d-real-prio-cable-and-gloss.mp4"
LABEL = "A label was burned into the top left corner of both sides; the rows down to 8 px or more below it are cut off."
PLATE = "The background of the simulated side is the recording's own picture: more than half of its textured blocks match pixel by pixel."
LIKE_PLATE = "The background of the simulated side looks taken from the recording: same folds and things, smeared where the arm stood."

CUTS = (
    Cut(
        "01-toast-overhead", "toast", "two robot arms, one lifts two slices of toast from a toaster onto a tray", "overhead camera",
        TOAST, (0, 56), (0, 592), (640, 480), (4, 4, 632, 472), (45, 114, 252, 355), renderer="NVIDIA RTX",
    ),
    Cut(
        "02-toast-wrist", "toast", "the same transfer, seen from the arm that does it", "camera on the right wrist",
        TOAST, (1280, 56), (1280, 592), (640, 480), (4, 4, 632, 472), (45, 148, 252, 355), renderer="Blender Cycles",
    ),
    Cut(
        "03-plush-grasp", "plush", "a robot arm comes down on a plush animal and closes its fingers", "fixed camera",
        PLUSH, (0, 36), (960, 36), (960, 540), (160, 180, 640, 360), (149, 214, 343, 440), (0, 460), plate=True, remarks=(PLATE,),
    ),
    Cut(
        "04-plush-lift", "plush", "the arm lifts the plush animal, whose limbs hang down", "fixed camera",
        PLUSH, (0, 36), (960, 36), (960, 540), (120, 90, 640, 360), (487, 535, 582, 629), (460, 630), plate=True, remarks=(PLATE,),
    ),
    Cut(
        "05-battery-head", "battery", "two arms put a battery into its holder", "camera above the arms",
        "worlds/b_oct_aloha_hd.mp4", (0, 40), (640, 40), (640, 440), (4, 0, 632, 436), (10, 152, 294, 365), (0, 400),
        remarks=(LABEL,),
    ),
    Cut(
        "06-cube-front", "cube", "an xArm6 puts a red cube into a yellow tray", "camera in front",
        "gallery/r_xarm6_pickplace.mp4", (0, 40), (360, 40), (360, 320), (4, 0, 352, 316), (37, 132, 228, 323),
        plate=True, remarks=(LABEL, LIKE_PLATE),
    ),
    Cut(
        "07-assembly-side", "assembly", "a Franka arm sets a dark block down beside an assembly board", "camera at the side",
        "gallery/r_franka_fmb.mp4", (0, 760), (360, 760), (360, 320), (4, 0, 352, 316), (2, 34, 65, 107), remarks=(LABEL,),
    ),
    Cut(
        "08-cup-side", "cup", "a UR10e lifts a blue cup out of a group of things", "camera at the side",
        "gallery/r_ur10e_cup.mp4", (0, 32), (360, 32), (360, 238), (4, 0, 352, 234), (25, 109, 194, 236), plate=True, remarks=(LABEL, LIKE_PLATE),
    ),
    Cut(
        "09-whiteboard", "whiteboard", "an ARX L5 wipes a whiteboard", "camera in front",
        "gallery/r_arx_l5_wipe.mp4", (0, 26), (360, 26), (360, 176), (4, 0, 352, 172), (13, 44, 86, 107), plate=True, remarks=(LABEL, LIKE_PLATE),
    ),
    Cut(
        "10-tiles", "tiles", "a YAM arm moves a small tile on a white table", "overhead camera",
        "real_vs_bare_vs_aligned_replay.mp4", (0, 50), (964, 50), (476, 356), (4, 4, 468, 348), (36, 103, 137, 171),
        renderer="Blender Cycles", speed=1.8,
        remarks=("Both sides are played 1.8 times as fast as they happened.",),
    ),
)  # fmt: skip


def cut(source: Path, cuts: Sequence[Cut], out: Path) -> None:
    """The pictures of every pair that comes from the video `source`, each into `out`/<name>/."""
    info = media.probe(source)
    origin = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    origin["licence"] = "none named on the page; for research on this computer, not passed on"
    pieces = [_Piece(it, out / it.name, info) for it in cuts]
    first, stop = min(p.first for p in pieces), max(p.stop for p in pieces)
    step = max(1, int(AT_ONCE // (info["width"] * info["height"] * 3)))
    for start in range(first, stop, step):
        for k, picture in enumerate(media.read_video(source, None, start, min(stop, start + step)), start):
            for piece in pieces:
                piece.take(k, picture)
    for piece in pieces:
        piece.finish({"url": PAGE + "media/" + piece.it.source, **origin})


class _Piece:
    """One pair while it is being written."""

    def __init__(self, it: Cut, out: Path, info: dict) -> None:
        self.it, self.out = it, out
        self.first, self.stop = it.frames[0], it.frames[1] or info["n_frames"]
        self.t = info["times"][self.first : self.stop] - info["times"][self.first]
        self.images = out / "frames/images"
        self.images.mkdir(parents=True, exist_ok=True)
        (out / "clip").mkdir(exist_ok=True)
        self.video = out / "clip/real.mkv"
        size, fps = f"{it.size[0]}x{it.size[1]}", f"{info['fps']:.6f}"
        line = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", fps, "-i", "-"]
        line += ["-c:v", "ffv1", "-level", "3", "-threads", "2", "-pix_fmt", "gbrp", str(self.video)]
        self.encoder = subprocess.Popen(line, stdin=subprocess.PIPE)

    def take(self, k: int, picture: np.ndarray) -> None:
        if not self.first <= k < self.stop:
            return
        width, height = self.it.size
        real, simulated = (picture[y : y + height, x : x + width] for x, y in (self.it.real, self.it.simulated))
        self.encoder.stdin.write(np.ascontiguousarray(real).data)
        name = str(self.images / f"{k - self.first:06d}.png")
        cv2.imwrite(name, cv2.cvtColor(simulated, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])

    def finish(self, origin: dict) -> None:
        self.encoder.stdin.close()
        if self.encoder.wait():
            raise RuntimeError(f"{self.video}: ffmpeg failed")
        it, still = self.it, "wrist" not in self.it.view
        Clip(self.video, it.size, self.t, static_camera=still, source=origin).save(self.out / "clip")
        mode = "plate" if it.plate else "full"
        Frames(self.images, it.size, self.t, mode=mode, renderer=it.renderer).save(self.out / "frames")


def note(it: Cut, source: Path, folder: Path) -> dict:
    """Writes `folder`/pair.json: what a judge's sheet is made from, and what is known about both sides."""
    clip, frames = Clip.load(folder / "clip"), Frames.load(folder / "frames")
    moving, detail = zip(*(_measure(side.read, len(clip)) for side in (clip, frames)))
    lag, likeness = in_step(*moving)
    about = {
        "scene": it.scene,
        "shows": it.shows,
        "view": it.view,
        "size": it.size,
        "box": it.box,
        "moments": [k - it.frames[0] for k in it.moments],
        "frames": len(clip),
        "speed": it.speed,
        "motion": "the simulation replays the recorded motion on the same clock",
        "in_step": {"lag_frames": lag, "rank_correlation": round(likeness, 3)},
        "fine_detail": {"real": round(detail[0], 2), "simulated": round(detail[1], 2)},
        "renderer": it.renderer,
        "remarks": it.remarks,
        "cut": {"real": it.real, "simulated": it.simulated, "first_frame": it.frames[0]},
        "source": {"file": it.source, **clip.source, **describe(source)},
    }
    (folder / "pair.json").write_text(json.dumps(about, indent=1) + "\n")
    return about


def _measure(read: Callable[..., np.ndarray], count: int) -> tuple[np.ndarray, float]:
    """How much each picture differs from the one before it, and the mean `fine_detail`."""
    small, detail = [], []
    for start in range(0, count, 60):
        for picture in read(start, min(count, start + 60)):
            grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)
            small.append(cv2.resize(grey, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
            detail.append(fine_detail(grey))
    return np.abs(np.diff(np.stack(small), axis=0)).mean((1, 2)), float(np.mean(detail))


def describe(path: Path) -> dict:
    """How the video was compressed."""
    entries = "stream=codec_name,profile,pix_fmt,width,height,avg_frame_rate:packet=pts_time,size,flags"
    line = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json", "-show_entries", entries, str(path)]
    found = json.loads(subprocess.run(line, check=True, capture_output=True, text=True).stdout)
    stream, packets = found["streams"][0], sorted(found["packets"], key=lambda p: float(p["pts_time"]))
    keys = [k for k, packet in enumerate(packets) if "K" in packet["flags"]]
    pixels = stream["width"] * stream["height"] * len(packets)
    return {
        "codec": stream["codec_name"],
        "profile": stream["profile"],
        "pixel_format": stream["pix_fmt"],
        "width": stream["width"],
        "height": stream["height"],
        "fps": round(float(Fraction(stream["avg_frame_rate"])), 3),
        "frames": len(packets),
        "bits_per_pixel": round(8 * sum(int(p["size"]) for p in packets) / pixels, 4),
        "key_frame_every": mode(b - a for a, b in pairwise(keys)) if len(keys) > 1 else len(packets),
    }


def in_step(real: np.ndarray, simulated: np.ndarray, reach: int = 15) -> tuple[int, float]:
    """By how many frames the simulated side comes later than the recorded one, and how alike the two motions are, from -1 to 1.

    Both are given as the change from picture to picture. Their ranks are compared, so that one jolt does not decide.
    """
    reach, found = min(reach, len(real) // 3), []
    for lag in range(-reach, reach + 1):
        a, b = (real[: len(real) - lag], simulated[lag:]) if lag >= 0 else (real[-lag:], simulated[:lag])
        a, b = (rankdata(side) for side in (a, b))
        found.append((float(np.corrcoef(a, b)[0, 1]) if a.std() * b.std() > 0 else 0.0, -abs(lag), lag))
    likeness, _, lag = max(found)
    return lag, likeness


def fine_detail(grey: np.ndarray) -> float:
    """What is lost, in grey levels rms, when the picture is halved and doubled again. Far less on one side: it was blown up."""
    half = cv2.resize(grey, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    back = cv2.resize(half, grey.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return float(np.sqrt(np.mean((grey - back) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m real2sim.parents.pairs", description=__doc__.split("\n")[0])
    parser.add_argument("media", type=Path, help="the page's `media` folder")
    parser.add_argument("out", type=Path, help="a pair whose folder is there already is not cut again, only noted")
    parser.add_argument("names", nargs="*", help="only these pairs", metavar="NAME")
    args = parser.parse_args()
    chosen = [it for it in CUTS if not args.names or it.name in args.names]
    missing = [it for it in chosen if not (args.out / it.name / "frames/frames.json").exists()]
    for source in dict.fromkeys(it.source for it in missing):
        cut(args.media / source, [it for it in missing if it.source == source], args.out)
    for it in chosen:
        about = note(it, args.media / it.source, args.out / it.name)
        print(it.name, *(f"{key} {about[key]}" for key in ("frames", "in_step", "fine_detail")), sep="  ")


if __name__ == "__main__":
    main()
