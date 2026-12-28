"""From the file that somebody gives to a film that the pipeline reads.

Most files stay what they are. What a phone writes and `contract.media` refuses is written anew: HDR (iPhones film in it unless somebody has
switched it off) with ordinary colours, more than 60 pictures a second as every n-th of them. Of any other film the recipe reads the file as it came, also
when only a part of it is wanted.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import subprocess
import uuid
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ...contract import Refused, media

FASTEST = 61.0  # pictures a second; what is faster costs more and shows nothing more
HDR = {"smpte2084", "arib-std-b67"}  # as `contract.media` refuses them, together with the colours of BT.2020
WHITE_NITS = 203  # where HDR puts what ordinary films call white, ITU-R BT.2408
SHORTEST_SIDE = 1440  # px; a larger HDR film is made smaller on the way
PLAYED_S, PLAYED_PX = 60, 1280  # of a film that somebody only wants to see: so much of it, and its longer side
PATIENCE_S, ASKED_S = 300, 30  # for reading a whole film, and for what it says of itself, on a busy computer
GLANCES_PER_S, GLANCE_PX = 5, 160  # how often and how wide a long film is looked at first
STRIP, LONG_S = (
    24,
    60.0,
)  # small pictures of a whole film; of one that lasts longer only the key frames are read for them
BEFORE_S, AFTER_S = 4.0, 6.0  # of the busiest moment, what is used of a long film
CHANGED, SHAKEN = (
    12,
    0.35,
)  # grey levels; the share of the picture that changes when somebody touches the camera or walks through

Part = tuple[float, float]  # seconds: from, to


@dataclass(frozen=True)
class About:
    seconds: float
    fps: float
    width: int  # of the upright picture
    height: int
    hdr: bool
    colours: str | None  # `transfer` as ffmpeg calls it


def about(video: Path) -> About:
    """What the file says of itself. Raises Refused when it is no video."""
    entries = "stream=width,height,avg_frame_rate,color_transfer,color_space,duration:stream_side_data=rotation:format=duration"
    said = _run(
        "ffprobe", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", str(video), patience=ASKED_S
    )
    try:
        stream, whole = json.loads(said)["streams"][0], json.loads(said)["format"]
        turn = next((side["rotation"] for side in stream.get("side_data_list", ()) if "rotation" in side), 0)
        size = (stream["width"], stream["height"])[:: -1 if round(turn) % 180 else 1]
        seconds, fps = float(stream.get("duration") or whole["duration"]), float(Fraction(stream["avg_frame_rate"]))
    except (LookupError, ValueError, ZeroDivisionError) as error:
        raise Refused("unreadable", f"it has no video that ffprobe can read ({error!r})") from None
    transfer = stream.get("color_transfer")
    return About(seconds, fps, *size, transfer in HDR or stream.get("color_space", "").startswith("bt2020"), transfer)


@dataclass(frozen=True)
class Usable:
    film: Path  # what is looked at: nothing but the chosen part, in ordinary colours
    clip: Path  # what the recipe reads: the file as it came, unless its pictures had to be written anew
    first: int  # the picture of `clip` that is the first one of `film`
    changes: list[str]  # part, hdr, fps


def usable(video: Path, folder: Path, part: Part | None = None) -> Usable:
    """The film to go on with. New files lie in `folder` under names of their own, and nobody ever writes over one: a run may read it."""
    its, made = about(video), folder / f"clip-{uuid.uuid4().hex[:8]}.mp4"
    every = math.ceil(its.fps / FASTEST)
    anew = [name for name, needed in (("hdr", its.hdr), ("fps", every > 1)) if needed]
    changes = ["part", *anew] if part else anew
    if part and not anew:
        times = media.probe(video)["times"]
        first, step = int(np.searchsorted(times, part[0])), float(np.median(np.diff(times)))
        with contextlib.suppress(Refused):  # an MP4 does not take the pictures of every format
            begin, long = max(0.0, times[first] - step / 4), part[1] - part[0]
            _run("ffmpeg", "-y", *_from(begin, long), "-i", str(video), "-map", "0:v:0", "-c", "copy", str(made))
            return Usable(made, video, first, changes)
    if not changes:
        return Usable(video, video, 0, changes)
    filters = [f"select=not(mod(n\\,{every}))"] if every > 1 else []
    filters += [_ordinary(its)] if its.hdr else []
    coded = ["-c:v", "libx264", "-crf", "14", "-preset", "fast", "-pix_fmt", "yuv420p", "-color_range", "tv"]
    coded += [word for name in ("colorspace", "color_primaries", "color_trc") for word in (f"-{name}", "bt709")]
    clock = ["-enc_time_base", "1:90000"]  # else an uneven clock is forced into even steps
    given = [*(_from(part[0], part[1] - part[0]) if part else ()), "-i", str(video), "-map", "0:v:0"]
    changed = ["-vf", ",".join(filters)] if filters else []
    _run("ffmpeg", "-y", *given, *changed, *clock, *coded, "-movflags", "+faststart", str(made))
    return Usable(made, made, 0, changes)


def first_picture(video: Path, size: tuple[int, int], target: Path) -> None:
    """The first picture of a film as a JPEG, before anything else is read of it. HDR looks pale in it."""
    _run(
        "ffmpeg",
        "-y",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-frames:v",
        "1",
        "-vf",
        f"scale={size[0]}:{size[1]}",
        str(target),
    )


def focal_length(video: Path) -> float | None:
    """mm on a film of 35 mm, as phones write it into their videos; None: it does not say."""
    asked = ("-show_entries", "format_tags:stream_tags", "-of", "json")
    said = json.loads(_run("ffprobe", *asked, str(video), patience=ASKED_S))
    tags = {
        name: value
        for part in (said.get("format", {}), *said.get("streams", ()))
        for name, value in part.get("tags", {}).items()
    }
    for name, value in tags.items():
        if "focal_length.35mm" in name.lower() and re.fullmatch(r"\d+(\.\d+)?", value):
            return float(value)
    return None


def playable(video: Path, target: Path) -> None:
    """The first minute of a film as every browser plays it, for somebody who wants to see what was said about it."""
    its = about(video)
    share = min(1.0, PLAYED_PX / max(its.width, its.height))
    small = "scale=" + ":".join(f"2*trunc(i{side}*{share:.6f}/2)" for side in "wh")
    filters = ",".join([_ordinary(its), small] if its.hdr else [small])
    coded = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    part = target.with_name(f".{uuid.uuid4().hex}.mp4")
    _run("ffmpeg", "-i", str(video), "-map", "0:v:0", "-t", str(PLAYED_S), "-vf", filters, *coded, str(part))
    part.replace(target)


def glance(video: Path) -> np.ndarray:
    """(T, h, w, 3) uint8: small pictures of the whole film, a few for each second."""
    return _small(video, GLANCES_PER_S, math.ceil(about(video).seconds * GLANCES_PER_S) + 1)


def strip(video: Path) -> np.ndarray:
    """(h, w, 3) uint8: the whole film in small pictures beside each other. Of a long one only the key frames are read."""
    seconds, few = about(video).seconds, ()
    if seconds > LONG_S:
        few = _small(video, STRIP / seconds, STRIP, "-skip_frame", "nokey")
    pictures = few if len(few) else _small(video, STRIP / seconds, STRIP)
    return np.concatenate(list(pictures[np.linspace(0, len(pictures) - 1, STRIP).astype(int)]), axis=1)


def _small(video: Path, per_second: float, most: int, *how: str) -> np.ndarray:
    """(T, h, w, 3) uint8, never more than `most`: some files go on longer than they say, others say more than they hold."""
    its = about(video)
    width, height = GLANCE_PX, 2 * round(GLANCE_PX * its.height / its.width / 2)
    small = f"fps={per_second:.6f},scale={width}:{height}:flags=area"
    given = [*how, "-i", str(video), "-map", "0:v:0", "-vf", small, "-frames:v", str(most)]
    raw = _run("ffmpeg", *given, "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
    return np.frombuffer(raw, np.uint8).reshape(-1, height, width, 3)


def busiest(glances: np.ndarray) -> Part:
    """The seconds around the moment in which most changes, without those in which the whole picture does."""
    seconds, grey = len(glances) / GLANCES_PER_S, glances.mean(-1)
    change = np.append((np.abs(np.diff(grey, axis=0)) > CHANGED).mean((1, 2)), 0.0)
    shaken = change > SHAKEN
    near = np.convolve(shaken, np.ones(GLANCES_PER_S), "same") > 0  # within half a second
    if near.all():
        middle = seconds / 2
        return max(0.0, middle - (BEFORE_S + AFTER_S) / 2), min(seconds, middle + (BEFORE_S + AFTER_S) / 2)
    moment = int(np.argmax(np.where(near, -1.0, np.convolve(change, np.ones(3) / 3, "same"))))
    before, after = np.flatnonzero(near[:moment]), np.flatnonzero(near[moment:])
    begin = max(moment - BEFORE_S * GLANCES_PER_S, before[-1] + 1 if len(before) else 0)
    end = min(moment + AFTER_S * GLANCES_PER_S, moment + after[0] if len(after) else len(glances))
    return float(begin / GLANCES_PER_S), float(end / GLANCES_PER_S)


def _from(begin: float, long: float) -> tuple[str, ...]:
    return "-ss", f"{begin:.4f}", "-t", f"{long:.4f}"


def _ordinary(its: About) -> str:
    """Light as an HDR screen would show it, in the colours of BT.709 and cut off above white, as a camera does that films without HDR."""
    share = min(1.0, SHORTEST_SIDE / min(its.width, its.height))
    size = ":".join(f"{side}=2*trunc(i{side}*{share:.6f}/2)" for side in ("w", "h"))
    given = f"tin={its.colours if its.colours in HDR else 'bt709'}:pin=bt2020:min=bt2020nc"
    light = f"zscale={size}:{given}:t=linear:npl={WHITE_NITS}:p=bt709:m=gbr:r=pc:f=spline36"
    return f"{light},format=gbrpf32le,zscale=t=iec61966-2-1:m=bt709:r=tv,format=yuv420p"


def _run(tool: str, *args: str, patience: float = PATIENCE_S) -> bytes:
    try:
        command = [tool, "-v", "error", *args]
        return subprocess.run(command, check=True, capture_output=True, timeout=patience).stdout
    except subprocess.TimeoutExpired:
        raise Refused("unreadable", f"{tool} was not done with it after {patience:.0f} s") from None
    except subprocess.CalledProcessError as error:
        said = error.stderr.decode(errors="replace").strip()[-200:]
        raise Refused("unreadable", f"{tool} says: {said}") from None
