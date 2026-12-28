"""From the file that somebody gives to a film that the pipeline reads.

Most files stay what they are. What a phone writes and `contract.media` refuses is written anew: HDR (iPhones film in it unless somebody has
switched it off) with ordinary colours, more than 60 pictures a second as every n-th of them. Of any other film the recipe reads the file as it came, also
when only a part of it is wanted.
"""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ...contract import Refused, media

FASTEST = 61.0  # pictures a second; what is faster costs more and shows nothing more
HDR = {"smpte2084", "arib-std-b67"}  # as `contract.media` refuses them, together with the colours of BT.2020
WHITE_NITS = 203  # where HDR puts what ordinary films call white, ITU-R BT.2408
SHORTEST_SIDE = 1440  # px; a larger HDR film is made smaller on the way
PATIENCE_S = 300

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
    said = _run("ffprobe", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", str(video))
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
    """The film to go on with. New files lie in `folder`."""
    its, made = about(video), folder / "film.mp4"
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


def _from(begin: float, long: float) -> tuple[str, ...]:
    return "-ss", f"{begin:.4f}", "-t", f"{long:.4f}"


def _ordinary(its: About) -> str:
    """Light as an HDR screen would show it, in the colours of BT.709 and cut off above white, as a camera does that films without HDR."""
    share = min(1.0, SHORTEST_SIDE / min(its.width, its.height))
    size = ":".join(f"{side}=2*trunc(i{side}*{share:.6f}/2)" for side in ("w", "h"))
    given = f"tin={its.colours if its.colours in HDR else 'bt709'}:pin=bt2020:min=bt2020nc"
    light = f"zscale={size}:{given}:t=linear:npl={WHITE_NITS}:p=bt709:m=gbr:r=pc:f=spline36"
    return f"{light},format=gbrpf32le,zscale=t=iec61966-2-1:m=bt709:r=tv,format=yuv420p"


def _run(tool: str, *args: str) -> str:
    try:
        return subprocess.run(
            [tool, "-v", "error", *args], check=True, capture_output=True, text=True, timeout=PATIENCE_S
        ).stdout
    except subprocess.CalledProcessError as error:
        raise Refused("unreadable", f"{tool} says: {error.stderr.strip()[-200:]}") from None
