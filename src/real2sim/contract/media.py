"""Video in and out through the ffmpeg binary, so that every container reads the same pixels."""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
import uuid
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

# Whole decoded videos between these sizes are kept on disk: smaller ones decode fast, larger ones fill the disk.
CACHE_BYTES = (100e6, 2e9)

# Where a halved colour plane has its samples: to the right of the first of two columns and below the first of two rows, in
# 1/256 of a pixel. ffmpeg's scaler takes the middle of the four for granted, which moves colour by half a pixel in most videos.
CHROMA = {
    "topleft": (0, 0),
    "top": (128, 0),
    "left": (0, 128),
    "center": (128, 128),
    "bottomleft": (0, 256),
    "bottom": (128, 256),
}


def cache_dir() -> Path:
    """`$R2S_CACHE` or ~/.cache/real2sim. Everything in it can be deleted at any time."""
    return Path(os.environ.get("R2S_CACHE", "~/.cache/real2sim")).expanduser()


@functools.cache
def _keep_every_frame() -> list[str]:
    """The flag that stops ffmpeg from repeating or dropping frames was renamed in 5.1; 4.4 is still in Ubuntu 22.04."""
    banner = subprocess.run(["ffmpeg", "-version"], check=True, capture_output=True, text=True).stdout
    version = re.match(r"ffmpeg version n?(\d+)\.(\d+)", banner)
    old = version is not None and (int(version[1]), int(version[2])) < (5, 1)
    return ["-vsync", "passthrough"] if old else ["-fps_mode", "passthrough"]


def probe(path: str | Path) -> dict:
    """{width, height, fps, n_frames, times, matrix, range, chroma} of the upright video; `times` starts at 0 (seconds)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-print_format", "json", "-show_entries"]
    entries = "stream=width,height,avg_frame_rate,color_space,color_range,color_transfer,pix_fmt,chroma_location"
    cmd += [f"{entries}:stream_side_data=rotation:packet=pts_time,flags", str(path)]
    info = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    if not info.get("streams"):
        raise ValueError(f"{path}: no video stream")
    stream = info["streams"][0]
    matrix = stream.get("color_space", "unknown")
    if stream.get("color_transfer") in ("smpte2084", "arib-std-b67") or matrix.startswith("bt2020"):
        raise ValueError(f"{path}: HDR or BT.2020 video; convert it to BT.709 first")
    width, height = stream["width"], stream["height"]
    turn = next((d["rotation"] for d in stream.get("side_data_list", []) if "rotation" in d), 0)
    if round(turn) % 180:  # ffmpeg turns the picture upright when it decodes; the header has the stored size
        width, height = height, width
    if matrix in ("unknown", "gbr", "reserved"):
        # Untagged files: players use BT.709 for HD and BT.601 below. ffmpeg alone would use BT.601 for both.
        matrix = "bt709" if min(width, height) >= 720 else "smpte170m"
    # A cut without re-encoding keeps packets that no player shows; they carry the discard flag "D".
    shown = [p for p in info["packets"] if "D" not in p.get("flags", "")]
    if any("pts_time" not in p for p in shown):
        raise ValueError(f"{path}: frames without a time stamp; convert it to mp4 first")
    times = np.array(sorted(float(p["pts_time"]) for p in shown))
    return {
        "width": width,
        "height": height,
        "fps": float(Fraction(stream["avg_frame_rate"])),
        "n_frames": len(times),
        "times": times - times[0],
        "matrix": matrix,
        "range": "pc" if stream.get("color_range") == "pc" else "tv",
        "chroma": _chroma(stream, round(turn) % 360),
    }


def timed(path: str | Path, out: Path) -> Path:
    """The video itself, or, when its pictures have no time stamps, the same pictures in the MP4 `out`, none of them encoded anew. AVI
    files of MPEG-4 pack two pictures into one packet, with an empty one for each behind it that no player shows."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-print_format", "json"]
    cmd += ["-show_entries", "stream=codec_name:packet=pts_time", str(path)]
    info = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    if not info.get("streams") or all("pts_time" in packet for packet in info["packets"]):
        return Path(path)
    unpack = (
        ["-bsf:v", r"mpeg4_unpack_bframes,noise=drop='lt(size\,10)'"]
        if info["streams"][0]["codec_name"] == "mpeg4"
        else []
    )
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-fflags",
        "+genpts+bitexact",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-map_metadata",
        "-1",
    ]
    subprocess.run([*cmd, "-c", "copy", *unpack, str(out)], check=True)
    return out


def _chroma(stream: dict, turn: int) -> tuple[int, int]:
    """Place of the colour samples as in CHROMA, in the picture turned upright; 0 where colour is not halved."""
    layout = stream.get("pix_fmt", "yuv420p")
    halved = ("420" in layout or "422" in layout, "420" in layout)
    right, down = CHROMA.get(stream.get("chroma_location"), CHROMA["left"])
    # A turn to the left by 90 degrees makes the rows of the right-hand end the top ones.
    places = [(right, halved[0]), (down, halved[1]), (256 - right, halved[0]), (256 - down, halved[1])]
    quarter = turn // 90
    return tuple(place if half else 0 for place, half in (places[quarter % 4], places[(quarter + 1) % 4]))


def read_video(
    path: str | Path, size: tuple[int, int] | None = None, start: int = 0, stop: int | None = None, step: int = 1
) -> np.ndarray:
    """Frames start:stop:step as read-only (N, H, W, 3) uint8 RGB, area-averaged to `size` = (width, height).

    The first call for a file and size decodes everything and keeps it in `cache_dir()`; later calls, also from
    other processes, map that file into memory.
    """
    info = probe(path)
    picks = range(info["n_frames"])[start:stop:step]
    if not len(picks) or step < 1:
        raise ValueError(f"{path}: no frames in {start}:{stop}:{step} of {info['n_frames']}")
    width, height = size or (info["width"], info["height"])
    low, high = CACHE_BYTES
    if not low <= info["n_frames"] * width * height * 3 <= high:
        return _decode(path, info, (width, height), picks)
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "blake2b").hexdigest()[:24]
    way = hashlib.blake2b(_scale(info, (width, height)).encode()).hexdigest()[:8]
    kept = cache_dir() / "decoded" / f"{digest}-{width}x{height}-{way}.npy"
    if not kept.exists():
        kept.parent.mkdir(parents=True, exist_ok=True)
        part = kept.with_name(f"{uuid.uuid4().hex}.part")
        try:
            with open(part, "wb") as f:
                np.save(f, _decode(path, info, (width, height), range(info["n_frames"])))
            os.replace(part, kept)
        finally:
            part.unlink(missing_ok=True)
    return np.load(kept, mmap_mode="r")[picks.start : picks.stop : picks.step]


def _scale(info: dict, size: tuple[int, int]) -> str:
    """The ffmpeg filter that makes RGB pictures of `size`. Its text is part of a kept decode's name."""
    matrix = {"smpte170m": "bt601", "bt470bg": "bt601"}.get(info["matrix"], info["matrix"])
    right, down = info["chroma"]
    scale = (
        f"scale={size[0]}:{size[1]}:flags=area+accurate_rnd+full_chroma_int:in_h_chr_pos={right}:in_v_chr_pos={down}"
    )
    return f"{scale}:in_color_matrix={matrix}:in_range={info['range']}:out_range=pc"


def _decode(path: str | Path, info: dict, size: tuple[int, int], picks: range) -> np.ndarray:
    width, height = size
    select = f"select='between(n,{picks[0]},{picks[-1]})*not(mod(n-{picks[0]},{picks.step}))'"
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"{select},{_scale(info, size)}", *_keep_every_frame()]
    cmd += ["-frames:v", str(len(picks)), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    if len(frames) != len(picks):
        raise ValueError(f"{path}: decoded {len(frames)} frames, expected {len(picks)}")
    return frames


def write_video(path: str | Path, frames: np.ndarray | Iterable[np.ndarray], fps: float, crf: int = 14) -> None:
    """(N, H, W, 3) uint8 RGB -> H.264, BT.709 tagged. Width and height must be even.

    An iterator of pictures is written one by one, so a long video never has to fit into memory.
    """
    pictures = iter(frames)
    first = next(pictures, None)
    if first is None:
        raise ValueError("no frames")
    _check_picture(first, first.shape)
    height, width = first.shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}"]
    right, down = CHROMA["left"]
    scale = f"scale=out_color_matrix=bt709:out_range=tv:out_h_chr_pos={right}:out_v_chr_pos={down}"
    # ffmpeg 8 believes what the pictures say of their colours and passes over the options; older ones do the opposite
    named = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
    cmd += ["-r", f"{fps:.6f}", "-i", "-", "-vf", f"{scale},{named}", "-c:v", "libx264"]
    cmd += ["-crf", str(crf), "-preset", "medium"]
    cmd += ["-pix_fmt", "yuv420p", "-chroma_sample_location", "left", "-colorspace", "bt709"]
    cmd += ["-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart"]
    encoder = subprocess.Popen([*cmd, str(path)], stdin=subprocess.PIPE)
    try:
        encoder.stdin.write(np.ascontiguousarray(first).data)
        for picture in pictures:
            _check_picture(picture, first.shape)
            encoder.stdin.write(np.ascontiguousarray(picture).data)
        encoder.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg gave up; its exit code is checked below and its message is on stderr
    except BaseException:
        encoder.kill()
        encoder.wait()
        Path(path).unlink(missing_ok=True)
        raise
    if encoder.wait():
        raise subprocess.CalledProcessError(encoder.returncode, cmd)


def _check_picture(picture: np.ndarray, shape: tuple[int, ...]) -> None:
    if picture.dtype != np.uint8 or picture.ndim != 3 or picture.shape[2] != 3 or picture.shape != shape:
        raise ValueError(f"pictures must be {shape[:2]} x 3 uint8, got {picture.shape} {picture.dtype}")


def read_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def write_image(path: str | Path, image: np.ndarray) -> None:
    """(H, W, 3) or (H, W) uint8."""
    if np.asarray(image).dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {np.asarray(image).dtype}")
    Image.fromarray(image).save(path)
