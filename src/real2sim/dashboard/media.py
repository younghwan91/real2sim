"""Films that a browser can seek: H.264, a key frame at least every half second, the same picture at the same number in both.

Lane dash-compare goes on here.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from ..contract import Clip, Frames, media


def kept(name: str) -> Path:
    """Where a film made for the page is kept. `name` contains the key of what it was made from."""
    return media.cache_dir() / "dashboard" / "films" / name


def film(artifact: Clip | Frames, key: str, fps: float) -> Path:
    """The pictures of a clip or of drawn frames as an mp4, made at the first call."""
    target = kept(f"{key}.mp4")
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(f"{uuid.uuid4().hex}.mp4")
        media.write_video(part, artifact.read(), fps, crf=18)
        os.replace(part, target)
    return target
