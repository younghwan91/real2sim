"""The one way into a clip whose event nobody may see: its pictures up to a frame that is named, never a later one.

A prediction counts only when the people who prepare it have not seen what happens. So the pictures before the event are
copied into a video of their own, without loss, and everything else reads that copy. The original is opened here and nowhere else.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ..contract import media


def cut(video: str | Path, last: int, out: str | Path) -> Path:
    """Frames 0 to `last` of `video`, bit for bit, as the video `out`.

    ffmpeg's `trim` counts the frames that come in and ends the film before anything else sees it. A count of the frames that go
    out (`-frames:v`) is no guard: behind a filter that drops some, it lets later ones through.
    """
    out = Path(out)
    count = last + 1
    cmd = ["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(video), "-an", "-vf", f"trim=end_frame={count}"]
    cmd += ["-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", "-bf", "0", "-threads", "2"]
    subprocess.run([*cmd, str(out)], check=True)
    made = media.probe(out)["n_frames"]
    if made != count:
        out.unlink()
        raise ValueError(f"{video}: {made} frames came out, expected {count}; the copy is deleted")
    return out
