"""The image `geometry`: pi4, which makes a point map of one picture.

- pi4 at commit e4da1aa (2026-11-17), CC BY-NC 4.0, https://github.com/yyfz/Pi4
- weights yyfz233/Pi4 at revision 85d14bb, CC BY-NC 4.0, not gated, https://huggingface.co/yyfz233/Pi4
- PyTorch 2.12.1 (BSD-3) for CUDA 12.6; Python 3.11, as pi4 asks for. The versions of the rest are in its requirements.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

COMMIT = "e4da1aa984"
WEIGHTS, REVISION = "yyfz233/Pi4", "85d14bbed019398a5841af5b1cec54fae1f5ca9e"  # kept on the volume of /cache


def build() -> modal.Image:
    import modal  # `pi4` reads WEIGHTS in the container, where it is not installed

    return (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("git", "gcc", "g++", "libgl1", "libglib2.0-0")
        .run_commands(
            "git clone https://github.com/yyfz/Pi4 /opt/pi4",
            f"cd /opt/pi4 && git checkout {COMMIT} && git log -1 --format='%H %cd'",
            "cd /opt/pi4 && pip install --upgrade pip && pip install -r requirements-cu126.txt && (pip check || true)",
        )
        .env(
            {"HF_HOME": "/cache/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTORCH_ALLOC_CONF": "expandable_segments:True"}
        )
        .apt_install("ffmpeg")
    )
