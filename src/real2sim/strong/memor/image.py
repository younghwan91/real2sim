"""The image `strong.memor`: Memor 1.0 and nothing beside PyTorch. The weights are not in it.

- Memor at commit 035ac73 (2026-12-24), FAIR Noncommercial Research License v1 (code and weights; the makers want to give the
  code under MIT in early 2027), https://github.com/facebookresearch/memor; its weights are given out by hand
  (`strong/makers.py`, `strong/fetch.py`) and lie on the volume
- PyTorch 2.9.1 for CUDA 12.8 (BSD-3); Memor asks for 2.4 or newer and leaves the choice open
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

COMMIT = "035ac7397d6cd176cde1a9ffd467f276973e620d"


def build() -> modal.Image:
    import modal

    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ffmpeg", "libglib2.0-0")
        .uv_pip_install("torch==2.9.1")
        .uv_pip_install(
            "huggingface_hub",
            "numpy==2.5.5",
            "opencv-python-headless==5.1.0.95",
            "pillow==13.0.0",
            "safetensors",
            "scipy==1.18.1",
        )
        .run_commands(
            f"mkdir -p /opt/memor && curl -sSfL https://codeload.github.com/facebookresearch/memor/tar.gz/{COMMIT}"
            " | tar -xz --strip-components=1 -C /opt/memor --wildcards '*/memor/*' '*/LICENSE'"
        )
        .env({"PYTHONPATH": "/opt/memor", "HF_HUB_OFFLINE": "1"})
    )
