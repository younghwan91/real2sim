"""The image `strong.sam31`: SAM 3.1 with the packages its tracker and detector load. The weights are not in it.

- SAM 3 at commit 8a0d491 (2026-12-18), SAM License, https://github.com/facebookresearch/sam3; the weights of SAM 3.1 are given
  out by hand (`strong/makers.py`, `strong/fetch.py`) and lie on the volume
- PyTorch 2.10.0 for CUDA 12.8 (BSD-3), as its README asks for; without FlashAttention 3, which is optional
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

COMMIT = "8a0d491a3db545df8ef4a72893a01dbb5de8a33d"


def build() -> modal.Image:
    import modal

    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ffmpeg", "libglib2.0-0")
        .uv_pip_install("torch==2.10.0", "torchvision==0.25.0", index_url="https://download.pytorch.org/whl/cu128")
        .uv_pip_install(
            "einops",
            "ftfy==6.1.1",
            "huggingface_hub",
            "iopath==0.1.10",
            "numpy==2.2.6",  # it asks for 1.26, which cannot write our artifacts: `savez` knows `allow_pickle` since 2.2
            "opencv-python-headless==4.11.0.86",
            "pillow",
            "psutil",
            "pycocotools",
            "regex",
            "scipy==1.14.1",
            "setuptools<80",  # it asks pkg_resources for its vocabulary
            "timm==1.0.22",
            "tqdm",
        )
        .run_commands(
            f"mkdir -p /opt/sam3 && curl -sSfL https://codeload.github.com/facebookresearch/sam3/tar.gz/{COMMIT}"
            " | tar -xz --strip-components=1 -C /opt/sam3 --wildcards '*/sam3/*' '*/LICENSE'"
        )
        .env({"PYTHONPATH": "/opt/sam3", "HF_HUB_OFFLINE": "1"})
    )
