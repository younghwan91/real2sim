"""The image `points.cowtracker2`: CoWTracker2 with its weights. **Not for commercial use.**

- code at commit 92daf71 (December 2026), FAIR Noncommercial Research License, https://github.com/facebookresearch/cowtracker2
- weights `cowtracker2.safetensors`, FAIR Noncommercial Research License, not gated, https://huggingface.co/facebook/cowtracker2;
  they hold a frozen DINOv3 ViT-L/16
- PyTorch 2.9.1 (BSD-3), timm 1.0.31 (Apache-2.0)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

COMMIT = "92daf71bb53d19567094cc565835834e59cce238"
REVISION = "ba58b873b63bee1ef8193b691232389fb743c4ba"
SHA256 = "207ddcc0e8aca0edd618d631d7c1089db079dbadb60d41c1a19b76d73b9d8587"
WEIGHTS = "/opt/cowtracker2.safetensors"
URL = f"https://huggingface.co/facebook/cowtracker2/resolve/{REVISION}/cowtracker2.safetensors"


def build() -> modal.Image:
    import modal

    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ffmpeg", "git", "libglib2.0-0")
        .run_commands(f"curl -sSfL -o {WEIGHTS} {URL}", f"echo '{SHA256}  {WEIGHTS}' | sha256sum -c")
        .uv_pip_install("torch==2.9.1", "torchvision==0.24.1")
        .uv_pip_install(
            "huggingface_hub",
            "matplotlib",
            "numpy==2.5.5",
            "opencv-python-headless==5.1.0.95",
            "pillow==13.0.0",
            "safetensors==0.8.0",
            "scipy==1.18.1",
            "timm==1.0.31",
        )
        .run_commands(
            f"git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/cowtracker2 /opt/cowtracker2"
            f" && git -C /opt/cowtracker2 checkout --quiet {COMMIT}"
        )
        .env({"PYTHONPATH": "/opt/cowtracker2"})
    )
