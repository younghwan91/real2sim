"""The image `segment`: SAM 2.1 with its large weights, on top of what the other areas use on the host.

- SAM 2 at commit 2b90b9f (2024-12-16), Apache-2.0, https://github.com/facebookresearch/sam2
- weights `sam2.1_hiera_large.pt` (2024-09-24), Apache-2.0, not gated, https://huggingface.co/facebook/sam2.1-hiera-large
- PyTorch 2.9.1 (BSD-3)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
REVISION = "665f8e2ad61cf5f53d65644ff27c8ee525124610"
SHA256 = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
WEIGHTS = "/opt/sam2.1_hiera_large.pt"
URL = f"https://huggingface.co/facebook/sam2.1-hiera-large/resolve/{REVISION}/sam2.1_hiera_large.pt"


def build() -> modal.Image:
    import modal  # `sam` reads WEIGHTS in the container, where it is not installed

    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ffmpeg", "git", "libglib2.0-0")
        .run_commands(f"curl -sSfL -o {WEIGHTS} {URL}", f"echo '{SHA256}  {WEIGHTS}' | sha256sum -c")
        .uv_pip_install("torch==2.9.1", "torchvision==0.24.1")
        .uv_pip_install(
            "hydra-core==1.3.2",
            "iopath==0.1.10",
            "numpy==2.5.5",
            "opencv-python-headless==5.1.0.95",
            "pillow==13.0.0",
            "scipy==1.18.1",
            "tqdm",
        )
        .run_commands(
            f"git clone --filter=blob:none --no-checkout https://github.com/facebookresearch/sam2 /opt/sam2"
            f" && git -C /opt/sam2 checkout --quiet {COMMIT}",
            # Its memory is kept as bf16, which a T4 only emulates and fp16 autocast refuses to mix with; fp16 is enough.
            "sed -i 's/torch.bfloat16/torch.float16/' /opt/sam2/sam2/sam2_video_predictor.py",
        )
        .env({"PYTHONPATH": "/opt/sam2"})
    )
