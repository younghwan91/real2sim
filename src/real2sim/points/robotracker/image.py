"""The image `points.robotracker`: RoboTracker with its weights.

- code at commit a731bd9 (2026), Apache-2.0, its folder `alltracker` MIT, https://github.com/allenai/robotrack; its folder
  `cowtracker` has a non-commercial licence and is removed
- weights `robotracker.pth`, Apache-2.0, not gated, https://huggingface.co/allenai/RoboTracker
- PyTorch 2.9.1 (BSD-3)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import modal

COMMIT = "a731bd9f1fe4fe742929cf14c7b58300c19899c3"
REVISION = "21c9763f776bbaaf25d94c10a2b2e52748af0b8f"
SHA256 = "d846b841b698a772bff681b7c1d5446f11ff5e9c4e0371bfa171190b1c7805b8"
WEIGHTS = "/opt/robotracker.pth"
URL = f"https://huggingface.co/allenai/RoboTracker/resolve/{REVISION}/robotracker.pth"


def build() -> modal.Image:
    import modal

    return add(
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ffmpeg", "git", "libglib2.0-0")
        .uv_pip_install("torch==2.9.1", "torchvision==0.24.1")
        .uv_pip_install("numpy==2.5.5", "opencv-python-headless==5.1.0.95", "pillow==13.0.0", "scipy==1.18.1")
    )


def add(image: modal.Image) -> modal.Image:
    """The network on top of an image that has PyTorch, curl and git."""
    return (
        image.run_commands(f"curl -sSfL -o {WEIGHTS} {URL}", f"echo '{SHA256}  {WEIGHTS}' | sha256sum -c")
        .uv_pip_install("einops==0.8.2")
        .run_commands(
            f"git clone --filter=blob:none --no-checkout https://github.com/allenai/robotrack /opt/robotrack"
            f" && git -C /opt/robotrack checkout --quiet {COMMIT} && rm -rf /opt/robotrack/robotrack/cowtracker"
        )
        .run_commands(
            'echo "/opt/robotrack" > $(python -c "import site; print(site.getsitepackages()[0])")/robotrack.pth'
        )
    )
