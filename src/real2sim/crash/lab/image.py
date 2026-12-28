"""The image of `crash.lab.rival`: the shared one with PhysicsNeMo 2.3.0 (Apache-2.0) and PyTorch 2.13.0 (BSD-3-Clause) from PyPI.

This PyTorch brings CUDA 13 and wants an NVIDIA driver R580 or newer.
"""

import modal

from ...core import image as base


def build() -> modal.Image:
    return base.build().uv_pip_install("nvidia-physicsnemo==2.3.0", "torch==2.13.0")
