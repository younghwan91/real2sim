"""The image of `engines.newton`: the shared one with Newton 1.9.0 and Warp 1.20.1 from PyPI, both Apache-2.0.

Newton wants an NVIDIA driver R580 or newer. Its compiled kernels are kept on the cache volume, see `newton_kernels.py`.
"""

import modal

from ...core import image as base


def build() -> modal.Image:
    return base.build().uv_pip_install("newton==1.9.0", "warp-lang==1.20.1")
