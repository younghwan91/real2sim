"""The image `synth`: `base` with the kept run of the pillow in the place where `bending.RUN` looks for it."""

import modal

from ..core import image as base
from .bending import RUN


def build() -> modal.Image:
    made = base.build()
    return made.add_local_file(RUN, f"/data/clips/{RUN.parent.name}/{RUN.name}") if RUN.is_file() else made
