"""What the dummy looks like: every body as a rounded solid in its own frame (`hybrid3`), from the landmarks and outer sizes of the same report
(tables 1 and 9 to 31) and from the photographs that the laboratory took of these two before the test."""

from __future__ import annotations

import numpy as np

from .solid import Solid, ball, below, block, bone, carve, melt


def head() -> Solid:
    """The skull is an ellipsoid; the face hangs on it as a box with a slanting underside. Behind the jaw it ends level, where the neck goes in."""
    skull = ball([-0.001, 0, 0.018], [0.0925, 0.073, 0.0785])
    jaw = melt(
        0.030,
        block([0.041, 0, -0.036], [0.047, 0.060, 0.062], 0.036),
        block([0.068, 0, -0.076], [0.028, 0.034, 0.034], 0.022),
    )
    face = melt(0.030, skull, jaw)
    face = melt(0.012, face, block([0.080, 0, -0.066], [0.0175, 0.026, 0.030], 0.012))  # around the mouth
    face = carve(
        0.014,
        face,
        ball([0.104, 0.031, -0.004], [0.017, 0.019, 0.011]),
        ball([0.104, -0.031, -0.004], [0.017, 0.019, 0.011]),
    )
    nose = melt(
        0.008,
        bone([0.0815, 0, 0.008], [0.1055, 0, -0.033], 0.0080, 0.0105),
        ball([0.0975, 0.0095, -0.037], 0.0080),
        ball([0.0975, -0.0095, -0.037], 0.0080),
    )
    face = melt(0.009, face, nose)
    lips = melt(
        0.002, ball([0.093, 0, -0.0600], [0.0125, 0.025, 0.0065]), ball([0.0915, 0, -0.0715], [0.0125, 0.022, 0.0065])
    )
    face = melt(0.005, face, lips)
    underside = below([0.055, 0, -0.0950], [0.276, 0, 0.961])
    behind_jaw = lambda x: np.maximum(
        below([0.0, 0, -0.0415], [0, 0, 1])(x), below([0.003, 0, -0.0415], [0.96, 0, 0.28])(x)
    )
    return carve(0.012, face, underside, behind_jaw)
