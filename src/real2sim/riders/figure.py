"""What the dummy looks like: every body as a rounded solid in its own frame (`hybrid3`), from the landmarks and outer sizes of the same report
(tables 1 and 9 to 31) and from the photographs that the laboratory took of these two before the test. Limbs are those of the right side."""

from __future__ import annotations

import numpy as np

from .hybrid3 import BODIES, JOINTS
from .solid import Solid, ball, below, block, bone, carve, melt

SEAM = -0.058  # m ahead of the head's centre: behind it the skull cap is a piece of its own
NECK_RADIUS, NECK_LOW, NECK_HIGH = 0.041, -0.0701, 0.040  # of its plates, and where the rubber begins and ends


def head() -> Solid:
    """The skull is an ellipsoid; the face hangs on it as a box with a slanting underside. Behind the jaw it ends level, where the neck goes in."""
    skull = ball([-0.001, 0, 0.018], [0.0925, 0.073, 0.0785])
    jaw = melt(
        0.030,
        block([0.041, 0, -0.036], [0.047, 0.058, 0.062], 0.038),
        block([0.068, 0, -0.076], [0.028, 0.034, 0.034], 0.022),
    )
    face = melt(0.030, skull, jaw, ball([0.018, 0, -0.025], [0.070, 0.0665, 0.050]))
    face = melt(0.012, face, block([0.080, 0, -0.066], [0.0175, 0.026, 0.030], 0.012))  # around the mouth
    eyes = [ball([0.104, side * 0.031, -0.004], [0.017, 0.019, 0.011]) for side in (1, -1)]
    nose = melt(
        0.008,
        bone([0.0815, 0, 0.008], [0.1055, 0, -0.033], 0.0080, 0.0105),
        *(ball([0.0975, side * 0.0095, -0.037], 0.0080) for side in (1, -1)),
    )
    face = melt(0.009, carve(0.014, face, *eyes), nose)
    lips = melt(
        0.002, ball([0.093, 0, -0.0600], [0.0125, 0.025, 0.0065]), ball([0.0915, 0, -0.0715], [0.0125, 0.022, 0.0065])
    )
    level, slant = below([0.0, 0, -0.0415], [0, 0, 1]), below([0.003, 0, -0.0415], [0.96, 0, 0.28])
    behind_jaw = lambda x: np.maximum(level(x), slant(x))
    return carve(0.012, melt(0.005, face, lips), below([0.055, 0, -0.0950], [0.276, 0, 0.961]), behind_jaw)


def chest() -> Solid:
    """The jacket over the ribs, with the shirt on it; the shoulders are cut off where the arms begin."""
    ribs = melt(
        0.05,
        ball([0.006, 0, -0.030], [0.108, 0.166, 0.180]),
        block([-0.010, 0, 0.020], [0.088, 0.150, 0.110], 0.060),
        ball([0.050, 0.070, 0.040], [0.052, 0.070, 0.062]),
        ball([0.050, -0.070, 0.040], [0.052, 0.070, 0.062]),
    )
    yoke = [bone([-0.016, side * 0.040, 0.134], [-0.024, side * 0.162, 0.088], 0.042, 0.043) for side in (1, -1)]
    return melt(0.04, ribs, *yoke, ball([-0.008, 0, 0.120], [0.074, 0.074, 0.056]))


def abdomen() -> Solid:
    return ball([0.018, 0, 0.0], [0.116, 0.156, 0.120])


def pelvis() -> Solid:
    """With the beginnings of the thighs, which are moulded to it."""
    hip = JOINTS["hip_r"].in_parent
    stubs = [bone(hip * [1, s, 1], hip * [1, s, 1] + [0.11, 0, 0.0], 0.088, 0.084) for s in (1, -1)]
    return melt(0.05, ball([-0.022, 0, 0.002], [0.122, 0.178, 0.112]), *stubs)


def thigh() -> Solid:
    top, knee = JOINTS["hip_r"].in_child, JOINTS["knee_r"].in_parent
    return melt(
        0.03,
        bone(top, [0, 0, 0.02], 0.084, 0.080),
        bone([0, 0, 0.02], knee, 0.080, 0.058),
        ball(knee, [0.060, 0.056, 0.060]),
    )


def shin() -> Solid:
    knee, ankle = JOINTS["knee_r"].in_child, JOINTS["ankle_r"].in_parent
    calf = ball([-0.018, 0, 0.060], [0.046, 0.050, 0.110])
    cap = block(knee + [0.004, 0, 0.004], [0.062, 0.062, 0.064], 0.050)
    return melt(0.035, bone(knee, [0, 0, -0.08], 0.056, 0.045), bone([0, 0, -0.08], ankle, 0.045, 0.036), calf, cap)


def foot() -> Solid:
    """In its shoe, size 11: 30 cm long, the sole 8 cm below the ankle."""
    sole = melt(
        0.03,
        block([-0.055, 0, -0.030], [0.068, 0.038, 0.020], 0.014),
        block([0.085, 0.004, -0.030], [0.082, 0.050, 0.020], 0.016),
    )
    upper = melt(
        0.05,
        bone([-0.055, 0, 0.0], [0.120, 0.004, -0.018], 0.040, 0.028),
        bone([-0.058, 0, 0.0], [-0.056, 0, 0.062], 0.038, 0.040),
    )
    return melt(0.03, sole, upper)


def arm() -> Solid:
    """A sleeve of vinyl, open at the top, where the steel of the shoulder shows; it ends in the ball of the elbow."""
    top, elbow = JOINTS["shoulder_r"].in_child, JOINTS["elbow_r"].in_parent
    sleeve = bone([0, 0, 0.088], [0, 0, -0.080], 0.0475, 0.043)
    return melt(
        0.02, carve(0.008, sleeve, below([0, 0, 0.118], [0, 0, -1])), ball(elbow, 0.042), bone(top, [0, 0, 0.09], 0.020)
    )


def forearm() -> Solid:
    elbow = JOINTS["elbow_r"].in_child
    sleeve = melt(0.03, bone(elbow, [0, 0, 0.01], 0.044, 0.043), bone([0, 0, 0.01], [0, 0, -0.128], 0.043, 0.0285))
    return carve(0.006, sleeve, below([0, 0, -0.141], [0, 0, 1]))


def hand(curl: float) -> Solid:
    """The palm faces ahead, the thumb outwards, the fingers down and bent by `curl` degrees at each knuckle."""
    wrist = JOINTS["wrist_r"].in_child
    palm = melt(
        0.02,
        block([-0.005, 0.001, -0.004], [0.0145, 0.041, 0.043], 0.013),
        bone(wrist, [-0.004, 0, 0.02], 0.026, 0.024),
        ball([0.006, -0.026, 0.006], [0.016, 0.020, 0.030]),
    )
    parts = [palm]
    for across, spread, lengths, thick in (
        (-0.030, -6, (0.042, 0.026, 0.020), 0.0098),
        (-0.010, -1, (0.046, 0.030, 0.022), 0.0102),
        (0.0105, 4, (0.043, 0.028, 0.021), 0.0098),
        (0.030, 9, (0.034, 0.021, 0.018), 0.0088),
    ):
        parts.append(_finger([-0.004, across, -0.040], spread, lengths, thick, np.radians(curl)))
    turned = np.radians(35)
    root, middle = np.array([0.004, -0.034, 0.012]), np.array([0.022, -0.056, -0.018])
    tip = middle + 0.034 * np.array([np.sin(turned), -0.25, -np.cos(turned)])
    parts.append(melt(0.006, bone(root, middle, 0.0135, 0.0115), bone(middle, tip, 0.0115, 0.0095)))
    return melt(0.010, *parts)


def _finger(root: list[float], spread: float, lengths: tuple, thick: float, curl: float) -> Solid:
    at, bent, bones = np.array(root), 0.4 * curl, []
    side = np.radians(spread)
    for k, length in enumerate(lengths):
        way = np.array([np.sin(bent), np.cos(bent) * np.sin(side), -np.cos(bent) * np.cos(side)])
        end = at + length * way
        bones.append(bone(at, end, thick * (1 - 0.06 * k), thick * (1 - 0.06 * (k + 1))))
        at, bent = end, bent + curl
    return melt(0.004, *bones)


def reach(name: str) -> float:
    """m from the centre of a body to the farthest point of its skin, with something to spare."""
    body = BODIES[name]
    joints = [j.in_child for j in JOINTS.values() if j.child == name] + [
        j.in_parent for j in JOINTS.values() if j.parent == name
    ]
    return float(max(np.linalg.norm(body.half + np.abs(body.centre)), *(np.linalg.norm(p) for p in joints))) + 0.10
