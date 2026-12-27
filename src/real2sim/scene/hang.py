"""A thing that a hand lets down on a strap: its state at the start, and the hand.

Both come from the frames in which the strap carries the whole weight: `rope_frames`, before the first contact, and the time
before them in which the thing hangs still. From then on the hand is a rule (`contract.Rope`), not a measurement.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contract import Asset, Assets, Refused, Rope, geom, mesh
from . import start

UNEVEN = np.array([0.005, np.radians(2)])  # a hand is no motor: rms off an even motion in metres and in radians
EARLY = np.radians(5)  # a thing on a strap turns from the first moment on, the real one only when the hand moves


def body(assets: Assets, falls: dict[str, float]) -> tuple[str, str]:
    """(rope, thing): the one `drawn` thing, and the one dynamic thing that comes down before it touches anything, by its
    way in metres."""
    ropes, things = [a.id for a in assets.items if a.role == "drawn"], [i for i, way in falls.items() if way > 0.01]
    if len(ropes) != 1 or len(things) != 1:
        raise Refused("which_rope", f"one rope and one thing on it are needed; drawn are {ropes}, {things} come down")
    return ropes[0], things[0]


def hang(
    rope: str, asset: Asset, assets: Assets, t0: float, length: float, first: float, series: tuple[np.ndarray, ...]
) -> tuple[start.State, Rope, dict[str, Any]]:
    """From the measured poses of the thing up to the last one before it touches anything (t, pos, quat, info); from the
    time `first` on it is let down evenly."""
    t, pos, quat, _ = series
    even = t >= first - 1e-9
    if even.sum() < 5:
        raise Refused(
            "hanging_not_seen", f"{asset.id} was measured in {even.sum()} frames of rope_frames; 5 are needed"
        )
    middle, turned = t[even].mean(), quat[even][even.sum() // 2]
    ago = t[even] - middle
    off = geom.quat_to_rotvec(geom.quat_mul(quat[even], geom.quat_conj(turned)))
    velocity, place = np.polyfit(ago, pos[even], 1)
    (*_, spin), lean = np.polyfit(ago, off, 1)  # it turns about the vertical, as a thing on a strap does
    turned = geom.quat_mul(geom.rotvec_to_quat(lean), turned)
    away = pos[even] - place - ago[:, None] * velocity, off - lean - ago[:, None] * [0, 0, spin]
    uneven = np.array([np.sqrt((x**2).sum(1).mean()) for x in away])
    if np.any(uneven > UNEVEN) or not velocity[2] < 0:
        raise Refused(
            "not_let_down_evenly",
            f"{asset.id} is {1e3 * uneven[0]:.1f} mm and {np.degrees(uneven[1]):.1f} degrees off an even motion "
            f"at {-1e3 * velocity[2]:.0f} mm/s down",
        )

    # The hand begins where the line of the even motion leaves the height at which the thing hung still.
    before = start.state(asset, t[0], *(x[~even] for x in series)) if (~even).sum() >= 5 else None
    rests = before is not None and not before.linvel.any()
    begins = middle + (before.pos[2] - place[2]) / velocity[2] if rests else t0
    yaw, last = spin * (t[-1] - middle), place + (t[-1] - middle) * velocity
    if t0 < begins:  # it goes from the place at which it hung still to the last one, evenly, and turns on the way
        at, linear, aside = before.pos, np.zeros(3), (last - before.pos)[:2] / (t[-1] - begins)
        yaw0 = geom.quat_to_rotvec(geom.quat_mul(before.quat, geom.quat_conj(turned)))[2]
        spin = (yaw - yaw0) / (t[-1] - t0)
        if abs(spin) * (begins - t0) > EARLY:
            raise Refused("starts_too_early", f"{asset.id} turns; start the scene at {begins - 0.1:.2f} s or later")
    else:
        at, linear, aside = place + (t0 - middle) * velocity, velocity, velocity[:2]
    turned = geom.quat_mul(geom.rotvec_to_quat([0, 0, yaw - spin * (t[-1] - t0)]), turned)
    up = geom.quat_to_mat(turned)[2]
    above = _held(mesh.read_obj(assets.visual_path(asset.id)), up)
    speed = float(-velocity[2])
    top = at + [0, 0, above + length] - np.array([*aside, -speed]) * max(0.0, t0 - begins)
    notes = {"speed_mm_s": 1e3 * speed, "drift_mm_s": (1e3 * aside).round(1).tolist(), "begins_s": float(begins),
             "uneven_mm": 1e3 * float(uneven[0]), "turns_deg_s": np.degrees(spin), "lean_deg": np.degrees(np.arccos(up[2])),
             "held_above_mm": 1e3 * above, "frames": int(even.sum())}  # fmt: skip
    state = start.State(at, turned, linear, np.array([0, 0, spin]), int(even.sum()))
    hand = Rope(rope, asset.id, (up * above).tolist(), top.tolist(), speed, float(begins), drift=aside.tolist())
    return state, hand, notes


def _held(shape: mesh.Mesh, up: np.ndarray) -> float:
    """How far above the centre of mass the strap holds: at the underside of the highest bar on the vertical through it, or
    on top of a thing without one. There the thing hangs still in the tilt that was measured."""
    a, b, c = np.moveaxis(shape.vertices[shape.faces], 1, 0)
    side = np.cross(b - a, c - a)
    through = side @ up
    ahead = np.divide((side * a).sum(1), through, out=np.full(len(a), -1.0), where=np.abs(through) > 1e-12)
    p = ahead[:, None] * up
    inside = [(np.cross(y - x, p - x) * side).sum(1) >= 0 for x, y in ((a, b), (b, c), (c, a))]
    hit = np.all(inside, axis=0) & (ahead > 0)
    under, over = ahead[hit & (through < 0)], ahead[hit & (through > 0)]
    if not len(over):
        raise Refused("not_held", "the drawn mesh does not enclose its centre of mass")
    return float(under.max() if len(under) else over.max())
