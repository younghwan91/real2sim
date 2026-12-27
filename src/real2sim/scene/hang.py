"""A thing that a hand lets down on a strap: its state at the start, and the hand.

Both come from the frames in which the strap carries the whole weight, before the first contact. The hand is an outside driver
in them, so its way may be read from the clip; from the last of them on it is a rule (`contract.Rope`), not a measurement.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contract import Asset, Assets, Refused, Rope, geom, mesh
from . import start

UNEVEN = np.array([0.005, np.radians(2)])  # a hand is no motor: rms off an even motion in metres and in radians
TURNS = np.radians(5)  # nothing on a strap changes how fast it turns; the real one may be this far off an even turning
WINDOW = 5  # frames before and after each one whose places tell where the thing is and how it speeds up


def body(assets: Assets, falls: dict[str, float]) -> tuple[str, str]:
    """(rope, thing): the one `drawn` thing, and the one dynamic thing that comes down before it touches anything, by its
    way in metres."""
    ropes, things = [a.id for a in assets.items if a.role == "drawn"], [i for i, way in falls.items() if way > 0.01]
    if len(ropes) != 1 or len(things) != 1:
        raise Refused("which_rope", f"one rope and one thing on it are needed; drawn are {ropes}, {things} come down")
    return ropes[0], things[0]


def hang(
    rope: str,
    asset: Asset,
    assets: Assets,
    t0: float,
    length: float,
    stretch: float,
    first: float,
    series: tuple[np.ndarray, ...],
) -> tuple[start.State, Rope, dict[str, Any]]:
    """From the measured poses of the thing up to the last one before it touches anything (t, pos, quat, info); from the
    time `first` on it is let down evenly.

    Up to the last pose the hand goes the way on which the thing comes down as it was seen; from there on it keeps the even
    motion.
    """
    t, pos, quat, _ = series
    even = t >= first - 1e-9
    if even.sum() < 5 or t[0] > t0 + 0.1 or t[-1] <= t0:
        raise Refused(
            "hanging_not_seen", f"{asset.id} was measured in {even.sum()} frames of rope_frames, from {t[0]:.2f} s"
        )
    ago = t[even] - t[even].mean()
    velocity, place = np.polyfit(ago, pos[even], 1)
    uneven = np.sqrt(((pos[even] - place - ago[:, None] * velocity) ** 2).sum(1).mean())
    turned = quat[even][-1]
    off = geom.quat_to_rotvec(
        geom.quat_mul(quat, geom.quat_conj(turned))
    )  # a thing on a strap turns about the vertical
    wobble = np.sqrt((off[even][:, :2] - off[even][:, :2].mean(0)) ** 2).max()
    if uneven > UNEVEN[0] or wobble > 3 * UNEVEN[1] or not velocity[2] < 0:
        raise Refused(
            "not_let_down_evenly",
            f"{asset.id} is {1e3 * uneven:.1f} mm off an even motion at {-1e3 * velocity[2]:.0f} mm/s down",
        )
    turned = geom.quat_mul(geom.rotvec_to_quat([*off[even][:, :2].mean(0), 0]), turned)

    rows = np.append(t0, t[t > t0 + 1e-6])
    # What comes after the last pose is the even motion: the way runs into it, and its end does not hang on a few poses.
    later = t[-1] + np.arange(1, WINDOW + 1) * np.median(np.diff(t))
    known = np.append(t, later), np.vstack([pos, place + (later - t[even].mean())[:, None] * velocity])
    at, speeds, gains = (np.array(x) for x in zip(*(_local(*known, now) for now in rows)))
    (spin, yaw), used = np.polyfit(t[t >= t0 - 1e-9] - t0, np.unwrap(off[t >= t0 - 1e-9, 2]), 1), t >= t0 - 1e-9
    uneven_turn = np.abs(np.unwrap(off[used, 2]) - yaw - spin * (t[used] - t0)).max()
    if uneven_turn > TURNS:
        raise Refused(
            "starts_too_early", f"{asset.id} turns by {np.degrees(uneven_turn):.0f} degrees unevenly from t0 on"
        )
    turned = geom.quat_mul(geom.rotvec_to_quat([0, 0, yaw]), turned)
    up = geom.quat_to_mat(turned)[2]
    above = _held(mesh.read_obj(assets.visual_path(asset.id)), up)
    speed = float(-velocity[2])
    hand = Rope(rope, asset.id, (up * above).tolist(), [], speed, float(rows[-1]), drift=velocity[:2].tolist(),
                **({"stretch": stretch, "length": length} if stretch > 1 else {}))  # fmt: skip
    # A thing speeds up with what the strap pulls beyond its weight. So where it was seen says which way the strap ran, how hard
    # it pulled, how long a band was then, and from that where the hand was.
    pull = gains / geom.GRAVITY + [0, 0, 1.0]
    share = np.linalg.norm(pull, axis=1)
    long = np.array([hand.reach(x) for x in share]) if stretch > 1 else np.full(len(share), length)
    top = at + pull / share[:, None] * (above + long)[:, None]
    hand.top, hand.path = top[-1].tolist(), np.column_stack([rows, top]).tolist()
    notes = {"speed_mm_s": 1e3 * speed, "drift_mm_s": (1e3 * velocity[:2]).round(1).tolist(), "uneven_mm": 1e3 * float(uneven),
             "measured_until_s": float(rows[-1]), "turns_deg_s": np.degrees(spin), "uneven_turn_deg": np.degrees(uneven_turn),
             "lean_deg": np.degrees(np.arccos(up[2])), "held_above_mm": 1e3 * above, "frames": int(even.sum())}  # fmt: skip
    return start.State(at[0], turned, speeds[0], np.array([0, 0, spin]), int(even.sum())), hand, notes


def _local(t: np.ndarray, pos: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place, speed and acceleration at a time, from a cubic through the measured places around it."""
    near = np.argsort(np.abs(t - now), kind="stable")[: 2 * WINDOW + 1]
    cubic = np.polyfit(t[near] - now, pos[near], 3)
    return cubic[3], cubic[2], 2 * cubic[1]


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
