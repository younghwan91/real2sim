"""A thing that a hand lets down on a strap: its state at the start, and the hand.

Both come from the frames in which the strap carries the whole weight, before the first contact. The hand is an outside driver
in them, so its way may be read from the clip; from the last of them on it is a rule (`contract.Rope`), not a measurement.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import numpy as np

from ..contract import Asset, Assets, Refused, Rope, geom, mesh
from . import start

UNEVEN = np.array([0.005, np.radians(2)])  # a hand is no motor: rms off an even motion in metres and in radians
STEADY = 0.002  # m, by which a hand is likely off its even motion, where the poses are too coarse to say
SWING = 0.04  # m/s, by which a hand is likely faster or slower sideways than the thing below it in the mean: what one swing does
TURNS = np.radians(5)  # the real one may be this far off the way in which a thing turns below its band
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
    width: float | Literal["bar", "seen"],
    first: float,
    series: tuple[np.ndarray, ...],
) -> tuple[start.State, Rope, dict[str, Any]]:
    """From the measured poses of the thing up to the last one before it touches anything (t, pos, quat, info); from the
    time `first` on it is let down evenly.

    Up to the last pose the hand goes the way on which the thing comes down as it was seen; from there on it keeps the even
    motion. That is the hand's own: on a band the thing bounces, and over half a bounce it may be half as fast again.
    """
    t, pos, quat, info = series
    even = t >= first - 1e-9
    if even.sum() < 5 or t[0] > t0 + 0.1 or t[-1] <= t0:
        raise Refused(
            "hanging_not_seen", f"{asset.id} was measured in {even.sum()} frames of rope_frames, from {t[0]:.2f} s"
        )
    turned = quat[even][-1]
    off = geom.quat_to_rotvec(
        geom.quat_mul(quat, geom.quat_conj(turned))
    )  # a thing on a strap turns about the vertical
    wobble = np.sqrt((off[even][:, :2] - off[even][:, :2].mean(0)) ** 2).max()
    turned = geom.quat_mul(geom.rotvec_to_quat([*off[even][:, :2].mean(0), 0]), turned)
    axes, up = geom.quat_to_mat(np.array(asset.inertia_quat)), geom.quat_to_mat(turned)[2]
    # 1/s^2 for a band 1 m wide: `Rope.twist` under the whole weight over the thing's inertia about the upward axis
    back = geom.GRAVITY / (12 * length * (up @ axes) ** 2 @ asset.inertia)
    used = t >= t0 - 1e-9
    above, thick, _ = held(mesh.read_obj(assets.visual_path(asset.id)), up)
    # A loop around a bar hangs in two strands as far apart as the bar is thick, see `Rope.width`
    told = float(np.sqrt(3) * thick) if width == "bar" else width
    seen = t[used] - t0, np.unwrap(off[used, 2]), even[used], back
    (yaw, spin, flat), width, uneven_turn = _turning(*seen, told)
    if uneven_turn > TURNS:
        raise Refused(
            "starts_too_early", f"{asset.id} turns by {np.degrees(uneven_turn):.0f} degrees unevenly from t0 on"
        )
    turned = geom.quat_mul(geom.rotvec_to_quat([0, 0, yaw]), turned)
    up = geom.quat_to_mat(turned)[2]
    above = held(mesh.read_obj(assets.visual_path(asset.id)), up)[0]
    rows = np.append(t0, t[t > t0 + 1e-6])
    hand = Rope(rope, asset.id, (up * above).tolist(), [], 0.0, float(rows[-1]), width=width, turn=flat,
                **({"stretch": stretch, "length": length} if stretch > 1 else {}))  # fmt: skip
    # Seconds squared: how much farther the hand is for what the thing speeds up more, sideways and up. Below a hand that goes
    # evenly the thing swings and bounces with that; on a strap that keeps its length it does not bounce.
    gives = (hand.reach(1.01) - hand.reach(0.99)) / 0.02 if stretch > 1 else 0.0
    farther = np.array([above + length, above + length, gives]) / geom.GRAVITY
    swings = np.where(farther > 0, 1 / np.sqrt(np.maximum(farther, 1e-9)), 0.1)
    at, speeds, gains, errors, noise = (np.array(x) for x in zip(*(_local(t, pos, now, swings) for now in rows)))
    # A thing speeds up with what the strap pulls beyond its weight. So where it was seen says which way the strap ran, how hard
    # it pulled, how long a band was then, and from that where the hand was.
    pull = gains / geom.GRAVITY + [0, 0, 1.0]
    share = np.linalg.norm(pull, axis=1)
    long = np.array([hand.reach(x) for x in share]) if stretch > 1 else np.full(len(share), length)
    top = at + pull / share[:, None] * (above + long)[:, None]
    # How far a place of the hand is off when those of the thing are off by a variance of 1
    off = errors[..., 0, 0] + 2 * errors[..., 0, 1] * farther + errors[..., 1, 1] * farther**2
    known = np.linalg.inv(info[np.searchsorted(t, rows - 1e-6)])[:, range(3), range(3)]
    # Where the hand goes on is a line through where it was found in the even frames, as far as the poses are to be trusted: each of
    # them counts in as many places of the hand as a window has frames.
    here = rows >= first - 1e-9
    ago, sure = rows - rows[-1], 1 / np.sqrt((known * off + STEADY**2) * (2 * WINDOW + 1))
    mean = np.polyfit(ago[here], at[here], 1)[0]
    velocity, end = np.empty(3), np.empty(3)
    for k in range(3):
        likely = [[1 / SWING, 0, mean[k] / SWING]] if k < 2 else np.empty((0, 3))
        found = np.stack([ago[here], np.ones(here.sum()), top[here, k]], 1) * sure[here, k, None]
        found = np.vstack([found, likely])
        velocity[k], end[k] = np.linalg.lstsq(found[:, :2], found[:, 2], rcond=None)[0]
    line = end + ago[:, None] * velocity
    # Until then it goes the way that brings the thing where it was seen; what all poses are off alike does no harm to that, only
    # their noise does. Sideways nothing holds it in the last frames, because a slow swing tells late: there it runs into the line.
    stays = STEADY**2 / (noise.mean(0) * off + STEADY**2)
    stays[:, :2] *= np.minimum(np.arange(len(rows))[::-1] / WINDOW, 1)[:, None]
    top = np.where(here[:, None], line + (top - line) * stays, top)
    uneven = np.sqrt(((top - line)[here] ** 2).sum(1).mean() + noise.mean(0).sum())
    if uneven > UNEVEN[0] or wobble > 3 * UNEVEN[1] or not velocity[2] < 0:
        raise Refused(
            "not_let_down_evenly",
            f"the hand on {asset.id} is {1e3 * uneven:.1f} mm off an even motion at {-1e3 * velocity[2]:.0f} mm/s down",
        )
    speed = float(-velocity[2])
    hand = replace(
        hand, speed=speed, drift=velocity[:2].tolist(), top=top[-1].tolist(), path=np.column_stack([rows, top]).tolist()
    )
    notes = {"speed_mm_s": 1e3 * speed, "drift_mm_s": (1e3 * velocity[:2]).round(1).tolist(), "uneven_mm": 1e3 * float(uneven),
             "measured_until_s": float(rows[-1]), "turns_deg_s": np.degrees(spin), "uneven_turn_deg": np.degrees(uneven_turn),
             "band_width_mm": 1e3 * width, "band_width_by_the_turning_mm": 1e3 * _turning(*seen, "seen")[1],
             "band_is_flat_after_deg": np.degrees(flat),
             "lean_deg": np.degrees(np.arccos(up[2])), "held_above_mm": 1e3 * above, "frames": int(even.sum())}  # fmt: skip
    return start.State(at[0], turned, speeds[0], np.array([0, 0, spin]), int(even.sum())), hand, notes


def _turning(
    t: np.ndarray, angle: np.ndarray, even: np.ndarray, back: float, width: float | Literal["seen"]
) -> tuple[tuple[float, float, float], float, float]:
    """How a thing turns below a band that resists it, or evenly below one that does not: its angle and speed at t = 0 and how far
    it has to turn from there until the band is flat; the width of the band, given or looked for; and the farthest that the thing
    was seen off that way.

    With a band it swings about the angle at which the band is flat. That is read from the even frames and, as long as they go the
    same way, from those before them."""

    def swing(use: np.ndarray, wide: float) -> tuple[np.ndarray, np.ndarray]:
        """Angle, speed and gain at t = 0, and what is left; the gain says how far the band is from being flat."""
        w = np.sqrt(back) * wide
        shapes = [t**0, t] if not wide else [t**0, np.sin(w * t) / w, (1 - np.cos(w * t)) / w**2]
        found = np.linalg.lstsq(np.stack(shapes, 1)[use], angle[use], rcond=None)[0]
        return found, angle - np.stack(shapes, 1) @ found

    use = even.copy()
    while True:
        wide = width
        if width == "seen":  # a band has to explain twice as much as no band
            left = {x: (swing(use, x)[1][use] ** 2).sum() * (1 if x else 0.5) for x in np.linspace(0, 0.12, 121)}
            wide = float(min(left, key=left.get))
        found, off = swing(use, wide)
        before = np.flatnonzero(use)[0] - 1
        if before < 0 or abs(off[before]) > max(5 * np.sqrt((off[use] ** 2).mean()), np.radians(0.1)):
            break
        use[before] = True
    flat = float(np.clip(found[2] / (back * wide**2), -np.pi, np.pi)) if wide else 0.0
    return (float(found[0]), float(found[1]), flat), wide, float(np.abs(off).max())


def _local(t: np.ndarray, pos: np.ndarray, now: float, swings: np.ndarray) -> tuple[np.ndarray, ...]:
    """Place, speed and acceleration at a time, (3,) each, from the measured places around it; (3, 2, 2), for every axis, the
    covariance of place and acceleration when a measured place has the variance 1; and (3,) the variance that they show.

    For so short a while the hand goes evenly and the thing swings below it, `swings` (3,) rad/s along the axes: that also holds
    where nothing follows any more, and a cubic does not. With slow swings it is the cubic."""
    near = np.argsort(np.abs(t - now), kind="stable")[: 2 * WINDOW + 1]
    s, w = (t[near] - now)[:, None], swings[:, None, None]
    shapes = np.concatenate([1 + 0 * w * s, s + 0 * w, (1 - np.cos(w * s)) / w**2, (w * s - np.sin(w * s)) / w**3], -1)
    solve = np.linalg.pinv(shapes)  # (3, 4, frames)
    found = np.einsum("akf,fa->ka", solve, pos[near])
    left = np.einsum("afk,ka->fa", shapes, found) - pos[near]
    errors = solve[:, [0, 2]]
    return *found[:3], errors @ errors.swapaxes(1, 2), (left**2).sum(0) / max(len(near) - 4, 1)


def held(shape: mesh.Mesh, up: np.ndarray) -> tuple[float, float, np.ndarray]:
    """How far above the centre of mass the strap holds: at the underside of the highest bar on the vertical through it, or
    on top of a thing without one. There the thing hangs still in the tilt that was measured. How thick that bar is from one
    side to the other, m; 0 without one. And the level direction (3,) in which the bar goes on."""
    levels = _crossings(shape, np.zeros(3), up)
    levels = levels[levels[:, 0] > 0]
    under, over = levels[levels[:, 1] < 0, 0], levels[levels[:, 1] > 0, 0]
    if not len(over):
        raise Refused("not_held", "the drawn mesh does not enclose its centre of mass")
    one = np.cross(up, np.eye(3)[np.abs(up).argmin()])
    one /= np.linalg.norm(one)
    if not len(under):
        return float(over.max()), 0.0, one
    middle, other, thick = (under.max() + over.max()) / 2 * up, np.cross(up, one), []
    ways = [np.cos(turn) * one + np.sin(turn) * other for turn in np.radians(np.arange(0, 180, 3))]
    for way in ways:
        sides = _crossings(shape, middle, way)[:, 0]
        thick.append(sides[sides > 0].min(initial=np.inf) - sides[sides < 0].max(initial=-np.inf))
    return float(under.max()), float(min(thick)), np.cross(up, ways[int(np.argmin(thick))])


def _crossings(shape: mesh.Mesh, start: np.ndarray, way: np.ndarray) -> np.ndarray:
    """(N, 2) where a line crosses a closed mesh: how far from its start, m, and above 0 where it leaves the solid."""
    a, b, c = np.moveaxis(shape.vertices[shape.faces] - start, 1, 0)
    side = np.cross(b - a, c - a)
    through = side @ way
    ahead = np.divide((side * a).sum(1), through, out=np.full(len(a), np.nan), where=np.abs(through) > 1e-12)
    p = ahead[:, None] * way
    inside = [(np.cross(y - x, p - x) * side).sum(1) >= 0 for x, y in ((a, b), (b, c), (c, a))]
    hit = np.all(inside, axis=0) & np.isfinite(ahead)
    return np.stack([ahead[hit], through[hit]], 1)
