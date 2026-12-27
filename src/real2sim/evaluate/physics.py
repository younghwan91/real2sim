"""How far one motion is from another, in the numbers the gates use. `motion.py` says how the events are found."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..contract import Params, Poses, Rollout, Scene, geom
from . import motion as see
from .motion import Motion

WRONG = 1.5
MOVED = 1.0, 0.5  # px at 640 px width and deg, the limits of gate 1
# Runs that end right (resting places within 4 %) when only the starts are scattered, by 0.1 mm and 0.1 deg, and every number is
# the true one: 196 of 256 over eight takes of the synthetic domino, from 1 to 32 of 32 per take. Measured again by
# tests/evaluate/test_luck.py.
BEST = 0.77
Numbers = dict[str, float | None]  # None: it could not be measured, which passes no gate


def compare(real: Motion, other: Motion) -> Numbers:
    """The score of `other` against the filmed take `real`. The same function scores a second take and a scene that never moves."""
    tips, theirs = see.passes(real, see.TIPS), see.passes(other, see.TIPS)
    fell, falls = np.isfinite(tips), np.isfinite(theirs)
    same = np.array_equal(fell, falls)
    order = np.argsort(np.where(fell, tips, np.inf))[: fell.sum()]  # as they fall in the real take
    late = theirs[order] - tips[order] if same and len(order) else np.full(max(1, len(order)), np.nan)
    since = np.abs(late[1:] - late[0])  # counted from the first that tips
    flat = (see.passes(other, see.FLAT) - see.passes(real, see.FLAT))[order]

    share, turned = rest_apart(real, other), rest_turned(real, other)
    begin = [m.frame[np.minimum(see.starts(m), len(m.t) - 1)] for m in (real, other)]
    rows = see.window(real)
    track, still = distance(real, other)[rows], distance(real, see.standing_still(real))[rows]
    both = np.isfinite(track) & np.isfinite(still)
    return {
        "falls": float(
            (fell | falls).sum()
        ),  # bodies that fall over in either; without one there is no order and no time
        "first_tips_frames": _known(abs(late[0])),
        "same_order": float(same and np.all(np.diff(theirs[order]) > 0)),
        "others_rms_frames": _known(_rms(since)),
        "others_max_frames": _known(since.max()) if len(since) else None,
        "same_arrangement": float(see.arrangement(real) == see.arrangement(other)),
        "rest_rms_share": _known(_rms(share[:, 0])),
        "rest_max_share": _known(np.abs(share[:, 0]).max(initial=0) if len(share) else np.nan),
        "rest_seen_rms_share": _known(_rms(np.linalg.norm(share, axis=1))),
        "rest_turned_deg": _known(np.nanmax(turned)) if np.isfinite(turned).any() else None,
        "first_flat_frames": _known(abs(flat[0])) if len(flat) else None,
        "all_rest_frames": _known(abs(see.all_rest(other) - see.all_rest(real))),
        "starts_within_2_frames": float((np.abs(begin[1] - begin[0]) <= 2).mean()),
        "track_rms_px": _known(_rms(track[both])),
        "track_median_px": _known(np.median(track[both])),
        "track_p95_px": _known(np.percentile(track[both], 95)),
        "track_share_of_still": _known(_rms(track[both]) / _rms(still[both])),
    }


def rest_apart(real: Motion, other: Motion) -> np.ndarray:
    """(M, 2) how far to the right and down in the picture the bodies that stay in it end from the real ones, as a share of
    their longest side. One camera hardly sees the third direction."""
    stays = ~real.left & ~other.left
    shift = (see.end(other)[0] - see.end(real)[0]) @ real.camera.T()[:3, :2]
    return (shift / real.size[:, None])[stays]


def rest_turned(real: Motion, other: Motion) -> np.ndarray:
    """(N,) deg between how a body lies at the end and how the real one does: about the vertical, or on another of its sides, which
    neither its place nor its lean shows. NaN for one that left the picture and for round ones: how far they rolled shows nowhere."""
    turned = np.degrees(geom.quat_angle(see.end(other)[1], see.end(real)[1]))
    plain = np.array([not f.ball and f.axis is None for f in real.forms])
    return np.where(plain & ~real.left & ~other.left, turned, np.nan)


def distance(a: Motion, b: Motion) -> np.ndarray:
    """(F, N) px between the bodies' centres in the picture; NaN where one was not seen."""
    return np.linalg.norm(a.seen(a.pos) - b.seen(b.pos), axis=-1)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else np.nan


def _known(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def before_contact(rollout: Rollout, motion: Motion, drivers: list[str], waits: np.ndarray | None = None) -> Numbers:
    """How far a body gets that waits for a driver, before one touches the first body: a start that is off, or a row that falls by
    itself. `waits` (N,) says which do, None: all. Without a driver, and when nothing waits, there is nothing to measure."""
    bodies = set(motion.ids)
    touch = [c["t"] for c in rollout.contacts if {c["a"], c["b"]} & set(drivers) and {c["a"], c["b"]} & bodies]
    until, waits = min(touch, default=np.inf), np.ones(len(motion.ids), bool) if waits is None else waits
    waits = waits & bool(drivers)
    px, deg = moved(motion, motion.t <= until, waits) if waits.any() else (None, None)
    return {
        "waits_for_driver": float(waits.sum()),
        "before_contact_px": px,
        "before_contact_deg": deg,
        "contact_frame": float(np.interp(until, motion.t, motion.frame)) if touch else None,
    }


def moved(motion: Motion, rows: np.ndarray, bodies: np.ndarray) -> tuple[float, float]:
    """The furthest that any of these bodies gets from its first place in these rows, px and deg."""
    centre = motion.seen(motion.pos[rows][:, bodies])
    turn = geom.quat_angle(motion.quat[0, bodies], motion.quat[rows][:, bodies])
    return float(np.linalg.norm(centre - centre[0], axis=-1).max()), float(np.degrees(turn.max()))


def overlap_ms(rollout: Rollout, limit: float) -> float:
    """Longest time in ms for which two bodies stay deeper than `limit` in each other; every sample stands for one step."""
    deep = np.concatenate([[False], rollout.overlap > limit, [False]])
    longest = np.diff(np.flatnonzero(np.diff(deep.astype(int))))[::2].max(initial=0)
    return float(longest * (rollout.t[1] - rollout.t[0]) * 1e3)


def alone(rollout: Rollout, motion: Motion, drivers: list[str], waits: np.ndarray | None = None) -> Numbers:
    """What a simulation shows by itself, whatever take it is held against."""
    return before_contact(rollout, motion, drivers, waits) | {
        "overlap_above_1mm_ms": overlap_ms(rollout, 1e-3),
        "overlap_max_mm": 1e3 * float(rollout.overlap.max()),
    }


def wrong_friction(params: Params) -> dict[str, float]:
    """Every friction times 1.5, as a candidate for the engine: a mistake that a score has to see."""
    return {name: WRONG * q.value for name, q in params.values.items() if name.endswith(":friction")}


# --- was it luck -----------------------------------------------------------------------------------


def scattered_starts(
    poses: Poses, real: Motion, params: Params, runs: int, floor: tuple[float, float], seed: int
) -> tuple[list[dict[str, float]], np.ndarray]:
    """Candidates for the engine in which every body starts elsewhere, by as much as its measured place may be off, and the
    largest sigma of x, y (m) and yaw (rad).

    The spread is that of x, y and yaw when height and tilt are the table's, from the `info` of all frames in which the body
    still stands. Errors common to all frames do not average out, so `floor` (m, rad) comes on top."""
    rng, free = np.random.default_rng(seed), [0, 1, 5]
    weak = np.diag([1 / 0.005**2] * 2 + [1 / np.radians(5) ** 2])  # a direction nobody measured: 5 mm, 5 deg
    candidates: list[dict[str, float]] = [{} for _ in range(runs)]
    sigmas = []
    for body, begin in zip(real.ids, see.starts(real)):
        info = poses.info[body][: max(1, begin)].sum(0)[np.ix_(free, free)]
        spread = np.linalg.inv(info + weak) + np.diag([floor[0] ** 2] * 2 + [floor[1] ** 2])
        sigmas.append(np.sqrt(np.diag(spread)))
        names = [f"/objects/{body}:{what}" for what in ("dx", "dy", "dyaw")]
        fitted = [params.get(name) if name in params.values else 0.0 for name in names]
        for candidate, draw in zip(candidates, rng.multivariate_normal(fitted, spread, runs)):
            candidate.update(zip(names, map(float, draw)))
    return candidates, np.max(sigmas, axis=0)


def luck(kept: bool, ends: list[bool], sigma: np.ndarray, floor: tuple[float, float]) -> str:
    """What the scattered runs say about the single one, which decides."""
    said = (
        f"gates 4 and 5 (final arrangement, resting places): this run {'keeps' if kept else 'breaks'} them, {sum(ends)} of "
        f"{len(ends)} runs with scattered starts keep them. Scattered by up to {1e3 * sigma[:2].max():.2f} mm and "
        f"{np.degrees(sigma[2]):.2f} deg: the measuring error and a floor of {1e3 * floor[0]:g} mm and "
        f"{np.degrees(floor[1]):g} deg. The true numbers of the synthetic domino keep them in {BEST:.0%} of the runs."
    )
    lucky = " This pass was lucky: most runs that start as near to the measured places break them."
    return said + (lucky if kept and np.mean(ends) < 0.5 else "")


def until_rest(scene: Scene, real: Motion) -> Scene:
    """The scene as far as a second after the real one is at rest: enough for where things end, and cheaper."""
    rest = see.all_rest(real)
    seconds = float(np.interp(rest, real.frame, real.t)) + 1 - scene.t0 if np.isfinite(rest) else np.inf
    return replace(scene, duration=min(scene.duration, seconds))


def ends_right(real: Motion, other: Motion, limit: float) -> bool:
    """Gates 4 and 5: the same final arrangement, and the resting places within the limit."""
    return see.arrangement(real) == see.arrangement(other) and _rms(rest_apart(real, other)[:, 0]) <= limit


# --- for people ------------------------------------------------------------------------------------


def table(motions: dict[str, Motion]) -> list[str]:
    """One line per body and event, one value per motion; the first is the simulation, the second the take it is scored against."""
    names = list(motions)
    seen = list(motions.values())
    events = {
        "starts to move": lambda m: m.frame[np.minimum(see.starts(m), len(m.t) - 1)].astype(float),
        "leans 3 deg": lambda m: see.passes(m, see.TIPS),
        "leans 30 deg": lambda m: see.passes(m, see.FALLEN),
        "lies flat": lambda m: see.passes(m, see.FLAT),
        "is at rest": see.rests,
    }
    lines = [f"frame of each event: {' | '.join(names)}"]
    found = {what: [event(m) for m in seen] for what, event in events.items()}
    lies = [see.arrangement(m) for m in seen]
    ends = [see.end(m)[0] @ m.camera.T()[:3, 0] for m in seen]
    turned = [rest_turned(seen[1], m) for m in seen]
    for n, body in enumerate(seen[0].ids):
        lines += [f"{body} {what}: {' | '.join(_frame(v[n]) for v in values)}" for what, values in found.items()]
        lines.append(f"{body} ends: {' | '.join(state[body] for state in lies)}")
        away = [f"{1e3 * (x[n] - ends[1][n]):+.1f}" for x in ends]
        lines.append(f"{body} ends, mm to the right of the real one: {' | '.join(away)}")
        if np.isfinite(turned[0][n]):
            lines.append(f"{body} ends, deg turned from the real one: {' | '.join(f'{x[n]:.1f}' for x in turned)}")
    return lines


def _frame(x: float) -> str:
    return f"{x:.1f}" if np.isfinite(x) else "never"


def outcome(motion: Motion) -> list[str]:
    """What happens to each body, one line for each."""
    tips, lies = see.passes(motion, see.TIPS), see.arrangement(motion)
    return [
        f"{body} {f'tips in frame {tip:.1f}' if np.isfinite(tip) else 'does not tip'} and ends {lies[body]}"
        for body, tip in zip(motion.ids, tips)
    ]


def first_state(sim: Motion, real: Motion) -> list[str]:
    """Where the simulation starts, which is the only thing it may know about the take."""
    pos, quat = see.place(real, slice(1))
    lines = []
    for n, body in enumerate(sim.ids):
        x, y, z = 1e3 * sim.pos[0, n]
        apart = 1e3 * np.linalg.norm(sim.pos[0, n] - pos[n])
        turned = np.degrees(geom.quat_angle(sim.quat[0, n], quat[n]))
        lines.append(
            f"{body} starts at x {x:.1f}, y {y:.1f}, z {z:.1f} mm, {apart:.1f} mm and {turned:.1f} deg from the tracked first frame"
        )
    return lines
