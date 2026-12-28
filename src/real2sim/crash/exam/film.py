"""What the film says about a course: the numbers of `[[film]]`, from the same places on the real and on the computed car."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...contract import Refused
from .places import Seen, rigid
from .rules import Rules

AROUND = 5  # pictures on either side of a turning point that say where it is


@dataclass(frozen=True)
class Turn:
    """Where something goes no farther, between two pictures."""

    t: float  # s after the touch
    x: float  # m


@dataclass(frozen=True)
class Way:
    """How far the cabin has gone since the touch, m, by the mean of those of its targets that the film never loses."""

    t: np.ndarray  # (K,) s after the touch
    real: np.ndarray  # (K,)
    made: np.ndarray  # (K,) NaN after the end of the course


def way(seen: Seen) -> Way:
    its = [n for n in seen.of("cabin") if np.isfinite(seen.real[seen.t >= 0, n]).all()]
    if not its:
        raise Refused("no_target", "the film loses every target of the cabin")
    return Way(seen.t, seen.real[:, its, 0].mean(1), seen.made[:, its, 0].mean(1))


def compare(seen: Seen, rules: Rules) -> dict[str, float | None]:
    """The numbers of the lines and what is told beside them. None: the course ends too early to say."""
    cabin, gone, pulse = seen.of("cabin"), way(seen), _within(seen.t, rules.pulse_s)
    out = of_way(gone, rules)
    off = seen.made[:, cabin] - seen.real[:, cabin]
    asked, known = np.isfinite(seen.real[:, cabin, 0]), np.isfinite(gone.made)
    apart = _mm(_rms(_far(off)[pulse], asked[pulse]))
    out |= {
        "cabin_rms_share": apart and apart / out["way_mm"],
        "cabin_x_rms_mm": _mm(_rms(off[pulse, :, 0], asked[pulse])),
        "cabin_z_rms_mm": _mm(_rms(off[pulse, :, 1], asked[pulse])),
        "cabin_most_mm": _mm(_most(_far(off)[pulse], asked[pulse])),
        "whole_rms_mm": _mm(_rms(_far(off)[known], asked[known])),
    }
    return out | _rise(seen) | _pitch(seen, pulse) | _fender(seen, rules)


def of_way(gone: Way, rules: Rules) -> dict[str, float | None]:
    """What the cabin's way along the floor says alone, so that it can be asked of instruments and published curves too."""
    real, made = furthest(gone.t, gone.real), furthest(gone.t, gone.made)
    if real is None:
        raise Refused("film_too_short", "the car still goes on when the film ends")
    pulse = _within(gone.t, rules.pulse_s)
    apart = _rms((gone.made - gone.real)[pulse], np.ones(pulse.sum(), bool))
    back = [_back(gone.t, x, turn, rules.late_s) for x, turn in ((gone.real, real), (gone.made, made))]
    return {
        "way_mm": real.x * 1e3,
        "stop_ms": real.t * 1e3,
        "cabin_rms_share": apart and apart / real.x,
        "crush_off_share": made and abs(made.x / real.x - 1),
        "stop_off_ms": _mm(made and abs(made.t - real.t)),
        "back_mm": _mm(back[0]),
        "back_off_share": None if None in back else abs(back[1] - back[0]) / real.x,
    }


def furthest(t: np.ndarray, x: np.ndarray) -> Turn | None:
    """The top of a parabola around the largest x after the touch. None when it still grows at the end of what is known."""
    known = np.flatnonzero(np.isfinite(x) & (t >= 0))
    if not len(known):
        return None
    k = known[x[known].argmax()]
    near = np.arange(k - AROUND, k + AROUND + 1)
    if near[0] < known[0] or near[-1] > known[-1]:
        return None
    a, b, c = np.polyfit(t[near] - t[k], x[near], 2)
    return Turn(float(t[k] - b / (2 * a)), float(c - b**2 / (4 * a)))


def best_clock(gone: Way, until: float = 0.04) -> float:
    """s by which the computed car would have to touch later to go, until then, as the real one does. Told, never used."""
    span, known = _within(gone.t, (0.0, until)), np.isfinite(gone.made)
    made = lambda t: np.interp(t, gone.t[known], gone.made[known])
    late = np.arange(-50, 51) * 1e-4
    off = [np.mean((made(gone.t[span] - s) - made(-s) - gone.real[span]) ** 2) for s in late]
    return float(late[int(np.argmin(off))])


def _back(t: np.ndarray, x: np.ndarray, turn: Turn | None, late: float) -> float | None:
    """m, how far the cabin has come back at the time `late`."""
    if turn is None or late > t[np.isfinite(x)][-1]:
        return None
    return turn.x - float(np.interp(late, t, x))


def rearmost(seen: Seen) -> int:
    """The row of the rearmost target on the car's side."""
    side = seen.of("cabin")
    side = side[seen.on_side[side]]
    return int(side[seen.start[side, 0].argmin()])


def _rise(seen: Seen) -> dict[str, float | None]:
    """How high the rearmost target of the car's side comes, and when."""
    n = rearmost(seen)
    real, made = (furthest(seen.t, x[:, n, 1]) for x in (seen.real, seen.made))
    return {
        "rise_mm": _mm(real and real.x),
        "rise_ms": _mm(real and real.t),
        "rise_off_share": abs(made.x / real.x - 1) if real and made else None,
    }


def _pitch(seen: Seen, pulse: np.ndarray) -> dict[str, float | None]:
    """The cabin's turn in the plane that the film shows, computed against real."""
    real, made = (
        np.degrees(np.arctan2(R[:, 1, 0], R[:, 0, 0])) for R in (carried(seen, x)[0] for x in (seen.real, seen.made))
    )
    return {"pitch_rms_deg": _rms((made - real)[pulse], np.isfinite(real[pulse]))}


def _fender(seen: Seen, rules: Rules) -> dict[str, float | None]:
    """How far the fender's targets are from where a stiff car would carry them, computed against real."""
    its, folded = seen.of("fender"), _within(seen.t, rules.folded_s)
    apart = []
    for x in (seen.real, seen.made):
        R, middle = carried(seen, x)
        arm = seen.start[its] - seen.start[seen.of("cabin")].mean(0)
        apart.append(x[:, its] + seen.start[its] - middle[:, None] - np.einsum("kij,nj->kni", R, arm))
    off, asked = _far(apart[1] - apart[0]), np.isfinite(apart[0][..., 0])
    return {"fender_rms_mm": _mm(_rms(off[folded], asked[folded]))}


def carried(seen: Seen, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The turns (K, 2, 2) of the cabin since the touch, as a stiff body through its targets, and their middles (K, 2). NaN where one is
    unknown."""
    its = seen.of("cabin")
    now = x[:, its] + seen.start[its]
    known = np.isfinite(now).all((1, 2))
    R, middle = np.full((len(now), 2, 2), np.nan), np.full((len(now), 2), np.nan)
    if known.any():
        R[known], middle[known] = rigid(seen.start[its], now[known])
    return R, middle


def _within(t: np.ndarray, span: tuple[float, float]) -> np.ndarray:
    return (t >= span[0] - 1e-9) & (t <= span[1] + 1e-9)


def _far(off: np.ndarray) -> np.ndarray:
    return np.linalg.norm(off, axis=-1)


def _rms(off: np.ndarray, asked: np.ndarray) -> float | None:
    """Over all that the film shows (`asked`). None when the course does not say it, or nothing is asked."""
    its = off[asked]
    return float(np.sqrt((its**2).mean())) if its.size and np.isfinite(its).all() else None


def _most(off: np.ndarray, asked: np.ndarray) -> float | None:
    its = off[asked]
    return float(its.max()) if its.size and np.isfinite(its).all() else None


def _mm(x: float | None) -> float | None:
    """Metres as millimetres, or seconds as milliseconds."""
    return None if x is None else x * 1e3
