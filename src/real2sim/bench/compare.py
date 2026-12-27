"""One event against its recordings: with the measured numbers, with fitted ones, with the first guess.

What is compared with what was fixed before any trial after the tenth was looked at:

- `paper`: the measured mass, friction and restitution, from the start that the published simulators had, against the mean of
  all trials. The only row that may stand beside theirs.
- `measured`, `fitted`, `guess`: the same numbers, those fitted on trials 1 to 10 (friction and restitution), and those of
  `sysid.priors`, each from the start that the first samples of the later trials show, against these trials only.

Beside GAUGE's two numbers, which compare one rollout with the mean of the trials, every row has `single_mm`: each later trial
simulated from its own start, its RMSE against this very recording, averaged over the trials. The mean of falls that were let
go at different moments is not a fall; this number does not need it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Masks, ObjectInfo, Params, Quantity, call, load_engine
from ..contract.engine import Simulator
from . import data, replay, score
from .data import Event

EARLY = 10  # trials that may be fitted on and looked at; the later ones are scored once
LABEL_SIGMA = 0.15  # of ln(friction): what a label may be off, see `measured`
KINDS = "friction", "restitution"
SLIDES = np.log(0.02), np.log(1.5)  # where a fit looks for ln(friction)
BOUNCE = 0.5  # sigma of a restitution of which nothing is known; most things hardly bounce
Numbers = dict[str, float]


def numbers(
    event: Event, engine: str, settings: dict[str, Any], folder: Path, early: int = EARLY
) -> dict[str, float | None]:
    """Everything the table says about one event, as `<row>/<number>`. Trials after the first `early` are not fitted on."""
    first, late = event.trials[:early], event.trials[early:]
    known, guess = measured(event), first_guess(event, folder)

    def simulator(start: replay.First) -> Simulator:
        return load_engine(engine, replay.scene(event, start, folder), known, **settings)

    fitted, found = fit(event, [(simulator(replay.measured(event, t)), event.real(t)) for t in first], guess)
    unnamed = contact(event, 0.0, 0.0)  # what the guess leaves out is 0, and not what was measured
    rows = {"measured": {}, "fitted": fitted, "guess": unnamed | {k: q.value for k, q in guess.values.items()}}
    around = [contact(event, found["friction"] * x, found["restitution"]) for x in (0.95, 1.05)]
    pair = _pair(event)
    out: dict[str, float | None] = {"trials": len(event.trials), "late/trials": len(late)}
    out |= {f"{row}/{kind}": q[f"{pair}:{kind}"] for row, q in rows.items() for kind in KINDS if q}
    out |= {"measured/friction": event.friction, "measured/restitution": event.restitution}
    out |= {f"fitted/{k}": v for k, v in found.items()}

    out |= unfitted(event, engine, settings, folder)
    real = np.stack([event.real(t) for t in event.trials])
    out |= _spread("late", real[early:])
    from_mean = paths(event, simulator(replay.measured(event, data.mean(late, event))), [*rows.values(), *around])
    out["mm_per_percent"] = _plain(score.rmse(from_mean[-1], from_mean[-2]) * 1e3 / 10)
    singles = [paths(event, simulator(replay.measured(event, t)), list(rows.values())) for t in late]
    for k, row in enumerate(rows):
        out |= _against(row, from_mean[k : k + 1], real[early:])
        far = [score.rmse(made[k], path) for made, path in zip(singles, real[early:], strict=True)]
        out[f"{row}/single_mm"] = _plain(np.mean(far) * 1e3)
    return out


def unfitted(event: Event, engine: str, settings: dict[str, Any], folder: Path) -> dict[str, float | None]:
    """The row `paper`, and how far all recordings are from their mean."""
    simulator = load_engine(engine, replay.scene(event, replay.published(event), folder), measured(event), **settings)
    real = np.stack([event.real(t) for t in event.trials])
    return _against("paper", paths(event, simulator, [{}]), real) | _spread("real", real)


def paths(event: Event, simulator: Simulator, candidates: Sequence[Numbers]) -> np.ndarray:
    """(N, F, D) of the scored point; NaN where the engine blew up."""
    made = [None if r is None else replay.path(event, r) for r in simulator.run(candidates)]
    size = next((m.shape for m in made if m is not None), (event.frames, 3))
    return np.stack([np.full(size, np.nan) if m is None else m for m in made])


# --- numbers for the engine ---------------------------------------------------------------------------


def _pair(event: Event) -> str:
    return f"/pairs/{'__'.join(sorted((event.body, event.part or 'support')))}"


def contact(event: Event, friction: float, restitution: float) -> Numbers:
    """The same two values wherever the body touches something."""
    made = {}
    for other in filter(None, (event.part, "support")):
        pair = "__".join(sorted((event.body, other)))
        made |= {f"/pairs/{pair}:friction": friction, f"/pairs/{pair}:restitution": restitution}
    return {name: round(value, replay.DIGITS) for name, value in made.items()}


def measured(event: Event) -> Params:
    """GAUGE's numbers. They come without an uncertainty; what is written here is how far the friction labels are from the
    friction that trials 1 to 10 of the 30 degree slides show in closed form, 2 to 21 %."""
    values = {f"/objects/{event.body}:density": _quantity(event.density, "kg/m^3", 0.01, 1e5, log=True)}
    for name, value in contact(event, event.friction, event.restitution).items():
        friction = name.endswith("friction")
        values[name] = _quantity(value, "1", LABEL_SIGMA if friction else 0.1, 2.0 if friction else 1.0, log=friction)
    return Params(values)


def _quantity(value: float, unit: str, sigma: float, high: float, log: bool) -> Quantity:
    low = 1e-3 if log else 0.0
    return Quantity(round(value, replay.DIGITS), unit, sigma, low, high, "measured", "GAUGE's metadata", log=log)


def labels(event: Event) -> Masks:
    """Nothing was segmented: `sysid.priors` reads what the things are called."""
    objects = [ObjectInfo(a.id, event.labels[a.id], a.role, "owner") for a in event.assets.items]
    empty = Masks.pack(np.zeros((1, 8, 8), bool))
    return Masks(objects, (8, 8), np.zeros(1, int), {o.id: empty for o in objects})


def first_guess(event: Event, folder: Path) -> Params:
    from ..sysid.modules import priors

    inputs = {
        "masks": labels(event).save(folder / "in" / "masks"),
        "assets": event.assets.save(folder / "in" / "assets"),
    }
    call(priors, inputs, folder / "priors")
    return Params.load(folder / "priors" / "params")


# --- the fit ------------------------------------------------------------------------------------------


def fit(
    event: Event, takes: Sequence[tuple[Simulator, np.ndarray]], guess: Params
) -> tuple[Numbers, dict[str, float | None]]:
    """Friction and restitution with which the takes come out best, from the first guess and no other knowledge.

    For every restitution the best friction, by scans that narrow around it: the paths of falling bodies have many valleys and no
    useful slopes, and those of sliding ones a single valley that is a few per cent of friction wide. The guess, with a restitution
    of 0, counts as if it were one more take with an error of 1 mm, so what the takes do not tell stays there. `sysid.fit`
    does one take, through a camera, and has no restitution.
    """
    friction = guess.values[f"{_pair(event)}:friction"]
    middle, sigma = np.log(friction.value), friction.sigma

    def left(slides: np.ndarray, bounces: np.ndarray) -> np.ndarray:
        """(..., takes) mean squared distance in mm^2 with these ln(friction) and restitutions; 1 m^2 where the engine blew up."""
        slides, bounces = np.broadcast_arrays(slides, bounces)
        candidates = [
            contact(event, float(np.exp(m)), float(e)) for m, e in zip(slides.flat, bounces.flat, strict=True)
        ]
        made = [score.rmse(paths(event, simulator, candidates), real) for simulator, real in takes]
        return np.nan_to_num(np.stack(made, -1) * 1e3, nan=1e3).reshape(*slides.shape, -1) ** 2

    # restitution: what is left with its best friction, and the logarithm of that friction
    tried: dict[float, tuple[float, float]] = {}

    def look(bounces: np.ndarray, *scans: tuple[float, int]) -> np.ndarray:
        """(N, takes) what is left with the best friction for each restitution, from scans that narrow around it."""
        at = np.full(len(bounces), min(tried.values())[1] if tried else middle)
        for width, count in scans:
            slides = np.clip(at[:, None] + np.linspace(-width, width, count), *SLIDES)
            each = left(slides, bounces[:, None])
            total = each.sum(-1) + ((slides - middle) / sigma) ** 2
            at = np.array([_bottom(*scan) for scan in zip(slides, total, strict=True)])
        guessed = (bounces / BOUNCE) ** 2
        tried.update(zip(bounces.tolist(), zip((total.min(1) + guessed).tolist(), at.tolist())))
        return each[np.arange(len(at)), total.argmin(1)]

    def best() -> float:
        return min(tried, key=tried.__getitem__)

    tells = np.ptp(look(np.linspace(0, 0.9, 7), (2 * sigma, 11), (0.4 * sigma, 7), (0.13 * sigma, 5)).mean(1))
    look(np.clip(best() + np.array([-0.1, -0.05, 0.05, 0.1]), 0, 0.9), (0.3 * sigma, 7), (0.1 * sigma, 5))
    known = np.array(sorted(tried))
    look(np.array([_bottom(known, np.array([tried[e][0] for e in known]))]), (0.1 * sigma, 5))
    bounce, slide = best(), tried[best()][1]
    scan = slide + np.linspace(-0.25, 0.25, 11)
    each = left(scan, np.array(bounce))
    alone = np.exp([_bottom(scan, e) for e in each.T])  # what each take says by itself
    matters = np.ptp(each.mean(1)) > 1.0  # mm^2 for a quarter of friction: else the body does the same whatever it is
    values, pair = contact(event, float(np.exp(slide)), bounce), _pair(event)
    return values, {
        "friction": values[f"{pair}:friction"],
        "friction_sd": float(np.std(alone, ddof=1)) if matters else None,
        "restitution": values[f"{pair}:restitution"],
        "restitution_tells_mm2": float(tells),
        "early_single_mm": float(np.sqrt(each[len(scan) // 2]).mean()),
    }


def _bottom(x: np.ndarray, y: np.ndarray) -> float:
    """The lowest place of a scan, refined by the parabola through its neighbours."""
    k = int(np.argmin(y))
    if 0 < k < len(x) - 1:
        a, b, _ = np.polyfit(x[k - 1 : k + 2] - x[k], y[k - 1 : k + 2], 2)
        if a > 0:
            return float(np.clip(x[k] - b / (2 * a), x[k - 1], x[k + 1]))
    return float(x[k])


# --- numbers for the table ----------------------------------------------------------------------------


def _against(row: str, sim: np.ndarray, real: np.ndarray) -> dict[str, float | None]:
    mean, spread = real.mean(0), score.spread(real)
    return {
        f"{row}/rmse": _plain(score.rmse(sim[0], mean) / spread.rmse),
        f"{row}/dtw": _plain(score.dtw(sim[0], mean) / spread.dtw),
    }


def _spread(row: str, real: np.ndarray) -> dict[str, float | None]:
    s = score.spread(real * 1e3)
    return {
        f"{row}/rmse_mm": s.rmse,
        f"{row}/rmse_sd_mm": s.rmse_sd,
        f"{row}/dtw_mm": s.dtw,
        f"{row}/dtw_sd_mm": s.dtw_sd,
    }


def _plain(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None
