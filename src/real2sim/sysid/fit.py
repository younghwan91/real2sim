"""`sysid.fit`: from a scene, a first guess and the measured motion to numbers with an honest sigma.

    check       what no friction explains is refused: a body beside its place, a first contact at another time
    explore     look wide, then closer, with time steps twice as long
    conclude    one more round in the box that is left, and part of it again with the long steps
    start       with the numbers settled, the start of this take, and the delay that puts its first motion in time

The variance of a number adds up what the runs leave open (`Bench.update`), how much separate shares of them disagree,
and how far the number moves when the engine makes twice its error: a value that needs one solver setting belongs to the
solver and not to the video. It is identified when that sigma is less than half of what was known before. If not, the
clip cannot tell: the first guess stands, and the other numbers are the ones that go with that guess.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np

from ..contract import Assets, Camera, Params, Poses, Quantity, Refused, Scene, load_engine
from .motion import Motion
from .search import Bench, unknowns

COARSER = {
    "mujoco": {"dt": 1 / 480}
}  # per engine, a setting with twice its error, for the search and the second opinion
QUIET = 0.2  # s before the first motion that are simulated too
OFF_PLACE, OFF_TIME = 3.0, 2.0  # px at 640 width, frames: beyond these it is no matter of friction
TRIED = 16  # runs for the check
NEIGHBOURS = 8  # runs a hair's breadth apart that judge one start
SCATTERED = 32  # the same, for the errors that are reported
UNITS = {"dx": "m", "dy": "m", "dyaw": "rad", "delay": "s"}


@dataclass
class Answer:
    mean: np.ndarray  # of every unknown
    cov: np.ndarray  # what the runs leave open
    parts: dict[str, np.ndarray]  # variance of every unknown by where it comes from

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(sum(self.parts.values()))


def fit(
    scene: Scene,
    params: Params,
    poses: Poses,
    camera: Camera,
    assets: Assets,
    engine: str,
    rollouts: int,
    seeds: int,
    seed: int,
) -> Params:
    if not (scene.metric and poses.metric and camera.metric and assets.metric):
        raise Refused("not_metric", "without a known length nothing that falls gives a friction")
    if engine not in COARSER:
        raise Refused("no_second_setting", f"{engine}: fit.COARSER needs a setting with twice its own error")
    motion = Motion(scene, poses, camera, assets)
    scene = quiet(scene, motion)
    names = unknowns(scene, params, motion)
    bench = Bench(motion, names, load_engine(engine, scene, params).run)
    coarse = Bench(motion, names, load_engine(engine, scene, params, **COARSER[engine]).run)
    rng = np.random.default_rng(seed)
    check(coarse, rng)

    box = explore(coarse, rng, rollouts // 2)
    answer = conclude(bench, coarse, rng, box, rollouts // 4, seeds)
    known, value, sigma = verdict(bench, answer)
    value = start(bench, rng, answer, value, rollouts - bench.spent - coarse.spent - 2 * SCATTERED - NEIGHBOURS)

    scattered = [bench.rollouts(bench.near(rng, x, SCATTERED)) for x in (bench.guess, value)]
    losses = [float((motion.residuals(r) ** 2).sum(1).mean()) for r in scattered]
    report = {
        "status": "fitted",
        "rollouts": bench.spent + coarse.spent,
        # both over starts that nobody can tell apart: a single run follows luck
        "loss": {"guess": round(losses[0], 2), "fitted": round(losses[1], 2)},
        "px": {"guess": motion.table(scattered[0]), "fitted": motion.table(scattered[1])},
        "sigma": _sources(bench, answer),
        "correlation": _correlations(bench, answer, known),
        "start": {u.name: round(float(x / u.sigma), 2) for u, x in zip(names, value) if u.own},  # in sigmas of the pose
        "profile": {u.name: coarse.profile(k) for k, u in enumerate(names) if u.name.endswith(":friction")},
        "cannot_tell": [u.name for u, k in zip(names, known) if not (k or u.own)],
    }
    return written(params, bench, known, value, sigma, engine, report)


def quiet(scene: Scene, motion: Motion) -> Scene:
    """The scene from shortly before the first motion to the last compared frame: what stands still until it is touched
    needs no simulating."""
    end = min(float(motion.t[-1]) + motion.step, scene.t0 + scene.duration)
    still = not any(np.abs(v).max(initial=0) > 0 for part in (scene.linvel0, scene.angvel0) for v in part.values())
    begin = max(scene.t0, float(motion.t[0]) - QUIET) if still else scene.t0
    return dataclasses.replace(scene, t0=begin, duration=end - begin)


def check(bench: Bench, rng: np.random.Generator) -> None:
    """Refuses what a fit would hide in friction."""
    drawn = bench.draw(rng, TRIED, bench.box)
    rollouts = [r for r in bench.rollouts(drawn) if r is not None]
    if len(rollouts) < TRIED / 2:
        raise Refused("blew_up", f"{TRIED - len(rollouts)} of {TRIED} runs left the finite numbers")
    places = [bench.motion.off_place(r) for r in rollouts]
    for i in places[0]:
        off = float(np.median([p[i] for p in places]))
        if off > OFF_PLACE:
            raise Refused("upstream_error", f"{i} starts {off:.1f} px beside the place where it was measured standing")
    if bench.motion.lead is None:  # something moves from the first frame on
        return
    late = np.median([bench.motion.late(r) for r in rollouts])
    if abs(late) > OFF_TIME:
        when = f"{abs(late):.1f} frames too {'late' if late > 0 else 'early'}" if np.isfinite(late) else "never"
        what = f"{bench.motion.lead} starts to move {when}"
        raise Refused("upstream_error", f"{what}: its place, or shape or motion of what hits it")


def explore(bench: Bench, rng: np.random.Generator, rollouts: int) -> np.ndarray:
    """The whole box, then three sigmas around what it says."""
    box = bench.box
    for _ in range(2):
        bench.run(bench.draw(rng, rollouts // 2, box))
        box = bench.narrowed(box, *bench.update(bench.nearest(bench.inside(box))))
    return box


def conclude(
    bench: Bench, coarse: Bench, rng: np.random.Generator, box: np.ndarray, rollouts: int, seeds: int
) -> Answer:
    bench.run(bench.draw(rng, rollouts, box))
    every = np.arange(rollouts)
    near = bench.nearest(every)
    mean, cov = bench.update(near)
    shares = [bench.update(bench.nearest(every[k::seeds], seeds))[0] for k in range(seeds)]
    again = near[: rollouts // 4]
    coarse.run(bench.X[again])
    moved = bench.update(near, shift=(coarse.R[-len(again) :] - bench.R[again]).mean(0))[0]
    return Answer(mean, cov, {"runs": np.diag(cov), "seeds": np.var(shares, 0), "steps": (moved - mean) ** 2})


def verdict(bench: Bench, answer: Answer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(which numbers the clip tells, all values, their sigma). It tells a number that is much better known than before,
    not tied to another one and not at a bound. Of the others the first guess counts as one more measurement, and that
    moves the rest along."""
    sigma, scale = answer.sigma, np.sqrt(np.diag(answer.cov))
    tied = np.abs(answer.cov / np.outer(scale, scale)) - np.eye(len(sigma)) > 0.98
    known = (np.hypot(sigma, bench.common) < np.hypot(bench.sigma, bench.common) / 2) & ~tied.any(1)
    while True:
        back = ~known & bench.even
        both = answer.cov[np.ix_(back, back)] + np.diag(bench.sigma[back] ** 2)
        gain = np.linalg.solve(both, answer.cov[back]).T
        value = answer.mean + gain @ (bench.guess - answer.mean)[back]
        bound = known & ~bench.own & ((value - sigma < bench.box[0]) | (value + sigma > bench.box[1]))
        if not bound.any():
            sigma = np.where(back, 1 / np.hypot(1 / sigma, 1 / bench.sigma), sigma)
            return known, np.clip(value, *bench.box), np.hypot(sigma, bench.common)
        known &= ~bound


def start(bench: Bench, rng: np.random.Generator, answer: Answer, value: np.ndarray, rollouts: int) -> np.ndarray:
    """`value` with the start of this take. The lowest loss of all is luck: a start is as good as the mean of its
    neighbours, which nobody can tell from it."""
    own, best = bench.own, max(rollouts // (8 * NEIGHBOURS), 1)
    gain = np.linalg.solve(answer.cov[np.ix_(~own, ~own)], answer.cov[np.ix_(~own, own)])
    cov = answer.cov[np.ix_(own, own)] - answer.cov[np.ix_(own, ~own)] @ gain
    drawn = np.tile(value, (max(rollouts - best * NEIGHBOURS, best), 1))
    drawn[:, own] = np.clip(rng.multivariate_normal(value[own], cov, len(drawn)), *bench.box[:, own])
    drawn[0] = value
    first = np.argsort(bench.score(drawn))[:best]
    around = np.concatenate([bench.near(rng, drawn[k], NEIGHBOURS) for k in first])
    return in_time(bench, rng, drawn[first[np.argmin(bench.score(around).reshape(best, NEIGHBOURS).mean(1))]])


def in_time(bench: Bench, rng: np.random.Generator, value: np.ndarray) -> np.ndarray:
    """`value` with the delay for which the first motion comes when the video says so. The loss hardly sees a frame more or
    less."""
    delays = np.array([u.name.endswith(":delay") for u in bench.unknowns])
    if bench.motion.lead is None or not delays.any():
        return value
    late = np.median(
        [bench.motion.late(r) for r in bench.rollouts(bench.near(rng, value, NEIGHBOURS)) if r is not None]
    )
    return np.where(delays, np.clip(value - late * bench.motion.step, *bench.box), value)


def written(
    params: Params, bench: Bench, known: np.ndarray, value: np.ndarray, sigma: np.ndarray, engine: str, report: dict
) -> Params:
    values, source = dict(params.values), f"sysid.fit: {report['rollouts']} runs of {engine} against the clip"
    for u, x, s, k in zip(bench.unknowns, map(float, value), map(float, sigma), map(bool, known)):
        if u.own:
            unit = UNITS[u.name.split(":")[1]]
            values[u.name] = Quantity(x, unit, min(s, u.sigma), u.low, u.high, "estimated", source, identifiable=k)
            continue
        said = {"provenance": "identified", "source": source}
        if not k:
            said = {"provenance": "estimated", "source": f"{source}, and the first guess: the clip alone cannot tell"}
        only = engine if u.name.startswith("/pairs/") else None
        values[u.name] = dataclasses.replace(
            values[u.name], value=u.value(x), sigma=s, identifiable=k, engine=only, **said
        )
    return Params(values, {"engine": engine, **report})


def _sources(bench: Bench, answer: Answer) -> dict[str, dict[str, float]]:
    names = [(k, u.name) for k, u in enumerate(bench.unknowns) if not u.own]
    return {name: {what: round(float(np.sqrt(v[k])), 3) for what, v in answer.parts.items()} for k, name in names}


def _correlations(bench: Bench, answer: Answer, known: np.ndarray) -> dict[str, float]:
    scale, found = np.sqrt(np.diag(answer.cov)), np.flatnonzero(known & ~bench.own)
    pairs = [(a, b) for n, a in enumerate(found) for b in found[n + 1 :]]
    return {f"{bench.unknowns[a].name} {bench.unknowns[b].name}":
            round(float(answer.cov[a, b] / scale[a] / scale[b]), 2) for a, b in pairs}  # fmt: skip
