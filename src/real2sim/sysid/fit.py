"""`sysid.fit`: from a scene of rigid things, a first guess and the measured motion to numbers with an honest sigma.

    check       what no friction explains is refused: a body beside its place, a first contact at another time
    search      `strategy` "fixed": `search.explore`; "agent": the rows of `decisions`, see `agent`
    conclude    see `search`, like the verdict on each number
    start       with the numbers settled, the start of this take, and the delay that puts its first motion in time
    lowered     all of them, or the first guess, led to the lowest loss near by, where a motion follows its numbers smoothly

What holds for any scene is in `search`, `agent` and `distances`; here and in `motion` things have a pose and nothing else.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np

from ..contract import Assets, Camera, Params, Poses, Quantity, Refused, Scene, load_engine
from .agent import Search
from .motion import Motion
from .search import IDENTIFIED, PRESSED, PRIOR, Answer, Bench, Unknown, conclude, explore, guessed, settle, verdict

COARSER = {
    "mujoco": {"dt": 1 / 480}
}  # per engine, a setting with twice its error, for the search and the second opinion
DELAY = 0.5  # frames, sigma of a driver's delay
ALIKE = 0.1  # sigma of ln: the density of clear wood within a species (Wood Handbook, FPL-GTR-113, table 4-6)
QUIET = 0.2  # s before the first motion that are simulated too
OFF_PLACE, OFF_TIME = 3.0, 2.0  # px at 640 width, frames: beyond these it is no matter of friction
TRIED = 16  # runs for the check
JUDGES = 16  # runs that judge a candidate of the agent's
NEIGHBOURS = 8  # runs a hair's breadth apart that judge one start
SCATTERED = 32  # the same, for the errors that are reported
LOWER, WORTH = 5, 0.9  # rounds of `lowered` at most, each only as long as the loss falls to this share
UNITS = {"dx": "m", "dy": "m", "dyaw": "rad", "delay": "s"}


def fit(
    scene: Scene,
    params: Params,
    poses: Poses,
    camera: Camera,
    assets: Assets,
    engine: str,
    strategy: str,
    models: Mapping[str, Mapping],
    decisions: Sequence[Mapping],
    rollouts: int,
    seeds: int,
    seed: int,
) -> Params:
    if strategy not in ("fixed", "agent") or (strategy == "fixed" and (decisions or len(models) > 1)):
        raise Refused("bad_strategy", '"fixed" or "agent"; only "agent" takes decisions and has a choice of models')
    if scene.soft:
        bends = ", ".join(sorted(scene.soft))
        raise Refused("soft_things", f"{bends}: only rigid things are compared here; `sysid.soft` is for what bends")
    if not (scene.metric and poses.metric and camera.metric and assets.metric):
        raise Refused("not_metric", "without a known length nothing that falls gives a friction")
    if engine not in COARSER:
        raise Refused("no_second_setting", f"{engine}: fit.COARSER needs a setting with twice its own error")
    motion = Motion(scene, poses, camera, assets)
    scene, models = quiet(scene, motion), models or {"plain": {}}
    coarse = {name: benched(scene, params, motion, engine, m, COARSER[engine]) for name, m in models.items()}
    name, rng = next(iter(models)), np.random.default_rng(seed)
    check(coarse[name], rng)

    report = {"engine": engine, "strategy": strategy}
    if strategy == "fixed":
        box = explore(coarse[name], rng, rollouts // 2)
    else:
        search = Search(coarse, seed, rollouts // 2, JUDGES)
        for decision in decisions:
            search.step(decision)
        report["search"] = search.seen()
        best = search.candidates[search.best]
        name, box = best.model, search.boxes[best.model]
        if not search.done:
            values = coarse[name].values(best.x)
            said = {"status": "undecided", "model": {name: dict(models[name])}}
            return undecided(modelled(params, models[name]), values, report | said)
    bench = benched(scene, params, motion, engine, models[name], {})
    params = modelled(params, models[name])
    answer = conclude(bench, coarse[name], rng, box, rollouts // 4, seeds)
    words, value, sigma = verdict(bench, answer)
    spent = bench.spent + sum(c.spent for c in coarse.values())
    value = start(bench, rng, answer, value, rollouts - spent - 2 * SCATTERED - NEIGHBOURS)
    words, value, sigma = lowered(bench, coarse[name], (words, value, sigma))
    words = np.where([pressed(u, x) for u, x in zip(bench.unknowns, value)], PRESSED, words)

    scattered = [bench.rollouts(bench.near(rng, x, SCATTERED)) for x in (bench.guess, value)]
    losses = [float((motion.residuals(r) ** 2).sum(1).mean()) for r in scattered]
    names = list(enumerate(bench.unknowns))
    report |= {
        "status": "fitted",
        "model": {name: dict(models[name])},
        "rollouts": bench.spent + sum(c.spent for c in coarse.values()),
        # both over starts that nobody can tell apart: a single run follows luck
        "loss": {"guess": round(losses[0], 2), "fitted": round(losses[1], 2)},
        "px": {"guess": motion.table(scattered[0]), "fitted": motion.table(scattered[1])},
        "told": {u.name: str(words[k]) for k, u in names if not u.own},
        "sigma": _sources(bench, answer),
        "correlation": _correlations(bench, answer, words == IDENTIFIED),
        "start": {u.name: round(float(value[k] / u.sigma), 2) for k, u in names if u.own},  # in sigmas of the pose
        "profile": {u.name: coarse[name].profile(k) for k, u in names if u.even},
    }
    return written(params, bench, words, value, sigma, report)


def modelled(params: Params, model: Mapping) -> Params:
    """The numbers that a model has: all but those that end like one of its `without`."""
    ends = tuple(model.get("without", ()))
    if none := [e for e in ends if not any(name.endswith(e) for name in params.values)]:
        raise Refused("bad_model", f"without {none[0]!r}: no number ends like that")
    return Params({name: q for name, q in params.values.items() if not name.endswith(ends)})


def benched(scene: Scene, params: Params, motion: Motion, engine: str, model: Mapping, settings: Mapping) -> Bench:
    """One model against the video. What it says besides `without` are settings of the engine."""
    params = modelled(params, model)
    settings = {k: v for k, v in model.items() if k != "without"} | settings
    return Bench(motion, unknowns(scene, params, motion), load_engine(engine, scene, params, **settings).run)


def unknowns(scene: Scene, params: Params, motion: Motion) -> list[Unknown]:
    """The numbers of the first guess, the start of every body and the delay of every driver of this take. Of bodies with one
    surface only the differences in density are looked for: what they weigh together no motion shows."""
    found, kinds = [], Counter(scene.surfaces[i] for i in scene.pos0)
    for u in guessed(params.shared().values):
        if u.name.endswith(":density"):
            several = kinds[scene.surfaces[u.name.split("/")[2].split(":")[0]]] > 1
            sigma = min(u.sigma, ALIKE if u.log else ALIKE * u.guess) if several else u.sigma
            low, high, common = u.guess - 3 * sigma, u.guess + 3 * sigma, float(np.sqrt(u.sigma**2 - sigma**2))
            u = Unknown(u.name, u.guess, max(u.low, low), min(u.high, high), sigma, u.log, common=common)
        found.append(u)
    for i, sigma in motion.start_sigma.items():
        for what, s in zip(("dx", "dy", "dyaw"), sigma):
            found.append(Unknown(f"/objects/{i}:{what}", 0.0, -3 * s, 3 * s, s, own=True))
    late = DELAY * motion.step
    return found + [Unknown(f"/drivers/{i}:delay", 0.0, -3 * late, 3 * late, late, own=True) for i in scene.driver_t]


def undecided(params: Params, values: Mapping[str, float], report: dict) -> Params:
    """The best candidate so far, with the sigmas of the first guess: nothing has been concluded."""
    return Params({n: dataclasses.replace(q, value=values.get(n, q.value)) for n, q in params.values.items()}, report)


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


def lowered(bench: Bench, coarse: Bench, found: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What was `found`, and what `settle` makes of it as long as the loss falls, or of the first guess where that ends lower. Runs that are drawn at
    random come near two balls that meet, and no nearer; blocks that fall on each other leave it nothing to do."""
    lowest = bench.score(found[1][None])[0]
    for x in (found[1], bench.guess):
        for _ in range(LOWER):
            made = settle(bench, coarse, x)
            loss = bench.score(made[1][None])[0]
            if not loss < WORTH * lowest:
                break
            found, lowest, x = made, loss, made[1]
    return found


def pressed(u: Unknown, x: float) -> bool:
    """Whether a number ended at one of its ends. Then something else is wrong, such as the camera or a speed, and the number makes up for it."""
    return min(x - u.low, u.high - x) < 0.01 * (u.high - u.low)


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
    params: Params, bench: Bench, words: np.ndarray, value: np.ndarray, sigma: np.ndarray, report: dict
) -> Params:
    values, engine = dict(params.values), report["engine"]
    source = f"sysid.fit: {report['rollouts']} runs of {engine} against the clip"
    for u, x, s, word in zip(bench.unknowns, map(float, value), map(float, sigma), words):
        known, was = bool(word == IDENTIFIED), values.get(u.name)
        if u.own:
            unit = UNITS[u.name.split(":")[1]]
            made = Quantity(x, unit, min(s, u.sigma), u.low, u.high, "estimated", source, identifiable=known)
        elif word == PRIOR:
            made = dataclasses.replace(was, source=f"{was.source}; {PRIOR}: the clip cannot tell", identifiable=False)
        else:
            said = ("identified", source) if known else ("estimated", f"{source}, {word}: the clip alone cannot tell")
            made = dataclasses.replace(
                was, value=u.value(x), sigma=s, provenance=said[0], source=said[1], identifiable=known,
                engine=engine if u.even else None,
            )  # fmt: skip
        values[u.name] = made
    return Params(values, report)


def _sources(bench: Bench, answer: Answer) -> dict[str, dict[str, float]]:
    names = [(k, u.name) for k, u in enumerate(bench.unknowns) if not u.own]
    return {name: {what: round(float(np.sqrt(v[k])), 3) for what, v in answer.parts.items()} for k, name in names}


def _correlations(bench: Bench, answer: Answer, known: np.ndarray) -> dict[str, float]:
    scale, found = np.sqrt(np.diag(answer.cov)), np.flatnonzero(known & ~bench.own)
    pairs = [(a, b) for n, a in enumerate(found) for b in found[n + 1 :]]
    return {f"{bench.unknowns[a].name} {bench.unknowns[b].name}":
            round(float(answer.cov[a, b] / scale[a] / scale[b]), 2) for a, b in pairs}  # fmt: skip
