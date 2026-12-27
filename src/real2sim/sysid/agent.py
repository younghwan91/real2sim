"""The search as a list of decisions: each says what to try next, code computes every number.

This is the loop of Agent∇Sim (preprint of 23 December 2026, sections 3 and 4.1). An agent looks at where simulation and
video differ and decides how the search goes on: with which model, from which earlier candidate, which numbers may
change, by which method and how far. Every method ends in one candidate, and that is judged by full runs from the first
state, over starts that nobody can tell apart. One that is no better stays in the list and may be started from again.

A decision is one row of the module's `decisions`; only `operation` has no default:

    { operation = "lm", anchor = "c3", variables = ["friction"], reach = "small", look = "rest", reason = "..." }

    sample     even draws around the anchor, and a regression of the numbers on the differences. It alone narrows the
               ranges, by what the differences say and never by where it looked
    probe      each number up and down on its own
    grid       one number at 11 levels, or two at 7 by 7
    cmaes      evolution strategy with covariance matrix adaptation, 8 generations of 8
    lm         Levenberg-Marquardt on the mean difference, slopes from finite steps, up to three rounds
    stop       enough; `reason` may say what no number explains. The conclusion takes the model of the best candidate and
               draws in what is left of its ranges, which is all of them when that model was never sampled

    model      one of the module's `models`, by default the anchor's. What only the new one has begins at its first guess
    anchor     "best" or the name of a candidate; c0 is the first guess with the first model
    variables  ends of names: "friction", "a__b:restitution", "density", "delay"; without any, all but starts, delays and
               densities, which are known better
    reach      small, medium, large: a step of 0.1, 0.3 and 1 sigma of the first guess. `sample` and `grid` go three
               steps to either side
    look       "all" or a part of the motion: the differences that the method goes by. A candidate is judged by all
    expect     which of them should fall; the log says whether it did

The rows are the log as well: the same rows give the same runs, without an agent. After a list that does not end with
`stop`, `Params.fit["search"]` shows what the next row can be based on, and the numbers are those of the best candidate.
`go_on` is for an agent at work: it carries out what is new and keeps every run, so that none is paid for twice.

The best candidate has the lowest loss, but a number that a model has more must gain more than it would on noise alone, and
of candidates that luck cannot tell apart the one with fewer numbers is the better one. More than that one clip cannot
say; which of two models is right shows on a motion that neither was fitted to.

Not taken over from the paper: gradients of the simulator, because no engine here gives them, and models the agent makes up
itself: it chooses among those that somebody wrote down and that the engine loads.
"""

from __future__ import annotations

import itertools
import json
import pickle
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..contract import Refused
from .search import Bench

DEFAULTS = {
    "model": "", "anchor": "best", "variables": (), "reach": "medium", "look": "all", "expect": "all", "reason": ""
}  # fmt: skip
REACH = {"small": 0.1, "medium": 0.3, "large": 1.0}
GENERATIONS, SIZE = 8, 8  # of `cmaes`
DAMPING = (0.01, 0.1, 1.0, 10.0)  # of `lm`, all tried
ROUNDS = 3  # of `lm`
LEAST = 3  # draws for each number of a model, the fewest for a regression
EARNS = 2.0  # squared sigmas that a number more has to gain (Akaike's criterion)
KEPT = ("left", "boxes", "model", "done", "rows", "log", "candidates")  # of a search that goes on in another process

Loss = dict[str, np.ndarray]


@dataclass
class Candidate:
    model: str
    x: np.ndarray
    loss: dict[str, float]  # all = the parts of the motion + guesses: how far what is known already is from its guess
    luck: float  # sigma of `all`, which is a mean over a few runs
    off: dict  # rms errors, and below how they go over the motion: as the motion tells them
    misses: dict


class Search:
    """Decisions carried out with one bench per model, and so many runs in all. `judges` of them, a hair's breadth apart,
    judge a candidate, half as many a point on the way to one. `was`: what `kept` gave, to go on from there."""

    def __init__(
        self, benches: Mapping[str, Bench], seed: int, runs: int, judges: int, was: Mapping | None = None
    ) -> None:
        self.benches, self.seed, self.left = dict(benches), seed, runs
        self.judges, self.few = judges, max(judges // 2, 1)
        self.batch = runs // 2 - 2 * judges  # of `sample`, at most: two of them fit in
        self.boxes = {name: bench.box for name, bench in self.benches.items()}
        self.model = next(iter(self.benches))  # of the decision that is carried out
        self.done = False
        self.rows: list[dict] = []  # as they were asked for
        self.log: list[dict] = []  # the same with what came of them
        self.candidates: list[Candidate] = []
        self.rng = np.random.default_rng([seed, 0])
        if was is None:
            self._judge(self.bench.guess)
            return
        if gone := set(was["runs"]) - set(self.benches):
            raise Refused("bad_model", f"{', '.join(sorted(gone))}: was there before and is missing")
        for name in KEPT:
            setattr(self, name, was[name])
        self.boxes = {name: bench.box for name, bench in self.benches.items()} | self.boxes  # a model may be new
        for name, kept in was["runs"].items():
            self.benches[name].X, self.benches[name].R, self.benches[name].spent = kept

    def kept(self) -> dict:
        runs = {name: (bench.X, bench.R, bench.spent) for name, bench in self.benches.items()}
        return {name: getattr(self, name) for name in KEPT} | {"runs": runs}

    @property
    def bench(self) -> Bench:
        return self.benches[self.model]

    @property
    def best(self) -> int:
        numbers = [int(self.benches[c.model].even.sum()) for c in self.candidates]
        each = EARNS * self.bench.motion.lasting.mean()  # one squared sigma of a lasting error, as a loss
        price = [c.loss["all"] + each * n for c, n in zip(self.candidates, numbers)]
        luck, lowest = [c.luck for c in self.candidates], int(np.argmin(price))
        near = [k for k, p in enumerate(price) if p - price[lowest] <= 2 * np.hypot(luck[k], luck[lowest])]
        return min(near, key=lambda k: (numbers[k], price[k]))

    def step(self, decision: Mapping) -> None:
        d = DEFAULTS | dict(decision)
        method, anchor, free = self._read(d)
        self.rng = np.random.default_rng([self.seed, len(self.log) + 1])
        if method is None:
            self.model, self.done = self.candidates[self.best].model, True
            self.rows.append(dict(decision))
            self.log.append(d | {"model": self.model})
            return
        start, left = self.candidates[anchor], self.left
        x, saw = method(self._carried(start), free, REACH[d["reach"]], d["look"])
        self._judge(np.clip(x, *self.bench.box))
        made, what = self.candidates[-1], d["expect"]
        result = {
            "candidate": f"c{len(self.candidates) - 1}", "from": f"c{anchor}", "runs": left - self.left,
            "gain": _short(start.loss["all"] - made.loss["all"]), "held": made.loss[what] < start.loss[what], "saw": saw,
        }  # fmt: skip
        self.rows.append(dict(decision))
        self.log.append(d | {"model": self.model} | result)

    def costs(self, model: str, free: int) -> dict[str, int]:
        """Runs that each method needs with so many free numbers, the judging included; `lm` for one round."""
        points = {
            "probe": 2 * free,
            "grid": 11 if free == 1 else 49,
            "cmaes": GENERATIONS * SIZE,
            "lm": 2 * free + 1 + len(DAMPING),
        }
        return {"sample": self._draws(model) + self.judges} | {k: n * self.few + self.judges for k, n in points.items()}

    def _draws(self, model: str) -> int:
        return max(min(self.batch, self.left - self.judges), LEAST * len(self.benches[model].unknowns))

    def seen(self) -> dict:
        """What a decision can be based on."""
        best, ranges = self.candidates[self.best], {}
        for name, bench in self.benches.items():
            rows = zip(bench.unknowns, *self.boxes[name])
            ranges[name] = {u.name: [_short(u.value(x)) for x in (u.guess, a, z)] for u, a, z in rows if not u.own}
        unknowns = self.benches[best.model].unknowns
        return {
            "runs_left": self.left,
            "runs_needed": {f"{n} free": self.costs(best.model, n) for n in (1, 2, len(unknowns))},
            "ranges": ranges,  # for each model: the first guess, then the lowest and the highest that are left
            "candidates": {f"c{k}": self._told(c) for k, c in enumerate(self.candidates)},
            "best": f"c{self.best}",
            "best_off": best.off,
            "best_misses": best.misses,
            "best_in_sigmas": {u.name: _short((x - u.guess) / u.sigma) for u, x in zip(unknowns, best.x) if not u.even},
            "log": self.log,
        }

    def _told(self, c: Candidate) -> dict:
        numbers = {u.name: _short(u.value(x)) for u, x in zip(self.benches[c.model].unknowns, c.x) if u.even}
        return {"model": c.model} | {k: _short(v) for k, v in c.loss.items()} | {"luck": _short(c.luck)} | numbers

    def _read(self, d: Mapping) -> tuple[Callable | None, int, np.ndarray]:
        """The method, the candidate and the free numbers that a decision names; its model becomes the one in use."""

        def wrong(what: str) -> Refused:
            return Refused("bad_decision", f"decision {len(self.log) + 1}: {what}")

        methods = {"sample": self._sample, "probe": self._probe, "grid": self._grid, "cmaes": self._cmaes,
                   "lm": self._lm, "stop": None}  # fmt: skip
        parts = ["all", *self.bench.motion.parts]
        there = {"operation": methods, "model": ["", *self.benches], "reach": REACH, "look": parts, "expect": parts,
                 "anchor": ["best", *(f"c{k}" for k in range(len(self.candidates)))]}  # fmt: skip
        if odd := set(d) - set(DEFAULTS) - {"operation"}:
            raise wrong(f"nothing is called {', '.join(sorted(odd))}")
        for key, among in there.items():
            if d.get(key) not in among:
                raise wrong(f"{key} = {d.get(key)!r}; there are {', '.join(map(repr, among))}")
        anchor = self.best if d["anchor"] == "best" else int(d["anchor"][1:])
        model = d["model"] or self.candidates[anchor].model
        names, ends = [u.name for u in self.benches[model].unknowns], d["variables"]
        ends = (ends,) if isinstance(ends, str) else tuple(ends)
        if none := [e for e in ends if not any(n.endswith(e) for n in names)]:
            raise wrong(f"no number ends with {none[0]!r}; there are {', '.join(names)}")
        free = np.flatnonzero([n.endswith(ends) for n in names] if ends else self.benches[model].even)
        if d["operation"] == "grid" and len(free) > 2:
            raise wrong(f"a grid takes one or two numbers, not {len(free)}")
        needed = self.costs(model, len(free)).get(d["operation"], 0)
        if self.done:
            raise wrong("the search was stopped before it")
        if needed > self.left:
            raise wrong(f"it needs {needed} runs, and {self.left} are left")
        self.model = model
        return methods[d["operation"]], anchor, free

    def _carried(self, made: Candidate) -> np.ndarray:
        """A candidate's numbers as those of the model in use."""
        was = {u.name: x for u, x in zip(self.benches[made.model].unknowns, made.x)}
        return np.array([was.get(u.name, u.guess) for u in self.bench.unknowns])

    # --- the methods; each gives a candidate and what is worth knowing of the way there ----------------------------

    def _sample(self, x: np.ndarray, free: np.ndarray, reach: float, look: str) -> tuple[np.ndarray, dict]:
        bench, box, side = self.bench, self.boxes[self.model], 3 * reach * self.bench.sigma[free]
        around, draws = box.copy(), self._draws(self.model)
        around[:, free] = np.clip([x[free] - side, x[free] + side], *box[:, free])
        bench.run(bench.draw(self.rng, draws, around))
        self.left -= draws
        mean, cov = bench.update(bench.nearest(np.arange(len(bench.X) - draws, len(bench.X))))
        # A regression cannot leave more open than the draws did. What they did not cover is not known any better.
        said = 1 / np.diag(cov) - 12 / np.ptp(around, 0) ** 2
        sigma = np.where(bench.even, np.maximum(said, 1e-12) ** -0.5, np.sqrt(np.diag(cov)))
        self.boxes[self.model] = bench.narrowed(box, around, mean, sigma)
        told = {}
        for u, m, s in zip(bench.unknowns, mean, sigma):
            if u.even:
                told[u.name] = [_short(u.value(m)), _short(s) if s < u.high - u.low else None]  # None: says nothing
        return mean, told

    def _probe(self, x: np.ndarray, free: np.ndarray, reach: float, look: str) -> tuple[np.ndarray, dict]:
        steps = np.eye(len(x))[free] * reach * self.bench.sigma
        ends = x + np.concatenate([steps, -steps])
        loss = self._loss(ends)
        told = [self._split(loss, k) for k in range(len(ends))]
        names = [self.bench.unknowns[k].name for k in free]
        return ends[np.argmin(_by(loss, look))], {
            n: {"up": up, "down": down} for n, up, down in zip(names, told, told[len(free) :])
        }

    def _grid(self, x: np.ndarray, free: np.ndarray, reach: float, look: str) -> tuple[np.ndarray, list]:
        levels = np.linspace(-3, 3, 11 if len(free) == 1 else 7) * reach
        ends = np.repeat(x[None], len(levels) ** len(free), 0)
        ends[:, free] += np.array(list(itertools.product(levels, repeat=len(free)))) * self.bench.sigma[free]
        ends = np.clip(ends, *self.bench.box)
        loss, names = self._loss(ends), [(k, self.bench.unknowns[k]) for k in free]
        rows = [{u.name: _short(u.value(e[k])) for k, u in names} | self._split(loss, n) for n, e in enumerate(ends)]
        return ends[np.argmin(_by(loss, look))], rows

    def _cmaes(self, x: np.ndarray, free: np.ndarray, reach: float, look: str) -> tuple[np.ndarray, list]:
        """Hansen's tutorial (arXiv 1604.00772), with the triangular root of the covariance."""
        n, half = len(free), SIZE // 2
        weight = np.log(half + 0.5) - np.log(np.arange(1, half + 1))
        weight /= weight.sum()
        mu = 1 / (weight**2).sum()
        c_step, c_path = (mu + 2) / (n + mu + 5), (4 + mu / n) / (n + 4 + 2 * mu / n)
        c_one = 2 / ((n + 1.3) ** 2 + mu)
        c_mu = min(1 - c_one, 2 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + mu))
        damping = 1 + 2 * max(0.0, np.sqrt((mu - 1) / (n + 1)) - 1) + c_step
        usual = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n**2))
        mean, step, cov = np.zeros(n), reach, np.eye(n)
        step_path, path, way = np.zeros(n), np.zeros(n), []
        for generation in range(1, GENERATIONS + 1):
            root = np.linalg.cholesky(cov)
            drawn = self.rng.standard_normal((SIZE, n)) @ root.T
            points = np.repeat(x[None], SIZE, 0)
            points[:, free] += (mean + step * drawn) * self.bench.sigma[free]
            loss = _by(self._loss(points), look)
            best = drawn[np.argsort(loss)[:half]]
            move = weight @ best
            mean = mean + step * move
            step_path = (1 - c_step) * step_path
            step_path += np.sqrt(c_step * (2 - c_step) * mu) * np.linalg.solve(root, move)
            long = np.linalg.norm(step_path) / np.sqrt(1 - (1 - c_step) ** (2 * generation))
            going = long < (1.4 + 2 / (n + 1)) * usual
            path = (1 - c_path) * path + going * np.sqrt(c_path * (2 - c_path) * mu) * move
            kept = 1 - c_one - c_mu + (not going) * c_one * c_path * (2 - c_path)
            cov = kept * cov + c_one * np.outer(path, path) + c_mu * (best.T * weight) @ best
            step *= np.exp(c_step / damping * (np.linalg.norm(step_path) / usual - 1))
            way.append(_short(loss.min()))
        found = x.copy()
        found[free] += mean * self.bench.sigma[free]
        return found, way

    def _lm(self, x: np.ndarray, free: np.ndarray, reach: float, look: str) -> tuple[np.ndarray, list]:
        bench, seen, way = self.bench, self._columns(look), []
        tie = np.where(bench.even[free], 0.0, bench.motion.lasting.mean())  # what a sigma from the guess costs
        steps, needed = np.eye(len(x))[free] * reach * bench.sigma, self.costs(self.model, len(free))["lm"]
        for _ in range(ROUNDS):
            if self.left < needed:
                break
            points, R = self._tried(np.concatenate([x[None], x + steps, x - steps]))
            now, ends = R[:, :, seen].mean(1)[0], np.split(R[1:, :, seen].mean(1), 2)
            apart = np.diag(np.subtract(*np.split(points[1:, free], 2))) / bench.sigma[free]  # less at a bound
            slope = (ends[0] - ends[1]).T / apart
            strained = (x - bench.guess)[free] / bench.sigma[free]
            pull, bent = slope.T @ now + tie * strained, slope.T @ slope + np.diag(tie)
            moves = [np.linalg.solve(bent + d * np.diag(np.diag(bent) + 1e-9), -pull) for d in DAMPING]
            tried = np.repeat(x[None], len(moves), 0)
            tried[:, free] += np.array(moves) * bench.sigma[free]
            before, loss = _by(self._parts(points[:1], R[:1]), look)[0], _by(self._loss(tried), look)
            way.append([_short(before), _short(loss.min())])
            if loss.min() >= before:
                break
            x = np.clip(tried[np.argmin(loss)], *bench.box)
        return x, way

    # --- runs ----------------------------------------------------------------------------------------------------

    def _tried(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The points, inside the ranges, and the residuals (points, few, M) of runs a hair's breadth around them, the same
        breadths for all: what differs between two points is then the points' own."""
        X = np.clip(X, *self.bench.box)
        near = X[:, None] + self.bench.near(self.rng, np.zeros(X.shape[1]), self.few)
        self.left -= len(X) * self.few
        return X, self.bench.residuals(near.reshape(-1, X.shape[1])).reshape(len(X), self.few, -1)

    def _loss(self, X: np.ndarray) -> Loss:
        return self._parts(*self._tried(X))

    def _parts(self, X: np.ndarray, R: np.ndarray) -> Loss:
        """Each part of the loss, for every point the mean over its runs."""
        bench = self.bench
        loss = {name: (R[..., columns] ** 2).sum(-1).mean(-1) for name, columns in bench.motion.parts.items()}
        strained = ((X - bench.guess) / bench.sigma)[:, ~bench.even]
        loss["guesses"] = (strained**2).sum(-1) * bench.motion.lasting.mean()
        return loss | {"all": sum(loss.values())}

    def _split(self, loss: Loss, k: int) -> dict[str, float]:
        return {name: _short(loss[name][k]) for name in self.bench.motion.parts}

    def _columns(self, look: str) -> np.ndarray:
        motion = self.bench.motion
        return np.ones(motion.size, bool) if look == "all" else motion.parts[look]

    def _judge(self, x: np.ndarray) -> None:
        motion, rollouts = self.bench.motion, self.bench.rollouts(self.bench.near(self.rng, x, self.judges))
        self.left -= self.judges
        R = motion.residuals(rollouts)
        loss = {name: float(v[0]) for name, v in self._parts(x[None], R[None]).items()}
        luck = float((R**2).sum(1).std() / np.sqrt(self.judges))
        self.candidates.append(Candidate(self.model, x, loss, luck, motion.table(rollouts), motion.misses(rollouts)))


def go_on(folder: Path, benches: Mapping[str, Bench], seed: int, runs: int, judges: int) -> Search:
    """The search of an agent at work. It adds a row to `decisions.json` and calls this again: what is new is carried out,
    all runs are kept in `state.pkl`, and `observation.json` says what the next row can be based on. `benches` may have
    got another model meanwhile."""
    asked, state = folder / "decisions.json", folder / "state.pkl"
    rows = json.loads(asked.read_text()) if asked.exists() else []
    search = Search(benches, seed, runs, judges, pickle.loads(state.read_bytes()) if state.exists() else None)
    if rows[: len(search.rows)] != search.rows:
        raise Refused("bad_decision", "a row that was carried out has changed; begin again in another folder")
    _keep(folder, search)
    for row in rows[len(search.rows) :]:
        search.step(row)
        _keep(folder, search)
    return search


def _keep(folder: Path, search: Search) -> None:
    part = folder / "state.part"
    part.write_bytes(pickle.dumps(search.kept()))
    part.replace(folder / "state.pkl")  # a call that is cut off here leaves the state before it
    (folder / "observation.json").write_text(_lines(search.seen()))


def _lines(told: dict) -> str:
    """JSON with one line for each entry of an entry: a reader pays for every line."""
    parts = []
    for key, value in told.items():
        text = json.dumps(value)
        if isinstance(value, dict) and value:
            text = "{\n  " + ",\n  ".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in value.items()) + "\n }"
        elif isinstance(value, list) and value:
            text = "[\n  " + ",\n  ".join(map(json.dumps, value)) + "\n ]"
        parts.append(f" {json.dumps(key)}: {text}")
    return "{\n" + ",\n".join(parts) + "\n}\n"


def _by(loss: Loss, look: str) -> np.ndarray:
    """What a method makes small: the part it looks at, held by the guesses."""
    return loss["all"] if look == "all" else loss[look] + loss["guesses"]


def _short(x: float) -> float:
    return float(f"{x:.3g}")
