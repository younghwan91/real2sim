"""How far a run is from the film, and from the scene as it was: with the detectors and distances of `evaluate`, in metres and seconds.

Two numbers say how far, each a mean over the things that both know:

- `way`, over the whole movement: from the first thing that moves in the film until all are at rest there. It sees what comes too late.
- `rest`, where the things are at the end.

From the film only what the camera sees counts, to the right and down in the picture: how far away a thing is one camera hardly knows.
A thing that the film shows at its end counts wherever the run has sent it, also out of the picture. Between two runs it is the way in space.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cached_property
from typing import Any

import numpy as np

from ...contract import Camera, Params, Poses, Refused, Rollout
from ...evaluate import motion as see
from ...evaluate import physics as score
from . import happens
from .changes import Case
from .happens import Seen

FLOOR = 1e-4, np.radians(0.1)  # m and rad: no start is known better than this, as `evaluate.physics` has it
READINGS = 8  # of the film, for each run that measures the luck
MEASURES = ("way", "rest")
SAME = 5e-4  # m; two runs that are nearer to each other look the same
# {"way": m, "rest": m, and of each thing by its id "ways": {id: m}, "things": {id: m at the end}}; None: this run cannot say
Far = dict[str, Any]


class Ruler:
    """For the runs of one scene. `followed` is where a tracker saw its things in the film; None: nobody followed them."""

    def __init__(self, was: Case, camera: Camera, followed: Poses | None) -> None:
        self.was, self.camera, self.followed = was, camera, followed and _since(followed, was.scene.t0)

    # --- how far -----------------------------------------------------------------------------------

    def from_film(self, run: Rollout, case: Case) -> Far | None:
        if self.real is None:
            return None
        return self._far(self._as_filmed(run, case), self.real, run.t[0], run.t[-1])

    def apart(self, run: Rollout, case: Case, other: Rollout | None) -> Far | None:
        """From a run of the scene as it was."""
        one, two = self._whole(run, case), self._whole(other, self.was)
        if one is None or two is None:
            return None
        one, two = _common(one, two)
        moving = [m for m in (one, two) if see.starts(m).min() < len(m.t)]
        first = min((int(see.starts(m).min()) for m in moving), default=0)
        last = max((np.nan_to_num(see.all_rest(m), nan=len(m.t)) for m in moving), default=0)
        count = min(len(one.t), len(two.t))
        rows = slice(first, max(first + 1, min(count, int(last) + 1)))
        way = np.linalg.norm(one.pos[rows] - two.pos[rows], axis=-1)
        rest = np.linalg.norm(_ends(one) - _ends(two), axis=-1)
        return _said(way, rest, one.ids)

    def _far(self, sim: see.Motion, real: see.Motion, since: float = -np.inf, until: float = np.inf) -> Far:
        sim, real = _common(sim, real)
        seen = self.camera.T()[:3, :2]  # to the right and down in the picture
        try:
            rows = see.window(real)
        except Refused:  # nothing moves in the film
            rows = slice(0, len(real.t))
        known = (real.t[rows] >= since - 1e-6) & (real.t[rows] <= until + 1e-6)
        way = np.linalg.norm((sim.pos - real.pos)[rows][known] @ seen, axis=-1)
        rest = np.linalg.norm((_ends(sim) - _ends(real)) @ seen, axis=-1)
        rest[real.left] = np.nan
        return _said(way, rest if until + 1e-6 >= real.t[-1] else np.full_like(rest, np.nan), sim.ids)

    # --- how much of that is luck ------------------------------------------------------------------

    def luck(
        self,
        roll: Callable[[Sequence[dict[str, float]]], list[Rollout | None]],
        params: Params,
        runs: int = 16,
        seed: int = 0,
    ) -> dict[str, float] | None:
        """m by which `way` and `rest` differ between two runs that nobody can tell apart: every start is off by as much as its place may
        be wrong, and so is every reading of the film. Twice the spread: a difference below it says nothing. `params` are those that
        `roll` computes with."""
        if self.real is None:
            return None
        starts, _ = score.scattered_starts(self.followed, self.real, params, runs, FLOOR, seed)
        sims = [self._as_filmed(run, self.was) for run in roll(starts) if run is not None]
        rng, unsure = np.random.default_rng(seed), self._unsure()
        found = []
        for sim in sims:
            for _ in range(READINGS):
                read = replace(self.real, pos=self.real.pos + rng.normal(size=unsure.shape) * unsure)
                far = self._far(sim, read)
                found.append([far["way"], far["rest"]])
        table = np.array(found, float)
        known = np.isfinite(table).sum(0) > 1  # nobody sees where things end that leave the picture
        return {
            measure: float(2 * np.nanstd(table[:, k], ddof=1)) if known[k] else None
            for k, measure in enumerate(MEASURES)
        }

    def _unsure(self) -> np.ndarray:
        """(N, 3) m, by how much the places of each thing in the film may be off, the same in all pictures."""
        rows = [self.followed.sigma(i)[:, :3] for i in self.real.ids]
        return np.array([np.median(x[(x < 0.1).all(1)], axis=0) if (x < 0.1).all(1).any() else [0, 0, 0] for x in rows])

    def facts(self, run: Rollout, case: Case, other: Rollout | None) -> list[dict[str, Any]]:
        """What happens in the run, in the film (`real`) and in a run of the scene as it was (`original`), and when."""
        before = Seen(self.was, self._whole(other, self.was), other)
        return happens.facts(Seen(case, self._whole(run, case), run), Seen(self.was, self.real), before)

    # --- motions -----------------------------------------------------------------------------------

    @cached_property
    def real(self) -> see.Motion | None:
        """The film, as a tracker saw it."""
        if self.followed is None:
            return None
        known = replace(self.was.assets, items=[a for a in self.was.assets.items if a.id in self.followed.pos])
        try:
            return see.film(self.followed, known, self.camera, self.followed.frames, self.followed.t)
        except Refused:  # nothing rigid moves, or the camera does
            return None

    def _as_filmed(self, run: Rollout, case: Case) -> see.Motion:
        """At the very moments at which the film was read."""
        return see.film(run, case.assets, self.camera, self.real.frame, self.real.t)

    def _whole(self, run: Rollout | None, case: Case) -> see.Motion | None:
        """At every picture of the film, and at the same pace on to the end of the run. None: there is no run, or nothing rigid moves."""
        if run is None or not any(a.role == "dynamic" and not a.soft for a in case.assets.items):
            return None
        t = self.camera.t
        step = float(np.median(np.diff(t)))
        t = np.concatenate([t[t <= run.t[-1] + step / 2], np.arange(t[-1] + step, run.t[-1] - step / 2, step)])
        frame = np.flatnonzero(t >= run.t[0] - 1e-6)
        return see.film(run, case.assets, self.camera, frame, t[frame])


def _since(followed: Poses, begun: float) -> Poses | None:
    """What the film shows before the simulation begins happens in no run: a hand lets go of a thing, or it rolls into the picture."""
    rows = followed.t >= begun - 1e-6
    if rows.all() or not rows.any():
        return followed if rows.any() else None
    tables = {
        name: {i: x[rows] for i, x in getattr(followed, name).items()} for name in ("pos", "quat", "info", "state")
    }
    return replace(followed, frames=followed.frames[rows], t=followed.t[rows], **tables)


def _ends(motion: see.Motion) -> np.ndarray:
    """(N, 3) m, where each thing ends."""
    return see.end(happens.as_looked_at(motion))[0]


def _common(one: see.Motion, two: see.Motion) -> tuple[see.Motion, see.Motion]:
    """Both with the things only that both have, in one order."""
    ids = tuple(i for i in one.ids if i in two.ids)
    return _only(one, ids), _only(two, ids)


def _only(motion: see.Motion, ids: tuple[str, ...]) -> see.Motion:
    if ids == motion.ids:
        return motion
    n = [motion.ids.index(i) for i in ids]
    return replace(
        motion, ids=ids, pos=motion.pos[:, n], quat=motion.quat[:, n], box=motion.box[n],
        forms=tuple(motion.forms[k] for k in n), left=motion.left[n],
    )  # fmt: skip


def _said(way: np.ndarray, rest: np.ndarray, ids: Sequence[str]) -> Far:
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else None
    each = [mean(column) for column in way.T]
    return {
        "way": mean(way),
        "rest": mean(rest),
        "ways": {i: x for i, x in zip(ids, each, strict=True) if x is not None},
        "things": {i: float(x) for i, x in zip(ids, rest, strict=True) if np.isfinite(x)},
    }


# --- which of many is nearest ----------------------------------------------------------------------


def farthest(points: Sequence[tuple[float, float | None]]) -> dict[str, Any] | None:
    """What a range says when nobody followed the film, of (value, how far it is from the scene as it was): `kind` is `differs`, and `values` the
    one with which most changes, or `flat`, nobody would see a difference. A run that broke is None."""
    known = sorted((value, far) for value, far in points if far is not None)
    if len(known) < 2:
        return None
    value, far = max(known, key=lambda point: point[1])
    said = {"in_a_row": True, "far": far, "edge": None}
    return (
        {"kind": "flat", "values": [value for value, _ in known]} | said
        if far < SAME
        else {"kind": "differs", "values": [value]} | said
    )


def nearest(
    points: Sequence[tuple[float, float | None]], luck: float | None, least: float = -np.inf, most: float = np.inf
) -> dict[str, Any] | None:
    """Which value is nearest to the film, of (value, how far it is), and whether one can say so.

    `kind`: `nearest`, one value is; `alike`, several are, because they differ by less than `luck`, or than anybody sees as long as that is not
    known; `flat`, all of them are, so that the film cannot tell. `in_a_row`: so is every value between them. `edge`: the best lies at this end
    of what was tried, and what is beyond it was not, unless nothing can be beyond `least` and `most`. A run that broke is None."""
    known = sorted((value, far) for value, far in points if far is not None)
    if len(known) < 2:
        return None
    best = min(far for _, far in known)
    rows = [k for k, (_, far) in enumerate(known) if far <= best + (SAME if luck is None else luck)]
    near, in_a_row = [known[k][0] for k in rows], rows[-1] - rows[0] < len(rows)
    kind = "flat" if len(near) == len(known) else "alike" if len(near) > 1 else "nearest"
    ends = {"low": (known[0][0], known[0][0] > least), "high": (known[-1][0], known[-1][0] < most)}
    edge = next((name for name, (end, more) in ends.items() if end in near and more), None)
    return {
        "kind": kind,
        "values": near,
        "in_a_row": in_a_row,
        "far": best,
        "edge": edge if kind != "flat" else None,
    }
