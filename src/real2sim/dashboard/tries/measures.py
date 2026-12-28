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
from .changes import Case
from .words import Say, named, with_particle

FLOOR = 1e-4, np.radians(0.1)  # m and rad: no start is known better than this, as `evaluate.physics` has it
READINGS = 8  # of the film, for each run that measures the luck
STOOD = 0.02  # s; what touches so soon after the start stood together from the start
MEASURES: dict[
    str, dict[str, Say]
] = {  # what they are called, when measured from the film and from the scene as it was
    "way": {
        "film": {"en": "How far from the video, all the way", "ko": "움직이는 내내 영상과 얼마나 다른가"},
        "original": {
            "en": "How far from the scene as it was, all the way",
            "ko": "움직이는 내내 원래 장면과 얼마나 다른가",
        },
    },
    "rest": {
        "film": {"en": "How far from the video at the end", "ko": "멈춘 자리가 영상과 얼마나 다른가"},
        "original": {
            "en": "How far from the scene as it was at the end",
            "ko": "멈춘 자리가 원래 장면과 얼마나 다른가",
        },
    },
}
Far = dict[str, Any]  # {"way": m, "rest": m, "things": {id: m at the end}}; None: this run cannot say
IN_FILM_AND_RUN = {
    "en": "Measured in the same way in the video and in the simulation.",
    "ko": "영상과 시뮬레이션을 같은 방법으로 쟀습니다.",
}
BY_THE_ENGINE = {"en": "Computed by the physics engine.", "ko": "물리 엔진이 계산한 값입니다."}


class Ruler:
    """For the runs of one scene. `followed` is where a tracker saw its things in the film; None: nobody followed them."""

    def __init__(self, was: Case, camera: Camera, followed: Poses | None) -> None:
        self.was, self.camera, self.followed = was, camera, followed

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
        rest = np.linalg.norm(see.end(one)[0] - see.end(two)[0], axis=-1)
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
        rest = np.linalg.norm((see.end(sim)[0] - see.end(real)[0]) @ seen, axis=-1)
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
        spread = 2 * np.nanstd(np.array(found, float), axis=0, ddof=1)
        return dict(zip(("way", "rest"), map(float, spread)))

    def _unsure(self) -> np.ndarray:
        """(N, 3) m, by how much the places of each thing in the film may be off, the same in all pictures."""
        rows = [self.followed.sigma(i)[:, :3] for i in self.real.ids]
        return np.array([np.median(x[(x < 0.1).all(1)], axis=0) if (x < 0.1).all(1).any() else [0, 0, 0] for x in rows])

    # --- what happens ------------------------------------------------------------------------------

    def facts(self, run: Rollout, case: Case, other: Rollout | None) -> list[dict[str, Any]]:
        """What happens in the run, in the film (`real`) and in a run of the scene as it was (`original`), and when."""
        sims = self._whole(run, case), self._whole(other, self.was)
        made = []

        def add(name: str, unit: str, say: Say, by: Say, value: Any, real: Any, original: Any) -> None:
            if value or real or original:  # what happens nowhere is no line
                row = {"id": name, "say": say, "unit": unit, "value": value, "real": real, "original": original}
                made.append(row | {"measured_by": by})

        before = None if other is None else _touch(other, self.was)
        add("touches", "s", _touching(case), BY_THE_ENGINE, _touch(run, case), None, before)
        three = sims[0], self.real, sims[1]
        begins = (
            run.t[0] > self.was.scene.t0 + STOOD
        )  # in the middle of the film, where some have fallen and others are falling
        for name, what, say in HAPPENS:
            if name == "rests" or not (
                begins or (name == "moves" and self.was.scene.ropes)
            ):  # what a hand holds moves from the start
                found = [None if m is None else what(m) for m in three]
                add(name, "" if name == "fall" else "s", say, IN_FILM_AND_RUN, *found)
        for rope in self.was.scene.ropes:
            en, ko = named(case.names, rope.body).values()
            say = {"en": f"The {en} ends this high above the table", "ko": f"{with_particle(ko, '이', '가')} 멈춘 높이"}
            heights = [None if m is None or rope.body not in m.ids else _height(m, rope.body) for m in three]
            add("height", "m", say, IN_FILM_AND_RUN, *heights)
        return made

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
    return {
        "way": mean(way),
        "rest": mean(rest),
        "things": {i: float(x) for i, x in zip(ids, rest) if np.isfinite(x)},
    }


# --- events ----------------------------------------------------------------------------------------


def _outside(case: Case) -> list[str]:
    """What comes to the others from outside: the driven things, and those that a hand lets down."""
    return [*case.scene.driver_t, *(r.body for r in case.scene.ropes)]


def _touching(case: Case) -> Say:
    """What it is called when the thing from outside first touches another, or when two that nobody moves meet."""
    if not (outside := _outside(case)):
        return {"en": "Two things meet", "ko": "두 물건이 처음 닿음"}
    en, ko = named(case.names, outside[0]).values()
    return {"en": f"The {en} touches", "ko": f"{with_particle(ko, '이', '가')} 처음 닿음"}


def _touch(run: Rollout, case: Case) -> float | None:
    outside = set(_outside(case))
    free = {i for i, role in case.scene.roles.items() if role == "dynamic"}
    pairs = ((float(c["t"]), {c["a"], c["b"]}) for c in run.contacts if c["t"] > run.t[0] + STOOD)
    return next((t for t, pair in pairs if pair <= free | outside and (pair & outside or not outside)), None)


def _time(motion: see.Motion, frame: float) -> float | None:
    return float(np.interp(frame, motion.frame, motion.t)) if np.isfinite(frame) else None


def _moves(motion: see.Motion) -> float | None:
    row = int(see.starts(motion).min())
    return float(motion.t[row]) if row < len(motion.t) else None


def _falls(motion: see.Motion) -> np.ndarray:
    frames = see.passes(motion, see.FALLEN)
    return frames[np.isfinite(frames)]


def _height(motion: see.Motion, i: str) -> float:
    return float(see.end(motion)[0][motion.ids.index(i), 2])


HAPPENS: list[tuple[str, Callable[[see.Motion], Any], Say]] = [
    ("moves", _moves, {"en": "The first thing moves", "ko": "첫 물건이 움직임"}),
    ("fall", lambda m: len(_falls(m)), {"en": "So many things fall over", "ko": "쓰러지는 물건 수"}),
    ("first_falls", lambda m: _time(m, _falls(m).min(initial=np.inf)), {"en": "The first one falls", "ko": "처음 쓰러짐"}),
    ("last_falls", lambda m: _time(m, _falls(m).max(initial=-np.inf)), {"en": "The last one falls", "ko": "마지막으로 쓰러짐"}),
    ("rests", lambda m: _time(m, see.all_rest(m)), {"en": "All are at rest", "ko": "모두 멈춤"}),
]  # fmt: skip


# --- which of many is nearest ----------------------------------------------------------------------


def nearest(
    points: Sequence[tuple[float, float | None]], luck: float | None, least: float = -np.inf, most: float = np.inf
) -> dict[str, Any] | None:
    """Which value is nearest to the film, of (value, how far it is), and whether one can say so.

    `kind`: `nearest`, one value is; `alike`, several are, because they differ by less than `luck`; `flat`, all of them are, so that the
    film cannot tell. `edge`: the best lies at this end of what was tried, and what is beyond it was not, unless nothing can be beyond
    `least` and `most`. A run that broke is None."""
    known = sorted((value, far) for value, far in points if far is not None)
    if len(known) < 2:
        return None
    best = min(far for _, far in known)
    near = [value for value, far in known if far <= best + (luck or 0.0)]
    kind = "flat" if len(near) == len(known) else "alike" if len(near) > 1 else "nearest"
    ends = {"low": (known[0][0], known[0][0] > least), "high": (known[-1][0], known[-1][0] < most)}
    edge = next((name for name, (end, more) in ends.items() if end in near and more), None)
    return {"kind": kind, "values": near, "far": best, "edge": edge if kind != "flat" else None}
