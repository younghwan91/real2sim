"""All computed crashes of one car as one library: the surface cut into patches that move alike in every run, the knots of each run, and what the small
model makes of it."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ...contract import Refused, Structure
from . import patches, score
from .drawn import Drawn, depths, drawn
from .light import openness
from .types import Digest, Library

PIECES = ("outside", "inside", "cabin")  # of the page, in the order in which they come
IN_PIECE = {0: 0, 1: 2, 2: 1, 3: 1}  # by `drawn.depths`
WITHIN_M = (
    1e-3,
    2e-3,
    3e-3,
)  # how far the vertices of a piece may be from where the engine had them, as a root mean square over a patch


def build(car: Structure, runs: dict[str, Digest], checks: tuple[str, ...] = ()) -> Library:
    if any(not np.array_equal(its.rows, next(iter(runs.values())).rows) for its in runs.values()):
        raise Refused("other_car", "the runs do not belong to one structure")
    if len({its.made_up for its in runs.values()}) > 1:
        raise Refused(
            "mixed",
            "some of these crashes were computed and some made up by a formula; nobody could tell what the page then says",
        )
    seen, deep = drawn(car), depths(car)
    piece = np.array([IN_PIECE[depth] for depth in deep])[seen.part]
    way = _Ways(seen, runs)
    made = patches.build(car.nodes[seen.node], way.frames, np.array(WITHIN_M)[piece], piece)
    knots = made.solve(way.frames)
    return Library(
        rows=made.rows,
        rest=made.rest,
        count=made.count,
        knots=made.knots,
        weight=made.weight,
        piece=piece[made.rows[made.first[:-1]]].astype(np.int32),
        open=openness(car.nodes[seen.node], seen.faces, deep[seen.part]),
        moves={name: knots[rows] for name, rows in way.rows.items()},
        tables={
            f"{name}/{key}": values.astype(np.float32)
            for name, its in runs.items()
            for key, values in _tables(its).items()
        },
        runs=[_about(name, its, made, knots[way.rows[name]], way) for name, its in runs.items()],
        errors=score.errors(car, runs, checks),
    )


class _Ways:
    """The way of every node in all runs side by side, row after row."""

    def __init__(self, seen: Drawn, runs: dict[str, Digest]) -> None:
        first = next(iter(runs.values()))
        self.at = np.searchsorted(first.rows, seen.node)
        ends = np.cumsum([len(its.t) for its in runs.values()])
        self.rows = {name: slice(end - len(its.t), end) for (name, its), end in zip(runs.items(), ends)}
        self.way = np.empty((len(first.rows), ends[-1], 4), np.int16)
        for name, its in runs.items():
            self.way[:, self.rows[name], :3] = its.move.transpose(1, 0, 2)
            self.way[:, self.rows[name], 3] = np.rint(its.strain.T * (patches.VALUE_M / patches.STEP_M / 255))

    def frames(self, vertices: np.ndarray) -> np.ndarray:
        return self.way[self.at[vertices]].astype(np.float32) * patches.STEP_M


def _tables(its: Digest) -> dict[str, np.ndarray]:
    return {"t": its.t, "way": its.way, "cabin": its.cabin[:, :3], **its.curves}


def _about(name: str, its: Digest, made: patches.Patches, knots: np.ndarray, way: _Ways) -> dict:
    far = []
    for row in range(0, len(knots), 6):
        true = way.way[way.at[made.rows], way.rows[name].start + row, :3] * patches.STEP_M
        far.append(np.linalg.norm(made.ways(knots[row])[:, :3] - true, axis=1))
    off = {"mean": np.mean(far), "p99": np.percentile(far, 99), "most": np.max(far)}
    return {
        "name": name,
        **asdict(its.setting),
        "rows": len(its.t),
        "stop": its.stop,
        "off_m": {key: round(float(value), 5) for key, value in off.items()},
        "engine": its.engine,
        "terms": its.terms,
    }
