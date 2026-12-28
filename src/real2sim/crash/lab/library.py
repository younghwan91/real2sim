"""All computed crashes of one car as one library: the surface cut into patches that move alike in every run, the knots of each run, and what the small
model makes of it."""

from __future__ import annotations

from dataclasses import asdict, fields

import numpy as np

from ...contract import Course, Refused, Structure
from . import patches, score
from .drawn import Drawn, depths, drawn
from .light import openness
from .small import distinct
from .types import Digest, Library, Setting

PIECES = ("outside", "inside", "cabin")  # of the page, in the order in which they come
IN_PIECE = {0: 0, 1: 2, 2: 1, 3: 1}  # by `drawn.depths`
WITHIN_M = 1e-3, 2e-3, 3e-3  # root mean square over a patch from where the engine had the vertices, by piece


def build(car: Structure, runs: dict[str, Digest], checks: tuple[str, ...] = ()) -> Library:
    """Of runs that stand beside another one, see `small.distinct`, only the errors know."""
    if any(not np.array_equal(its.rows, next(iter(runs.values())).rows) for its in runs.values()):
        raise Refused("other_car", "the runs do not belong to one structure")
    if len({its.made_up for its in runs.values()}) > 1:
        raise Refused(
            "mixed",
            "some of these crashes were computed and some made up by a formula; nobody could tell what the page then says",
        )
    errors = score.errors(car, runs, checks)
    kept = distinct(list(runs.values()))
    runs = {name: its for name, its in runs.items() if any(its is other for other in kept)}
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
        gone={f"{name}/{key}": values for name, its in runs.items() for key, values in _gone(seen, its).items()},
        runs=[_about(name, its, made, knots[way.rows[name]], way) for name, its in runs.items()],
        errors=errors,
    )


def again(car: Structure, its: Library, nodes: np.ndarray) -> dict[str, Digest]:
    """The runs of a library as digests of these nodes, sorted rows of `Structure.nodes`, as near to the engine as `off_m` says."""
    made = patches.Patches(its.rows, its.rest, its.count, its.knots, its.weight)
    rows, vertex = np.unique(drawn(car).node[made.rows], return_index=True)
    if len(missing := np.setdiff1d(nodes, rows)):
        raise Refused("not_drawn", f"the library has nothing for {len(missing)} of these nodes")
    vertex = vertex[np.searchsorted(rows, nodes)]
    order = np.argsort(vertex)
    back = np.argsort(order)
    found = {}
    for run in its.runs:
        own = {key.split("/")[1]: values for key, values in its.tables.items() if key.split("/")[0] == run["name"]}
        t, way, cabin = own.pop("t"), own.pop("way"), own.pop("cabin")
        moved = made.ways(its.moves[run["name"]], vertex[order])[:, back]
        found[run["name"]] = Digest(
            rows=nodes.astype(np.int32),
            t=t.astype(np.float64),
            way=way.astype(np.float64),
            cabin=np.concatenate([cabin, np.tile([[[0.0, 0.0, 0.0, 1.0]]], (len(t), 1, 1))], 1),
            move=Course.way(moved[..., :3], 0.0),
            strain=np.rint(255 * np.clip(moved[..., 3], 0, 1)).astype(np.uint8),
            curves=own,
            stop=run["stop"],
            setting=Setting(**{field.name: run[field.name] for field in fields(Setting)}),
            engine=run["engine"],
            terms=run["terms"],
        )
    return found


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


def _gone(seen: Drawn, its: Digest) -> dict[str, np.ndarray]:
    way = np.full(
        max(seen.shell.max(), its.gone["face"].max(initial=0)) + 2, np.inf
    )  # the last one is that of the sides of solids
    way[its.gone["face"]] = its.gone["way"]
    faces = np.flatnonzero(np.isfinite(way[seen.shell]))
    faces = faces[np.argsort(way[seen.shell[faces]], kind="stable")]
    return {"face": faces.astype(np.int32), "way": way[seen.shell[faces]].astype(np.float32)}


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
