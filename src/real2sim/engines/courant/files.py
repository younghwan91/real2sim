"""What the engine writes: pictures of the whole mesh (`<run>A001`, ...) and histories (`<run>T01`), both big-endian."""

from __future__ import annotations

import gzip
import io
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

MAGIC = 0x542C  # of the pictures' tenth and only living format
NO_NUMBER = 0.5  # what the engine writes in the place of a value that is none, while it goes on


@dataclass
class Picture:
    """The mesh at one time, in the deck's units. The rows are the engine's own; `*_id` holds the numbers of the deck."""

    time: float
    x: np.ndarray  # (N, 3) float32
    node_id: np.ndarray  # (N,)
    corners: np.ndarray  # (F, 4) rows of `x`; a triangle repeats its last one
    shell_id: np.ndarray  # (F,)
    gone: np.ndarray  # (F,) bool
    on_nodes: dict[str, np.ndarray] = field(default_factory=dict)  # (N,) and, of vectors, (N, 3)
    on_shells: dict[str, np.ndarray] = field(default_factory=dict)  # (F,)


def read_picture(path: Path) -> Picture:
    packed = path.read_bytes()
    file = io.BytesIO(gzip.decompress(packed) if packed[:2] == b"\x1f\x8b" else packed)

    def take(kind: str, *shape: int) -> np.ndarray:
        count = int(np.prod(shape, dtype=np.int64))
        return np.frombuffer(file.read(count * np.dtype(kind).itemsize), kind, count).reshape(shape)

    def names(count: int) -> list[str]:
        return [bytes(text).split(b"\0")[0].decode("ascii", "replace").strip() for text in take("u1", count, 81)]

    if take(">i4", 1)[0] != MAGIC:
        raise ValueError(f"{path.name} is no picture of this engine")
    time = float(take(">f4", 1)[0])
    names(3)
    masses, numbered = take(">i4", 10)[:2]
    nodes, shells, parts, nodal, elemental, vectors, tensors, skews = map(int, take(">i4", 8))
    take(">u2", skews, 6)
    x = take(">f4", nodes, 3)
    corners, gone = take(">i4", shells, 4), take("u1", shells) == 0
    take(">i4", parts), take("u1", parts, 50), take(">u2", nodes, 3)  # the parts' ends and names, the normals
    called = names(nodal + elemental)
    on_nodes = {name: take(">f4", nodes) for name in called[:nodal]}
    on_shells = {name: take(">f4", shells) for name in called[nodal:]}
    on_nodes |= {name: take(">f4", nodes, 3) for name in names(vectors)}
    names(tensors), take(">f4", tensors, shells, 3)
    if masses:
        take(">f4", shells), take(">f4", nodes)
    if not numbered:
        raise ValueError(f"{path.name} does not say which node is which")
    return Picture(time, x, take(">i4", nodes), corners, take(">i4", shells), gone, on_nodes, on_shells)


# What the engine writes of the whole model at every sample, in its order
GLOBAL = (
    "internal", "kinetic", "momentum_x", "momentum_y", "momentum_z", "mass", "step", "rotation", "external", "springs",
    "contact", "hourglass", "contact_elastic", "contact_friction", "contact_damping", "plastic", "added_mass",
    "added_mass_percent", "mass_in", "mass_out", "energy_in", "energy_out", "total",
)  # fmt: skip


@dataclass
class Histories:
    """Values over time, in the deck's units."""

    time: np.ndarray  # (M,)
    whole: dict[str, np.ndarray]  # by a name of `GLOBAL`, (M,)
    things: dict[tuple[str, int], np.ndarray]  # title of a group, number of a thing in it -> (M, values)
    lost: bool = False  # the engine wrote more samples, but without numbers

    @property
    def until(self) -> float:
        """s: what the engine wrote of later moments holds no numbers, in its pictures either."""
        return float(self.time[-1]) if self.lost else np.inf


def read_histories(*paths: Path) -> Histories:
    """Of one run of the engine, or of several that went on from each other: each one's until the next begins."""
    parts = [_read_histories(path) for path in paths]
    kept = [part.time < after.time[0] for part, after in pairwise(parts)] + [np.ones(len(parts[-1].time), bool)]

    def joined(column: Callable[[Histories], np.ndarray]) -> np.ndarray:
        return np.concatenate([column(part)[rows] for part, rows in zip(parts, kept)])

    return Histories(
        joined(lambda part: part.time),
        {name: joined(lambda part, name=name: part.whole[name]) for name in parts[0].whole},
        {thing: joined(lambda part, thing=thing: part.things[thing]) for thing in parts[0].things},
        parts[-1].lost,
    )


def _read_histories(path: Path) -> Histories:
    """The records have their length before and after them; the first ones say what the many later ones hold."""
    raw = memoryview(path.read_bytes())
    records, at = [], 0
    while at + 4 <= len(raw):
        size = int.from_bytes(raw[at : at + 4], "big")
        if at + size + 8 > len(raw):
            break  # the engine still wrote
        records.append(raw[at + 4 : at + 4 + size])
        at += size + 8
    rows = iter(records)

    def ints(record: memoryview, first: int = 0, count: int = -1) -> np.ndarray:
        return np.frombuffer(record, ">i4", count, first)

    code = int(ints(next(rows), 0, 1)[0])
    title = 100 if code >= 4021 else 80 if code >= 3041 else 40
    next(rows)
    if code > 3050:
        next(rows), next(rows), next(rows)
    parts, materials, sections, subsets, groups, whole = map(int, ints(next(rows)))
    if whole:
        next(rows)
    of_parts = of_subsets = 0
    for _ in range(parts):
        count = int(ints(next(rows))[-1])
        of_parts += count
        if count:
            next(rows)
    for _ in range(materials + sections):
        next(rows)
    for _ in range(subsets):
        counts = ints(next(rows), 8, 3)
        of_subsets += int(counts[2])
        for count in counts:
            if count:
                next(rows)
    layout = []  # title, numbers of its things, values of each
    for _ in range(groups):
        head = next(rows)
        things, values = map(int, ints(head, 12, 2))
        name = bytes(head[20 : 20 + title]).decode("ascii", "replace").strip(" \0")
        numbers = [int(ints(next(rows), 0, 1)[0]) for _ in range(things)]
        if values:
            next(rows)
        layout.append((name, numbers, values))
    samples = list(rows)
    each = 1 + bool(whole) + bool(of_parts) + bool(of_subsets) + groups
    many = len(samples) // each

    def column(k: int) -> np.ndarray:
        return np.frombuffer(b"".join(samples[k : many * each : each]), ">f4").reshape(many, -1).astype(np.float64)

    first = 1 + bool(whole) + bool(of_parts) + bool(of_subsets)
    made = {}
    for k, (name, numbers, values) in enumerate(layout):
        table = column(first + k).reshape(many, len(numbers), values)
        made |= {(name, number): table[:, i] for i, number in enumerate(numbers)}
    of_all = column(1)
    whole = dict(zip(GLOBAL, of_all.T))
    lost = np.isinf(of_all).any(1) | (whole["internal"] == NO_NUMBER) & (whole["kinetic"] == NO_NUMBER)
    sound = int(np.argmax(np.r_[lost, True]))
    return Histories(
        column(0)[:sound, 0],
        {name: values[:sound] for name, values in whole.items()},
        {thing: values[:sound] for thing, values in made.items()},
        sound < many,
    )
