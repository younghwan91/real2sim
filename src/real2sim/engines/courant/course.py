"""From the engine's files to a `Course`: SI, in the world, with the rows of the structure and the clock of the first touch."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ...car.build import areas
from ...contract import Course, Refused, Structure, geom
from .files import Histories, Picture, read_picture
from .solve import pictures

MM, MJ = 1e-3, 1e-3  # the engine's units in m and J
ENERGIES = ("internal", "contact", "hourglass", "plastic", "external", "total")
AXES = "xyz"
CLASS = 1000  # channel class of a crash laboratory's recorder (SAE J211): what is faster than 1650 Hz goes before the samples are thinned
KEPT_HZ = 10_000
ROWS = "rows.npz"  # what `crumpling` made of the pictures of the runs before this one
READERS = 4  # pictures at a time, 25 MB each


def crumpling(
    folder: Path, structure: Structure, shell_ids: np.ndarray, to_world: np.ndarray, touch: float, until: float = np.inf
) -> dict:
    """The arrays of a course that come from the pictures. `shell_ids`: the engine's numbers of the structure's shells; `touch`, and `until`
    when a picture is one: s after the engine's start. Where a run went on from another one, the rows of that one come first."""
    files = pictures(folder)
    before = dict(np.load(folder / ROWS)) if (folder / ROWS).exists() else None
    if len(files) < (1 if before else 2):
        raise Refused("no_pictures", f"the engine wrote {len(files)} pictures of the mesh")
    first = read_picture(files[0])
    at, shell_at = _rows(first.node_id, structure.node_ids, "node"), _rows(first.shell_id, shell_ids, "shell")

    def places(picture: Picture) -> np.ndarray:
        return geom.transform(to_world, picture.x[at].astype(np.float64) * MM)

    x0 = before["x0"] if before else places(first).astype(np.float32)

    def row(file: Path) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        picture = read_picture(file)
        plastic = np.rint(255 * np.clip(picture.on_shells["Plastic Strain"][shell_at], 0, 1)).astype(np.uint8)
        return picture.time - touch, Course.way(places(picture), x0), plastic, picture.gone[shell_at]

    with ThreadPoolExecutor(READERS) as pool:
        seen = [its for its in pool.map(row, files) if its[0] <= until - touch]
    t, move, strain, gone = (np.stack(column) for column in zip(*seen))
    since = np.where(gone.any(0), t[gone.argmax(0)], np.inf)
    if before:  # the first picture of a run may show once more what the last one of the run before it did
        new = t > before["t"][-1] + 1e-6
        t, move, strain = (np.concatenate([before[name], rows[new]]) for name, rows in (("t", t), ("move", move), ("strain", strain)))  # fmt: skip
        since = np.minimum(before["gone"], since)
    return {"t": t, "x0": x0, "move": move, "strain": strain, "t_strain": t, "gone": since.astype(np.float32)}


def _rows(there: np.ndarray, wanted: np.ndarray, what: str) -> np.ndarray:
    """Where in the engine's order the wanted ones are."""
    order = np.argsort(there)
    at = np.minimum(np.searchsorted(there, wanted, sorter=order), len(there) - 1)
    rows = order[at]
    if missing := np.flatnonzero(there[rows] != wanted).tolist():
        raise Refused(
            "lost_on_the_way", f"the engine knows no {what} {wanted[missing[0]]}, and {len(missing)} are missing"
        )
    return rows


def signals(h: Histories, touch: float, taken_up: np.ndarray, sensors: dict[int, str]) -> dict[str, np.ndarray]:
    """Histories at `KEPT_HZ`. `taken_up`: (M, 3) N s by the obstacle. The engine writes what it and the sensors have taken up since the start:
    the slope between two samples is the mean force and acceleration in between."""
    thin = max(1, round(1 / KEPT_HZ / float(np.median(np.diff(h.time)))))
    clock, made = (h.time - touch)[::thin], {}
    push = _slope(h, taken_up)
    made |= {f"wall_force_{axis}": push[[0, k]] for k, axis in enumerate(AXES, 1)}
    for number, name in sensors.items():
        felt = _slope(h, MM * _of(h, number))
        made |= {f"accel:{name}:{axis}": felt[[0, k]] for k, axis in enumerate(AXES, 1)}
    for signal in made.values():
        signal[0] -= touch
    made = {name: signal[:, thin // 2 :: thin] for name, signal in made.items()}
    made |= {f"energy:{name}": np.stack([clock, MJ * h.whole[name][::thin]]) for name in ENERGIES}
    made["energy:kinetic"] = np.stack([clock, MJ * (h.whole["kinetic"] + h.whole["rotation"])[::thin]])
    made["added_mass"] = np.stack([clock, (h.whole["added_mass"] / (h.whole["mass"] - h.whole["added_mass"]))[::thin]])
    return {name: signal.astype(np.float32) for name, signal in made.items()}


def mass(h: Histories) -> float:
    """kg of the whole model, without what the steps' length made heavier."""
    return 1e3 * float(h.whole["mass"][0] - h.whole["added_mass"][0])


def balance(signals: dict[str, np.ndarray]) -> dict[str, float]:
    """By how much the engine's own sum of all energy was off, the largest shares of its parts, and what the steps' length made heavier."""
    total, begun = signals["energy:total"][1], signals["energy:total"][1, 0]
    contact, hourglass = (
        float(np.abs(signals[f"energy:{name}"][1]).max() / begun) for name in ("contact", "hourglass")
    )
    return {
        "energy_off": round(float(np.abs(total / begun - 1).max()), 5), "energy_contact": round(contact, 5),
        "energy_hourglass": round(hourglass, 5), "added_mass": round(float(signals["added_mass"][1].max()), 5),
    }  # fmt: skip


def made(h: Histories) -> tuple[float, float, float]:
    """The share of its energy that a run has got from nowhere, and between which two moments most of it, s after the engine's start. What is gone
    from motion and sheets went into contact and friction, and those only take, but for the little that their springs give back. The spring of a
    wall is in no book at all: what it held at the first touch comes back as up to 0.0106 on a tube that meets it with its whole front at once.

    Two of the engine's own books are too full. That of friction, which is not asked: a plate that lies still under pressure costs 3.3 J a
    millisecond, less with a smaller step; in 43 ms of a car it had 3.9 kJ too much and with half the step 3.1, while what was really lost stayed
    the same to 0.2 %. And that of hourglass shapes, which is asked: a folded rail that floats keeps its motion, and at 1.4 us the book fills by as
    much every millisecond. Beside what sheets absorb while they fold that is nothing: half the step left the book of a tube as it was."""
    level = _level(h)
    taken = level[0] - level
    fallen = np.maximum.accumulate(taken) - taken
    most = int(fallen.argmax())
    since = int(np.flatnonzero(fallen[: most + 1] <= 0.1 * fallen[most])[-1])
    until = since + int(np.argmax(fallen[since:] >= 0.9 * fallen[most]))
    return float(fallen[most] / level[0]), float(h.time[since]), float(h.time[until])


def brought_by_mass(h: Histories, since: float, until: float) -> float:
    """The share of its energy that came between two moments, s after the engine's start, as the motion of what the step's length made heavier."""
    first, last = np.searchsorted(h.time, [since, until])
    speed = np.linalg.norm([h.whole[f"momentum_{axis}"][last] for axis in AXES]) / h.whole["mass"][last]
    grown = h.whole["added_mass"][last] - h.whole["added_mass"][first]
    return float(grown * speed**2 / 2 / _level(h)[0])


def _level(h: Histories) -> np.ndarray:
    """What is in motion, sheets and hourglass shapes, less what came from outside."""
    held = sum(h.whole[name].astype(np.float64) for name in ("internal", "kinetic", "rotation", "hourglass"))
    return held - h.whole["external"]


def folded_most(rows: dict, structure: Structure, since: float, until: float) -> str:
    """The part whose sheets did most plastic work between two moments, s after the touch: where energy came up, it came up as that."""
    first = max(int(np.searchsorted(rows["t"], since, side="right")) - 1, 0)
    last = min(int(np.searchsorted(rows["t"], until)), len(rows["t"]) - 1)
    strained = rows["strain"][last].astype(float) - rows["strain"][first]
    hard = np.array([(its.thickness_m or 0.0) * (its.yield_pa or 0.0) for its in structure.parts])[structure.shell_part]
    work = strained * hard * areas(structure.nodes[structure.shells])
    return structure.parts[int(np.bincount(structure.shell_part, work).argmax())].name


def _of(histories: Histories, number: int) -> np.ndarray:
    return next(values for (_, its), values in histories.things.items() if its == number)


def _slope(histories: Histories, taken: np.ndarray) -> np.ndarray:
    """(4, M-1): the middle of each interval, and the slope of three values in it, low-passed."""
    t = histories.time
    slope = np.diff(taken, axis=0) / np.diff(t)[:, None]
    return np.vstack([(t[1:] + t[:-1]) / 2, low_pass(slope, float(np.median(np.diff(t)))).T])


def low_pass(values: np.ndarray, step: float, channel: float = CLASS) -> np.ndarray:
    """(M, ...) through the filter of SAE J211, there and back, so that nothing comes later than it was."""
    w = np.tan(np.pi * channel * 2.0775 * step)
    a = w * w / (1 + np.sqrt(2) * w + w * w)
    b, c = -2 * (w * w - 1) * a / (w * w), (np.sqrt(2) * w - 1 - w * w) * a / (w * w)
    for _ in range(2):
        made = values.copy()  # the first two stay as they are
        for i in range(2, len(values)):
            made[i] = a * (values[i] + 2 * values[i - 1] + values[i - 2]) + b * made[i - 1] + c * made[i - 2]
        values = made[::-1]
    return values
