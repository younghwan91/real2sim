"""A bag is folded as its makers do it: pressed into its box. Six walls close on the cloth and it crumples as it likes; its folds are those of
this run, not drawn by anybody."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..contract import Refused
from ..engines.courant import solve
from ..engines.courant.deck import RUN
from ..engines.courant.files import Picture, read_picture
from .bag import Sewn
from .cards import BLANK, Deck, reals, whole
from .numbers import Numbers

SECONDS = 0.080
REST = 0.012  # s for the cloth to come to rest between the closed walls
STEP = 4e-6  # s
PATIENCE = 1200.0  # s of real time
LATE = (0.0, 0.0, 0.15)


def deck(bag: Sewn, numbers: Numbers, late: Sequence[float] = LATE) -> str:
    """Corner k of the bag is node k + 1. `late`: for the walls along x, y and z the share of the time after which they begin to close."""
    d = Deck("press")
    ids = d.nodes(bag.x)
    law, prop = fabric(d, numbers)
    part = d.part("bag", prop, law, ids[bag.faces])
    everything, surface = d.node_group("bag", ids), d.surface("bag", [part])
    free = d.node_group("free", ids[np.setdiff1d(np.arange(len(ids)), bag.mouth)])
    d.add("/BCS", "mouth", f"{'':>3}{'101':>3}{'':>1}{'111':>3}" + whole(0, d.node_group("mouth", ids[bag.mouth])))
    s = np.linspace(0, 1, 41)
    clock = np.r_[s * SECONDS, 9.0]
    for y in np.unique(np.round(bag.x[bag.mouth, 1], 6)) if bag.neck < 1 else ():
        row = bag.mouth[np.abs(bag.x[bag.mouth, 1] - y) < 1e-5]
        d.push(
            "IMPDISP",
            "mouth",
            "Y",
            d.curve("mouth", clock, np.r_[_ease(s), 1] * (bag.neck - 1) * y),
            d.node_group("mouth", ids[row]),
        )
    low, high = bag.x.min(0) - 0.004, bag.x.max(0) + 0.004
    for axis, (left, right) in enumerate(bag.box):
        for begin, end, side in ((low[axis], left, 1.0), (high[axis], right, -1.0)):
            normal = side * np.eye(3)[axis]
            way = np.r_[_ease(np.clip((s - late[axis]) / (1 - late[axis]), 0, 1)), 1] * (end - begin)
            d.wall("xyz"[axis] + " wall", np.eye(3)[axis] * begin, normal, d.curve("wall", clock, way), free)
    d.add(
        "/INTER/TYPE7", "cloth on cloth", whole(everything, surface, 4, 0, 1) + BLANK + whole(0, 0, 0, 0),
        reals(1, 0.001, 0) + " " * 20 + whole(0, 0), reals(1e2, 0, 0.4, 0) + whole(0, 0), reals(0.5, 0.15, 0.0008, 0, 1e30),
        " " * 30 + whole(6) + reals(0.05, 1, 0), whole(0, 0) + reals(0) + whole(2, 0, 0) + reals(0) + whole(0),
    )  # fmt: skip
    d.add("/DAMP", "air", reals(60, 0) + whole(everything, 0) + reals(0, 1e30))
    return d.write()


def fold(bag: Sewn, numbers: Numbers, folder: Path, ranks: int, late: Sequence[float] = LATE) -> np.ndarray:
    """(V, 3) m, the corners of the bag as it comes out of the press, in its own frame. Takes the engine about a minute."""
    folder.mkdir(parents=True)
    (folder / f"{RUN}_0000.rad").write_text(deck(bag, numbers, late))
    solve.start(folder, ranks)
    end = SECONDS + REST
    solve.orders(folder, 1, end, 0.0, end / 2, 1e-3, STEP)
    said = solve.go(folder, 1, ranks, PATIENCE)
    last = read_picture(max(folder.glob(f"{RUN}A[0-9][0-9][0-9]")))
    if last.time < 0.99 * end:
        raise Refused(
            "not_folded", f"the press stopped after {1e3 * last.time:.0f} of {1e3 * end:.0f} ms. {said[-600:]}"
        )
    return corners(last, len(bag.x)).astype(float)


def corners(picture: Picture, count: int) -> np.ndarray:
    """(count, 3) nodes 1 to `count` in their order. The engine keeps nodes of its own among them, which have no number."""
    row = np.full(picture.node_id.max() + 1, -1)
    known = picture.node_id > 0
    row[picture.node_id[known]] = np.flatnonzero(known)
    return picture.x[row[1 : count + 1]]


def fabric(d: Deck, n: Numbers) -> tuple[int, int]:
    """Law and section of the cloth."""
    law = d.add(
        "/MAT/LAW19", "nylon", reals(n.cloth_kg_m3), reals(n.cloth_young, n.cloth_young, 0.2), reals(*[n.cloth_shear] * 3),
        reals(n.cloth_pressed, 0, 0, 1) + whole(0),
    )  # fmt: skip
    prop = d.add(
        "/PROP/TYPE9", "nylon", whole(0, 4, 0, 0) + " " * 20 + reals(0), reals(0, 0, 0, 0.05, 0.05),
        whole(1, 1) + reals(n.cloth_thick, 0) + whole(0, 0, 0), reals(1, 0, 0, 0) + BLANK + whole(0),
    )  # fmt: skip
    return law, prop


def _ease(s: np.ndarray) -> np.ndarray:
    return s * s * (3 - 2 * s)
