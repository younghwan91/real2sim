"""Files as the engine writes them, of a mesh of one square and one triangle; a tube that folds; a wheel.

The name is used nowhere else: several areas have a `conftest`, and only one can be imported by that name.
"""

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from real2sim.engines.courant import foams, native
from real2sim.engines.courant.cards import Card
from real2sim.engines.courant.obstacle import NUMBER

PLACES = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [20, 0, 0]], np.float32)  # mm
NODE_IDS, SHELL_IDS = [30, 10, 20, 40, 50], [7, 5]  # not in order: the engine's order is its own
CORNERS = [[0, 1, 2, 3], [1, 4, 2, 2]]


def _text(words: list[str], width: int) -> bytes:
    return b"".join(word.encode().ljust(width, b"\0") for word in words)


def picture(path: Path, time: float, x: np.ndarray, strain: list[float], lives: list[int]) -> None:
    """`<run>A001`: a header, places, elements, names, and values on nodes and elements."""

    def ints(*values: int) -> bytes:
        return np.array(values, ">i4").tobytes()

    def floats(values: np.ndarray | list[float]) -> bytes:
        return np.asarray(values, ">f4").tobytes()

    nodes, shells = len(x), len(CORNERS)
    path.write_bytes(
        ints(0x542C) + floats([time]) + _text(["Time", "title", ""], 81) + ints(0, 1, 0, 0, 0, 0, 0, 0, 0, 0)
        + ints(nodes, shells, 1, 0, 1, 0, 0, 0) + floats(x) + ints(*np.ravel(CORNERS)) + bytes(lives) + ints(shells)
        + _text(["1:plate"], 50) + np.zeros((nodes, 3), ">u2").tobytes() + _text(["Plastic Strain"], 81) + floats(strain)
        + ints(*NODE_IDS) + ints(*SHELL_IDS)
    )  # fmt: skip


def histories(path: Path, times: np.ndarray, whole: np.ndarray, wall: np.ndarray) -> None:
    """`<run>T01`: records with their length around them; one group of one wall, whose values are `wall` (M, 6)."""

    def record(body: bytes) -> bytes:
        size = len(body).to_bytes(4, "big")
        return size + body + size

    def ints(*values: int) -> bytes:
        return np.array(values, ">i4").tobytes()

    title = b"the wall".ljust(100)
    head = [
        ints(4021) + b"title".ljust(80), b"date".ljust(80), ints(1), ints(1), ints(1),
        ints(0, 0, 0, 0, 1, whole.shape[1]), ints(*range(whole.shape[1])),
        ints(80, 0, 0, 1, wall.shape[1]) + title, ints(NUMBER) + b"wall".ljust(100), ints(*range(wall.shape[1])),
    ]  # fmt: skip
    rows = [
        np.asarray(row, ">f4").tobytes() for t, all_, one in zip(times, whole, wall, strict=True) for row in ([t], all_, one)
    ]  # fmt: skip
    path.write_bytes(b"".join(map(record, head + rows)))


# --- a deck -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Tube:
    """A square tube that drives ahead of a heavy block: mm, N/mm^2. It does not harden."""

    width: float = 60.0
    sheet: float = 1.5
    length: float = 300.0
    strength: float = 300.0
    around: int = 12  # elements along each side of the square
    edge: float = 5.0  # of an element along the tube
    dent: float = 0.5  # so far two sides are pressed in and two out, where the first fold shall begin
    at: float = 20.0  # behind the front
    step: float = 5e-7  # s, DT2MS: at which the deck wants to be held

    @property
    def mean_force(self) -> float:
        """N, of folds that do not stretch: Abramowicz and Wierzbicki 1989."""
        return 13.06 * self.strength * self.sheet ** (5 / 3) * self.width ** (1 / 3)


MASS = 0.1  # t, of the block


def tube(folder: Path, its: Tube = Tube()) -> Path:
    """The zip of its deck, in the cards that the makers of a car use: tonne, mm, s."""
    around, width = its.around, its.width
    side, none, full = np.linspace(0, width, around + 1), np.zeros(around), np.full(around, width)
    ring = np.concatenate([
        np.c_[none, side[:-1], none], np.c_[none, full, side[:-1]], np.c_[none, side[:0:-1], full], np.c_[none, none, side[:0:-1]],
    ]) + [0, -width / 2, 200.0]  # fmt: skip
    rings, n = round(its.length / its.edge), 4 * around
    places = np.concatenate([ring - [its.edge * k, 0, 0] for k in range(rings + 1)])
    middle = places - [0, 0, 200.0 + width / 2]
    dent = its.dent * np.exp(-(((places[:, 0] + its.at) / (its.at / 2)) ** 2))
    up, beside = np.abs(middle[:, 2]) > width / 2 - 1e-6, np.abs(middle[:, 1]) > width / 2 - 1e-6
    places[up & ~beside, 2] += (np.sign(middle[:, 2]) * dent)[up & ~beside]
    places[beside & ~up, 1] -= (np.sign(middle[:, 1]) * dent)[beside & ~up]
    k, i = np.meshgrid(np.arange(rings), np.arange(n), indexing="ij")
    after = (i + 1) % n
    shells = np.stack([k * n + i, k * n + after, (k + 1) * n + after, (k + 1) * n + i], -1).reshape(-1, 4)
    block, solids = _block(places[-n:], len(places), its)
    nodes = np.concatenate([places, block])
    text = (
        "*KEYWORD\n*TITLE\nA TUBE\n" + _part(1, "tube") + f"*SECTION_SHELL\n{1:10d}{2:10d}{'':10}{3:10d}\n" + f"{its.sheet:10.4f}" * 4
        + f"\n*MAT_PIECEWISE_LINEAR_PLASTICITY\n{1:10d}{7.89e-9:10.3e}{2.0e5:10.3e}{0.3:10.4f}{its.strength:10.2f}{0.0:10.1f}\n\n\n\n"
        + _part(2, "mass") + f"*SECTION_SOLID\n{2:10d}{1:10d}\n"
        + f"*MAT_RIGID\n{2:10d}{MASS / (width**2 * 2 * its.edge):10.3e}{2.0e5:10.3e}{0.3:10.4f}\n\n\n"
        + f"*SET_PART_LIST_TITLE\nall\n{11:10d}\n{1:10d}{2:10d}\n*INITIAL_VELOCITY_GENERATION\n{11:10d}{1:10d}{'0.000':>10}{'&VEL_1':>10}\n"
        + f"{0.0:10.1f}" * 3 + "\n*NODE\n"
        + "".join(f"{row:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for row, (x, y, z) in enumerate(nodes.tolist(), 1))
        + "*ELEMENT_SHELL\n" + "".join(_element(row, 1, corners) for row, corners in enumerate(shells, 1))
        + "*ELEMENT_SOLID\n" + "".join(_element(row, 2, corners) for row, corners in enumerate(solids, len(shells) + 1)) + "*END\n"
    )  # fmt: skip
    around_it = (
        "*KEYWORD\n*PARAMETER\nR VEL_1     10000.00\n*INCLUDE\ntube.key\n"
        + f"*CONTROL_TIMESTEP\n{'':40}{-its.step:10.2e}\n*CONTROL_HOURGLASS\n{4:10d}{0.02:10.2f}\n"
        + f"*CONTACT_AUTOMATIC_SINGLE_SURFACE\n{11:10d}{0:10d}{2:10d}\n{0.2:10.2f}{0.1:10.2f}{1e-3:10.4f}\n\n{1:10d}\n*END\n"
    )
    with zipfile.ZipFile(folder / "tube.zip", "w") as packed:
        packed.writestr("tube/tube.key", text)
        packed.writestr("tube/combine.key", around_it)
    return folder / "tube.zip"


def _block(front: np.ndarray, first: int, its: Tube) -> tuple[np.ndarray, np.ndarray]:
    """Two layers of cubes behind the last ring of the tube, whose nodes they share. The other nodes, and the cubes as rows of all nodes."""
    side = np.linspace(-its.width / 2, its.width / 2, its.around + 1)
    behind = front[0, 0] - its.edge * np.arange(3)
    x, y, z = np.meshgrid(behind, side, side + 200.0 + its.width / 2, indexing="ij")
    places = np.stack([x, y, z], -1).reshape(-1, 3)
    shared = np.linalg.norm(places[:, None] - front[None], axis=2)
    row = np.where(shared.min(1) < 1e-3, first - len(front) + shared.argmin(1), -1)
    row[row < 0] = first + np.arange((row < 0).sum())
    grid = row.reshape(x.shape)
    corners = [grid[1:, :-1, :-1], grid[:-1, :-1, :-1], grid[:-1, 1:, :-1], grid[1:, 1:, :-1]]
    corners += [grid[1:, :-1, 1:], grid[:-1, :-1, 1:], grid[:-1, 1:, 1:], grid[1:, 1:, 1:]]
    return places[row >= first], np.stack(corners, -1).reshape(-1, 8)


def _part(number: int, name: str) -> str:
    return f"*PART\n{name}\n{number:10d}{number:10d}{number:10d}\n"


def _element(number: int, part: int, corners: np.ndarray) -> str:
    return f"{number:8d}{part:8d}" + "".join(f"{node + 1:8d}" for node in corners) + "\n"


# --- two sheets -------------------------------------------------------------------------------------


def facing(apart: float, speed: float) -> str:
    """The engine's cards for two square sheets of steel, 2 mm thick, whose middles are `apart` mm from each other. One comes at `speed`, mm/s."""
    along = np.linspace(0, 120, 11)
    y, z = (g.ravel() for g in np.meshgrid(along, along, indexing="ij"))
    rows = np.arange(1, 122).reshape(11, 11)
    corners = np.stack([rows[:-1, :-1], rows[1:, :-1], rows[1:, 1:], rows[:-1, 1:]], -1).reshape(-1, 4)
    text = native.elastic(1, "steel", 7.89e-9, 2e5, 0.3)
    for number, x, beside in ((1, 0.0, 0.0), (2, -apart, 3.0)):  # not node on node
        first = 1000 * number
        text += native.nodes(first + rows.ravel(), np.c_[np.full(121, x), y + beside, z + beside])
        text += native.part(number, "sheet", number, 1) + native.sheet(number, "sheet", 2.0, 0, 4, 0.04, 1.0)
        text += native.shells(number, np.c_[first + np.arange(1, 101), first + corners].tolist())
    text += native.node_group(1, "comes", 2000 + rows.ravel()) + native.start(1, "comes", 1, speed, 0.0)
    return text + native.itself(3, "both", [1, 2], native.Friction(0.2, 0.1, 1e-3))


def edge_on(speed: float) -> str:
    """A stiff sheet that is pushed at `speed`, mm/s, edge on into another in the same plane, whose far side is held."""
    x, y, corners = [], [], []
    for number, (begin, beside, along, across) in enumerate(((-203.0, 3.0, 20, 10), (0.0, 0.0, 10, 11))):
        rows = np.arange((along + 1) * (across + 1)).reshape(along + 1, across + 1) + len(x)
        gx, gy = np.meshgrid(begin + 10.0 * np.arange(along + 1), beside + 10.0 * np.arange(across + 1), indexing="ij")
        x, y = [*x, *gx.ravel()], [*y, *gy.ravel()]
        corners.append(1 + np.stack([rows[:-1, :-1], rows[1:, :-1], rows[1:, 1:], rows[:-1, 1:]], -1).reshape(-1, 4))
    x, ids = np.array(x), 1 + np.arange(len(x))
    text = native.nodes(ids, np.c_[x, y, np.zeros(len(x))]) + native.elastic(1, "steel", 7.89e-9, 2e5, 0.3)
    for number, (its, thick) in enumerate(zip(corners, (0.7, 2.0)), 1):
        text += native.part(number, "sheet", number, 1) + native.sheet(number, "sheet", thick, 0, 4, 0.04, 1.0)
        text += native.shells(number, np.c_[10_000 * number + np.arange(len(its)), its].tolist())
    text += native.node_group(1, "held", ids[x > 99]) + native.fixed(1, "held", 1)
    text += native.node_group(2, "comes", ids[x < -1]) + native.start(2, "comes", 2, speed, 0.0)
    text += native.node_group(3, "its last rows", ids[(x < -1) & (x > -8)])
    text += native.curve(3, "speed", [(0, speed), (1, speed)]) + native.driven(3, "pushed", 3, "X", 3, 1.0)
    return text + native.itself(7, "both", [1, 2], native.Friction(0.2, 0.1, 1e-3))


# --- foam -------------------------------------------------------------------------------------------

HIGH = 80.0  # mm
# Soft for a while, and then as hard as metal: strain and N/mm^2
FOAM = [(0, 0), (0.1, 3), (0.4, 100), (0.6, 300), (0.8, 600), (0.9, 4000), (1.0, 40_000)]


def pressed(seed: int, speed: float) -> str:
    """The engine's cards for an uneven block of 64 solids of foam that is pressed flat along x at `speed`, mm/s, and aside with half of that.
    Beside it lies a plate of steel, whose small elements keep the step as short as that of a car."""
    side = np.linspace(0, HIGH, 5)
    x = np.stack(np.meshgrid(side, side, side, indexing="ij"), -1)
    x[1:-1] += np.random.default_rng(seed).uniform(-7, 7, x[1:-1].shape)
    k = 1 + np.arange(125).reshape(5, 5, 5)
    bottom = [k[:-1, :-1], k[1:, :-1], k[1:, 1:], k[:-1, 1:]]
    solids = np.stack([*(c[..., :-1].ravel() for c in bottom), *(c[..., 1:].ravel() for c in bottom)], 1)
    solids = np.c_[1 + np.arange(64), np.full(64, 9), solids]
    foam = f"{900:10d}{8e-10:10.3e}{20.0:10.1f}{33:10d}{15.0:10.1f}"
    deck = [
        Card("*SECTION_SOLID", [f"{90:10d}{2:10d}"]),
        Card("*MAT_LOW_DENSITY_FOAM", [foam, f"{'':50}{20000.0:10.1f}"]),
    ]
    text = native.nodes(k.ravel(), x.reshape(-1, 3)) + native.curve(33, "foam", FOAM)
    text += foams.cards(foams.of({9: ("foam", 90, 900)}, deck, solids), deck, solids)
    text += native.node_group(1, "held", k[-1].ravel()) + native.fixed(1, "held", 1)
    text += native.node_group(2, "pressed", k[0].ravel())
    for number, (way, share) in enumerate((("X", 1.0), ("Y", 0.5)), 3):
        text += native.curve(number, way, [(0, share * speed), (1, share * speed)])
        text += native.driven(number, way, 2, way, number, 1.0)
    text += native.nodes([201, 202, 203, 204], [[200, 0, 0], [205, 0, 0], [205, 5, 0], [200, 5, 0]])
    text += native.elastic(2, "steel", 7.89e-9, 2e5, 0.3) + native.part(2, "plate", 2, 2)
    return text + native.sheet(2, "plate", 1.0, 0, 1, 0.0, 1.0) + native.shells(2, [[100, 201, 202, 203, 204]])


# --- a wheel ----------------------------------------------------------------------------------------

RADIUS, HUB, BROAD, PIECES = 300.0, 200.0, 180.0, 72  # mm, mm, mm, elements around


def rim(speed: float, warped: float, form: int, hold: float) -> str:
    """The engine's cards for a ring of steel with two flanges that drives along x at `speed`, mm/s, and turns as if it rolled. Its nodes stand
    up to about `warped` mm beside their places, square to the sheet, and its hub, the inner edges of the flanges, is rigid."""
    around = 2 * np.pi * np.arange(PIECES) / PIECES
    flange, half = np.linspace(HUB, RADIUS, 5), BROAD / 2
    profile = [(r, -half) for r in flange] + [(RADIUS, y) for y in np.linspace(-half, half, 7)[1:]] + [(r, half) for r in flange[-2::-1]]  # fmt: skip
    outward = [(0, -1)] * 4 + [(1, 0)] * 8 + [(0, 1)] * 3
    out = (
        warped
        * np.random.default_rng(1).standard_normal((len(profile), PIECES))
        * (np.arange(len(profile)) % 14 > 0)[:, None]
    )
    places = []
    for (r, y), (up, beside), row in zip(profile, outward, out, strict=True):
        r, y = r + up * row, y + beside * row
        places.append(np.stack([r * np.cos(around), y * np.ones(PIECES), RADIUS + r * np.sin(around)], 1))
    k, i = (g.ravel() for g in np.meshgrid(np.arange(len(profile) - 1), np.arange(PIECES), indexing="ij"))
    after, number = (i + 1) % PIECES, np.arange(1, len(profile) * PIECES + 1)
    shells = 1 + np.stack([k * PIECES + i, k * PIECES + after, (k + 1) * PIECES + after, (k + 1) * PIECES + i], 1)
    hub, main = np.r_[number[:PIECES], number[-PIECES:]], number[-1] + 1
    text = native.nodes([*number, main], [*np.concatenate(places), [0, 0, RADIUS]]) + native.part(1, "rim", 1, 1)
    text += native.sheet(1, "rim", 2.5, 0, form, hold, 1.0) + native.elastic(1, "steel", 7.89e-9, 2e5, 0.3)
    text += native.shells(1, np.c_[np.arange(1, len(shells) + 1), shells].tolist())
    text += (
        native.node_group(1, "hub", hub)
        + native.rigid_body(1, "hub", main, 1)
        + native.frame(1, "axle", [0, 0, RADIUS])
    )
    return (
        text
        + native.node_group(2, "all of it", [*number, main])
        + native.start(1, "rolls", 2, speed, speed / RADIUS, 1)
    )
