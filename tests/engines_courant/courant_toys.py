"""Files as the engine writes them, of a mesh of one square and one triangle.

The name is used nowhere else: several areas have a `conftest`, and only one can be imported by that name.
"""

import zipfile
from pathlib import Path

import numpy as np

from real2sim.engines.courant import native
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

WIDTH, SHEET, LENGTH, STRENGTH = 60.0, 1.5, 300.0, 300.0  # mm, mm, mm, N/mm^2: a square tube that does not harden
MASS, EDGE, AROUND = 0.1, 5.0, 12  # t on its rear end; mm of an element; elements along each side of the square


def tube(folder: Path) -> Path:
    """The zip of a square tube that drives ahead of a heavy block, in the cards that the makers of a car use: tonne, mm, s."""
    side = np.linspace(0, WIDTH, AROUND + 1)
    ring = np.concatenate([
        np.c_[np.zeros(AROUND), side[:-1], np.zeros(AROUND)], np.c_[np.zeros(AROUND), np.full(AROUND, WIDTH), side[:-1]],
        np.c_[np.zeros(AROUND), side[:0:-1], np.full(AROUND, WIDTH)], np.c_[np.zeros(AROUND), np.zeros(AROUND), side[:0:-1]],
    ]) + [0, -WIDTH / 2, 200.0]  # fmt: skip
    rings = round(LENGTH / EDGE)
    places = np.concatenate([ring - [EDGE * k, 0, 0] for k in range(rings + 1)])
    middle = places - [0, 0, 200.0 + WIDTH / 2]
    dent = 0.5 * np.exp(-(((places[:, 0] + 20.0) / 10.0) ** 2))  # two sides begin to fold inwards and two outwards
    up, beside = np.abs(middle[:, 2]) > WIDTH / 2 - 1e-6, np.abs(middle[:, 1]) > WIDTH / 2 - 1e-6
    places[up & ~beside, 2] += (np.sign(middle[:, 2]) * dent)[up & ~beside]
    places[beside & ~up, 1] -= (np.sign(middle[:, 1]) * dent)[beside & ~up]
    k, i = np.meshgrid(np.arange(rings), np.arange(4 * AROUND), indexing="ij")
    after = (i + 1) % (4 * AROUND)
    n = 4 * AROUND
    shells = np.stack([k * n + i, k * n + after, (k + 1) * n + after, (k + 1) * n + i], -1).reshape(-1, 4)
    block, solids = _block(places[-n:], len(places))
    nodes = np.concatenate([places, block])
    text = (
        "*KEYWORD\n*TITLE\nA TUBE\n" + _part(1, "tube") + f"*SECTION_SHELL\n{1:10d}{2:10d}{'':10}{3:10d}\n" + f"{SHEET:10.4f}" * 4
        + f"\n*MAT_PIECEWISE_LINEAR_PLASTICITY\n{1:10d}{7.89e-9:10.3e}{2.0e5:10.3e}{0.3:10.4f}{STRENGTH:10.2f}{0.0:10.1f}\n\n\n\n"
        + _part(2, "mass") + f"*SECTION_SOLID\n{2:10d}{1:10d}\n"
        + f"*MAT_RIGID\n{2:10d}{MASS / (WIDTH**2 * 2 * EDGE):10.3e}{2.0e5:10.3e}{0.3:10.4f}\n\n\n"
        + f"*SET_PART_LIST_TITLE\nall\n{11:10d}\n{1:10d}{2:10d}\n*INITIAL_VELOCITY_GENERATION\n{11:10d}{1:10d}{'0.000':>10}{'&VEL_1':>10}\n"
        + f"{0.0:10.1f}" * 3 + "\n*NODE\n"
        + "".join(f"{row:8d}{x:16.6f}{y:16.6f}{z:16.6f}\n" for row, (x, y, z) in enumerate(nodes.tolist(), 1))
        + "*ELEMENT_SHELL\n" + "".join(_element(row, 1, corners) for row, corners in enumerate(shells, 1))
        + "*ELEMENT_SOLID\n" + "".join(_element(row, 2, corners) for row, corners in enumerate(solids, len(shells) + 1)) + "*END\n"
    )  # fmt: skip
    around = (
        "*KEYWORD\n*PARAMETER\nR VEL_1     10000.00\n*INCLUDE\ntube.key\n"
        + f"*CONTROL_TIMESTEP\n{'':40}{-5e-7:10.2e}\n*CONTROL_HOURGLASS\n{4:10d}{0.02:10.2f}\n"
        + f"*CONTACT_AUTOMATIC_SINGLE_SURFACE\n{11:10d}{0:10d}{2:10d}\n{0.2:10.2f}{0.2:10.2f}\n\n*END\n"
    )
    with zipfile.ZipFile(folder / "tube.zip", "w") as packed:
        packed.writestr("tube/tube.key", text)
        packed.writestr("tube/combine.key", around)
    return folder / "tube.zip"


def _block(front: np.ndarray, first: int) -> tuple[np.ndarray, np.ndarray]:
    """Two layers of cubes behind the last ring of the tube, whose nodes they share. The other nodes, and the cubes as rows of all nodes."""
    side = np.linspace(-WIDTH / 2, WIDTH / 2, AROUND + 1)
    x, y, z = np.meshgrid(front[0, 0] - EDGE * np.arange(3), side, side + 200.0 + WIDTH / 2, indexing="ij")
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
