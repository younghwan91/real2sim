"""Files as the engine writes them, of a mesh of one square and one triangle.

The name is used nowhere else: several areas have a `conftest`, and only one can be imported by that name.
"""

from pathlib import Path

import numpy as np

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
        ints(80, 0, 0, 1, wall.shape[1]) + title, ints(1) + b"wall".ljust(100), ints(*range(wall.shape[1])),
    ]  # fmt: skip
    rows = [
        np.asarray(row, ">f4").tobytes() for t, all_, one in zip(times, whole, wall, strict=True) for row in ([t], all_, one)
    ]  # fmt: skip
    path.write_bytes(b"".join(map(record, head + rows)))
