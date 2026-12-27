"""The exact answer for a row of dominoes that falls in one plane, from a solver of its own.

`planar.c` moves rigid boxes with rounded edges in steps of 0.02 ms, with hard contacts and Coulomb friction. Its
answers do not change with a finer step, and it agrees with the integrated motion of one tipping block to 0.005 ms. It
needs a C compiler and a minute, so `test_row.py` keeps its answers. This prints them again:

    python tests/engines/planar.py
"""

from __future__ import annotations

import ctypes
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from real2sim.contract import mesh

SIZE, ROUND = (0.0142, 0.0239, 0.0755), 0.00095  # m: thick, wide, tall; the rounding of the edges
PLACES = np.cumsum([0, 0.0281, 0.0302, 0.0333, 0.0321, 0.0357])  # m, along the row
STARTS = 1e-4 * np.sin(1 + 2.4 * np.arange(36)).reshape(6, 6)  # m: six rows that nobody could tell apart
STICK = {"radius": 0.0016, "height": 0.045, "speed": 0.05, "friction": 0.4}  # it pushes the first block over
STICK["start"] = -SIZE[0] / 2 - STICK["radius"] - 0.002
FRICTION = [(0.193, 0.06), (0.22, 0.12), (0.22, 0.2), (0.35, 0.3)]  # block on table, block on block
SECONDS, HZ = 2.2, 480


def exact(solver: ctypes.CDLL, start: np.ndarray, table: float, block: float, restitution: float) -> np.ndarray:
    """(T, 6, 3): x and z in m and lean in radians of the six blocks, at `HZ`. Mass plays no part, so it is 1 kg."""

    def numbers(*values: float) -> ctypes.Array:
        return (ctypes.c_double * len(values))(*values)

    turn = mesh.solid(mesh.box(SIZE, ROUND))[2][1, 1]
    state = numbers(*np.stack([PLACES + start, np.full(6, SIZE[2] / 2), np.zeros(6)], -1).ravel())
    samples, fine = round(SECONDS * HZ), 100
    out = numbers(*np.zeros((samples + 1) * 18))
    failed = solver.planar(
        6, state, numbers(*np.zeros(18)), numbers(SIZE[0] / 2 - ROUND, SIZE[2] / 2 - ROUND), ctypes.c_double(ROUND),
        ctypes.c_double(1), ctypes.c_double(turn), numbers(table, restitution, block, restitution, STICK["friction"], restitution),
        numbers(STICK["start"], STICK["height"], STICK["speed"], STICK["radius"]), ctypes.c_double(1 / HZ / fine), 200,
        samples * fine, fine, out,
    )  # fmt: skip
    assert not failed
    return np.array(out).reshape(-1, 6, 3)


def told(x: np.ndarray, lean: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the test compares, for (T, 6) places and leans: how far each block went in mm, and at how many ms it leant by
    30 degrees."""
    k = np.argmax(lean > np.pi / 6, axis=0)
    low, high = np.take_along_axis(lean, k[None] - 1, 0)[0], np.take_along_axis(lean, k[None], 0)[0]
    return 1e3 * (x[-1] - PLACES), 1e3 / HZ * (k - 1 + (np.pi / 6 - low) / (high - low))


def compiled(folder: str) -> ctypes.CDLL:
    library = Path(folder) / "planar.so"
    source = Path(__file__).with_name("planar.c")
    subprocess.run(["cc", "-O2", "-fPIC", "-shared", "-o", library, source, "-lm"], check=True)
    return ctypes.CDLL(str(library))


def table(solver: ctypes.CDLL, restitutions: tuple[float, ...] = (0.0, 0.31)) -> None:
    for restitution in restitutions:
        for table_, block in FRICTION:
            made = [exact(solver, start, table_, block, restitution) for start in STARTS]
            places, times = (np.mean(rows, 0) for rows in zip(*(told(m[..., 0], m[..., 2]) for m in made)))
            print(f"    ({table_}, {block}, {restitution}): ({places.round(1).tolist()}, {times.round(1).tolist()}),")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        table(compiled(folder))
