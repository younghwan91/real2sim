"""The files of the page.

    lab.json                 settings and numbers of the runs, parts of the car, sizes of the files, who is to be named
    patches-<piece>.bin      vertices at rest, faces, and how the knots of each patch move them, see patches.py
    run-<run>-<piece>.bin    the knots of one run at the rows of its digest, and the faces that it loses
    runs.bin                 for every run its rows: time, way and place of the cabin; and its curves over time
    film.mp4, film.jpg       the real film, and one picture of it, see film.py; `film_below` the one through the floor

The outside of the car is the first piece, so that something is to be seen before the rest has come. The programs lie beside `data/`, and what others
wrote for them under `lib/`, so that the folder is whole.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from ...car.look.parts import materials
from ...contract import Structure
from . import libraries, pack
from .digest import HZ
from .drawn import depths, drawn
from .library import PIECES
from .patches import STEP_M, VALUE_M, Patches
from .plan import BLOCK_M, POLE_M
from .small import REACH
from .types import Library

WEB = Path(__file__).with_name("web")
UNKNOWN = 0.75  # `far` from which on the page says that it does not know
SPRAY = "spray_"  # how `materials` calls a part that was painted for the test
WALL_M = 0.5, 3.6, 1.5  # depth, width and height, where no film shows it


def write(
    folder: Path,
    car: Structure,
    library: Library,
    about: dict[str, Any],
    sprayed: list[dict] = (),
    left_out: list[str] = (),
) -> dict[str, Any]:
    """`about` goes into lab.json as it is: `credit`, `tests`, `film`. `sprayed`: see `car.look.parts.materials`. `left_out`: names of parts that the
    filmed car did not show, such as windows that were let down."""
    shutil.copytree(WEB, folder, dirs_exist_ok=True)
    (folder / "index.html").write_text(
        (WEB / "index.html").read_text().replace("%imports%", json.dumps({"imports": libraries.into(folder)}))
    )
    data = folder / "data"
    data.mkdir(exist_ok=True)
    sizes = _meshes(data, car, library)
    sizes["runs.bin"] = pack.write(data / "runs.bin", {}, **library.tables)
    deep = depths(car)
    x, y, _ = car.nodes.T
    said = {
        "made_up": any(run["engine"].startswith("mock@") for run in library.runs),
        "pieces": [{"name": name, "file": f"patches-{name}.bin"} for name in PIECES],
        "parts": [
            {"name": its.name, "look": its.look, "depth": int(depth)}
            | ({"spray": material.removeprefix(SPRAY)} if material.startswith(SPRAY) else {})
            | ({"left_out": True} if its.name in left_out else {})
            for its, depth, material in zip(car.parts, deep, materials(car, sprayed))
        ],
        "runs": library.runs,
        "curves_hz": HZ,
        "reach": REACH,
        "unknown": UNKNOWN,
        "off": library.errors.get("off", {}),
        "car": {"left": float(y.max()), "right": float(y.min()), "nose_x": float(x.max()), "nose": _nose(x, y)},
        "sizes": {"wall": WALL_M, "block": BLOCK_M, "pole": POLE_M},
        "bytes": sizes,
    } | about
    (data / "lab.json").write_text(json.dumps(said, indent=1) + "\n")
    return said


def _nose(x: np.ndarray, y: np.ndarray) -> list[list[float]]:
    """[across, foremost place] of the car, centimetre by centimetre, m."""
    strip = np.floor((y - y.min()) * 100).astype(int)
    ends = np.full(strip.max() + 1, -np.inf)
    np.maximum.at(ends, strip, x)
    across = y.min() + (np.arange(len(ends)) + 0.5) / 100
    return [[round(float(a), 3), round(float(b), 4)] for a, b in zip(across, ends) if np.isfinite(b)]


def _meshes(folder: Path, car: Structure, library: Library) -> dict[str, int]:
    """One file per piece, and one per piece and run. Its vertices are counted from its first one, and its faces lie part by part."""
    seen, made = drawn(car), _patches(library)
    place = np.empty(len(made.rows), np.int32)
    place[made.rows] = np.arange(len(made.rows))
    low, high = made.rest.min(0), made.rest.max(0)
    rest = np.rint((made.rest - low) / (high - low) * 65535).astype(np.uint16)
    corners = place[seen.faces]
    sizes = {}
    for number, name in enumerate(PIECES):
        its = np.flatnonzero(library.piece == number)
        first, end = made.first[its[0]], made.first[its[-1] + 1]
        mine = (corners[:, 0] >= first) & (corners[:, 0] < end)
        parts, start, count = np.unique(seen.face_part[mine], return_index=True, return_counts=True)
        head = {
            "vertices": int(end - first),
            "faces": int(mine.sum()),
            "box": [low.tolist(), high.tolist()],
            "groups": [{"part": int(p), "start": int(s), "count": int(c)} for p, s, c in zip(parts, start, count)],
        }
        path = folder / f"patches-{name}.bin"
        sizes[path.name] = pack.write(
            path,
            head,
            rest=pack.steps(rest[first:end].T),
            count=made.count[its].astype(np.uint32),
            knots=made.knots[its].astype(np.uint8),
            weight=made.weight[made.first_weight[its[0]] : made.first_weight[its[-1] + 1]],
            face=_near(corners[mine] - first),
            open=library.open[:, made.rows[first:end]],
        )
        among = np.cumsum(mine) - 1  # row of a face -> its row in this piece
        for run, knots in library.moves.items():
            gone = library.gone[f"{run}/face"]
            here = mine[gone]
            path = folder / f"run-{run}-{name}.bin"
            sizes[path.name] = pack.write(
                path,
                {"step_m": STEP_M, "value_m": VALUE_M},
                knots=pack.steps(knots[:, made.first_knot[its[0]] : made.first_knot[its[-1] + 1]].transpose(2, 1, 0)),
                gone=among[gone[here]].astype(np.uint32),
                gone_way=library.gone[f"{run}/way"][here],
            )
    return sizes


def _patches(library: Library) -> Patches:
    return Patches(library.rows, library.rest, library.count, library.knots, library.weight)


def _near(corners: np.ndarray) -> np.ndarray:
    """(4, F) int32: the first corner of each face as a step from that of the face before, the others as a step from the first."""
    first = corners[:, 0]
    return np.stack([pack.steps(first), *(corners[:, k] - first for k in (1, 2, 3))]).astype(np.int32)
