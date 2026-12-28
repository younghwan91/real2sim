"""Two events whose recordings follow from a formula: a cube that slides down a board, and a ball that falls and bounces."""

from pathlib import Path

import numpy as np
import pytest

from real2sim.bench.data import CLIPS, FPS, Event, Take
from real2sim.contract import Asset, Assets, Shape, geom, mesh

# The folders are always there, because git holds the `source.json` of each; the metadata come with the recordings.
recorded = pytest.mark.skipif(
    len(list(CLIPS.glob("gauge-*/metadata"))) < 6,
    reason="uv run r2s fetch gauge-slope-slider, and the other rigid tasks",
)

G = geom.GRAVITY
FRICTION, RESTITUTION = 0.23, 0.7
TILT = geom.rotvec_to_quat([0, np.radians(30), 0])  # the board falls towards +x
DOWN, UP = geom.quat_to_mat(TILT)[:, 0], geom.quat_to_mat(TILT)[:, 2]


def box(name: str, role: str, size: list[float], meshes: Path) -> Asset:
    meshes.mkdir(parents=True, exist_ok=True)
    mesh.write_obj(meshes / f"{name}.obj", mesh.box(size))
    volume, _, inertia = mesh.solid(mesh.box(size))
    return Asset(
        name,
        role,
        [Shape("box", size)],
        f"{name}.obj",
        volume,
        mesh.principal(inertia / volume)[0].tolist(),
        symmetry="box",
    )


def cube_on_board(folder: Path, releases: tuple[float, ...] = (0.03, 0.09), askew: float = 0.0) -> Event:
    """The cube is let go at `releases`. Its markers sit 6 mm too high and are turned by `askew` radians."""
    assets = Assets(
        [
            box("cube", "dynamic", [0.05] * 3, folder / "meshes"),
            box("board", "static", [1.0, 0.2, 0.02], folder / "meshes"),
        ]
    )
    assets.meshes, assets.metric = folder / "meshes", True
    middle, top = np.array([0.5, 0.0, 0.4]), 0.035
    t = np.arange(17) / FPS
    glued = geom.quat_mul(TILT, geom.rotvec_to_quat(np.array([0.0, askew, 0.0])))
    trials = []
    for release in releases:
        way = 0.5 * G * (np.sin(np.radians(30)) - FRICTION * np.cos(np.radians(30))) * np.maximum(t - release, 0) ** 2
        path = middle + (top + 0.006) * UP + (way[:, None] - 0.3) * DOWN
        still = np.tile(middle, (17, 1)), np.tile(TILT, (17, 1))
        trials.append(Take({"cube": path, "board": still[0]}, {"cube": np.tile(glued, (17, 1)), "board": still[1]}))
    start = Take(
        {"cube": (middle + top * UP - 0.3 * DOWN)[None], "board": middle[None]},
        {"cube": TILT[None], "board": TILT[None]},
    )
    names = {"cube": "plastic cube", "board": "wooden board"}
    return Event(
        "slope_slider_2_plastic",
        "cube",
        "board",
        False,
        False,
        assets,
        names,
        0.275,
        0.37,
        1175.0,
        np.zeros(3),
        start,
        trials,
    )


def ball(folder: Path, release: float = 0.07, height: float = 0.3) -> Event:
    """Held until `release`; for the first two samples after it a hand still brakes the fall. Bounces once."""
    (folder / "meshes").mkdir(parents=True, exist_ok=True)
    mesh.write_obj(folder / "meshes" / "ball.obj", mesh.sphere(0.03))
    asset = Asset(
        "ball",
        "dynamic",
        [Shape("sphere", [0.03])],
        "ball.obj",
        4 / 3 * np.pi * 0.03**3,
        [0.4 * 0.03**2] * 3,
        symmetry="sphere",
    )
    t = np.arange(18) / FPS - release
    lands = np.sqrt(2 * (height - 0.03) / G)
    after = t - lands
    z = np.where(
        t < 0,
        height,
        np.where(after < 0, height - G / 2 * t**2, 0.03 + RESTITUTION * G * lands * after - G / 2 * after**2),
    )
    pos, quat = np.stack([0 * t, 0 * t, z], -1), np.tile([1.0, 0, 0, 0], (18, 1))
    start = Take({"ball": pos[:1]}, {"ball": quat[:1]})
    assets = Assets([asset], folder / "meshes", True)
    return Event(
        "bouncing_ball",
        "ball",
        None,
        False,
        True,
        assets,
        {"ball": "rubber ball"},
        0.8,
        0.58,
        1200.0,
        np.zeros(3),
        start,
        [Take({"ball": pos}, {"ball": quat})],
    )
