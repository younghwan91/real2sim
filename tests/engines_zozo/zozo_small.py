"""A small sewn pillow with what `softshape.build` hands on of it, a second one that stands beside it, a weight of one convex piece above it,
and a run in which nothing but the weight moves."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from real2sim.bench.soft.scene import outward, tet_grid
from real2sim.contract import Asset, Assets, Rollout, Shape, Soft, mesh
from real2sim.engines.zozo import Numbers
from real2sim.engines.zozo.bodies import Bodies
from real2sim.engines.zozo.modules import REST
from real2sim.softshape import cover, modules, skin
from real2sim.softshape.sewn import Sewn, sewn

HZ, RECORD = 60, 480
SPEED = 0.1  # m/s, downwards
TOUCH, END = 0.5, 0.75  # s
GATHERED = 0.05


def scene(folder: Path) -> tuple[Assets, Rollout]:
    """20 x 24 cm and 1.8 litres, and its twin 1.5 mm inside of it on the right."""
    meshes = folder / "meshes"
    meshes.mkdir(parents=True)
    bent = sewn((0.20, 0.24), 0.0018, (8, 10), GATHERED)
    wide = np.ptp(bent.vertices[:, 0])
    soft = _pillow(meshes, "cushion", bent.at(bent.vertices + [0.3, 0.8, 0]))
    twin = _pillow(meshes, "twin", bent.at(bent.vertices + [0.3 + wide - 0.0015, 0.8, 0]))
    for name in ("stone", "stone_0"):
        mesh.write_obj(meshes / f"{name}.obj", mesh.cylinder(0.03, 0.05, 32))
    what, volume = (
        Soft("solid", 0.0003, "down", cover="loose", gathered=GATHERED),
        float(mesh.sizes(soft["nodes"], soft["cells"]).sum()),
    )
    piece = [Shape("convex", mesh="stone_0.obj")]
    items = [
        Asset("cushion", "dynamic", [], "cushion.obj", volume, [1.0] * 3, soft=what),
        Asset("twin", "static", piece, "twin.obj", 1.0, [1.0] * 3),
        Asset("stone", "dynamic", piece, "stone.obj", 1.0, [1.0] * 3),
    ]
    tables = {
        name: {"cushion": soft[name]}
        for name in ("nodes", "cells", "follow_nodes", "follow_weights", "cover_nodes", "cover_faces", "cover_flat")
    }
    return Assets(items, meshes, True, **tables), _run(soft, twin["middle"])


def _pillow(folder: Path, name: str, bent: Sewn) -> dict[str, np.ndarray]:
    """Writes its drawn mesh, of 5 mm edges, and its panels."""
    drawn = cover.hung(bent, np.linspace(-1, 1, 41), np.linspace(-1, 1, 49))
    nodes, cells = _filling(bent)
    middle = mesh.middle(nodes, cells)
    cord, _ = skin._tube(drawn.cord, 0.002)
    which, shares, cord.vertices = drawn.ties(cord.vertices)
    parts = {"cloth": mesh.Mesh(drawn.shape.vertices, drawn.shape.faces), "piping": cord}
    for part in parts.values():
        part.vertices, part.uv = part.vertices - middle, np.zeros((len(part.faces), 3, 2))
    skin.write(folder / f"{name}.obj", parts)
    modules._panels(folder / f"{name}_panels.npz", bent, drawn.shape, middle)
    return {
        "middle": middle, "nodes": nodes - middle, "cells": cells, "follow_nodes": which, "follow_weights": shares,
        "cover_nodes": bent.vertices - middle, "cover_faces": bent.faces, "cover_flat": bent.cut,
    }  # fmt: skip


def _filling(bent: Sewn) -> tuple[np.ndarray, np.ndarray]:
    """Three layers of nodes between the two panels, from the first grid line inside of the seam on."""
    upper, lower = (bent.vertices[bent.table(side)[1:-1, 1:-1]] for side in (1, -1))
    grid, cells = tet_grid(*(np.arange(n) for n in (*upper.shape[:2], 3)))
    i, j, k = grid.astype(int).T
    share = np.array([0.1, 0.5, 0.9])[k, None]
    x = lower[i, j] * (1 - share) + upper[i, j] * share
    return x, outward(x, cells)


def _run(soft: dict[str, np.ndarray], beside: np.ndarray) -> Rollout:
    t, soft_t = np.arange(round(END * RECORD) + 1) / RECORD, np.arange(round(END * HZ) + 1) / HZ
    near = np.linalg.norm(soft["cover_nodes"][:, :2], axis=1) < 0.03
    foot = soft["cover_nodes"][near, 2].max() + soft["middle"][2] + SPEED * (TOUCH - t)
    down = np.column_stack([np.tile(soft["middle"][:2], (len(t), 1)), foot + 0.025])
    upright = np.tile([1.0, 0, 0, 0], (len(t), 1))
    still = lambda places: {"cushion": np.tile((places + soft["middle"]).astype(np.float32), (len(soft_t), 1, 1))}
    contacts = [{"t": 0.0, "a": "cushion", "b": "support"}, {"t": TOUCH, "a": "cushion", "b": "stone"}]
    return Rollout(
        t, {"twin": np.tile(beside, (len(t), 1)), "stone": down}, {"twin": upright, "stone": upright}, 0 * t, contacts, "made@up",
        soft_t=soft_t, soft=still(soft["nodes"]), cover=still(soft["cover_nodes"]), unloaded={"cushion": soft["nodes"]}, squeeze=0 * t + 1,
    )  # fmt: skip


def answer(bodies: Bodies, pos: np.ndarray, quat: np.ndarray, hz: float, numbers: Numbers) -> tuple[np.ndarray, int]:
    """In the place of `press.press`: the cloth comes to rest 2 mm lower than it is seen. Round the weight its upper sheet goes down with the
    foot, farther off with a fifth of that, in folds 3 cm wide."""
    cloth, upper = bodies.cloth.start - [0, 0, 0.002], bodies.cloth.side > 0
    deep = np.maximum(pos[round(REST * hz), 2] - pos[:, 2], 0)[:, None]
    far = np.linalg.norm(cloth[None, :, :2] - pos[:, None, :2], axis=2)
    folds = 0.2 * np.exp(-((far / 0.1) ** 2)) * np.sin(2 * np.pi * cloth[:, 0] / 0.03)
    out = np.tile(cloth, (len(pos), 1, 1))
    out[..., 2] -= upper * deep * (np.exp(-((far / 0.06) ** 4)) + folds)
    return out, 1
