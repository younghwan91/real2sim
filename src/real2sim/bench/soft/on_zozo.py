"""The scenes in ZOZO's contact solver with the law that `engines.zozo` puts into it: solids, beside pieces that stand still or go a path.
Runs in the image of that area only (`__main__`).

The solver gives out places and no contact forces. What presses on a piece is still in them: it is what the cells push the nodes that touch
it with, and the weight of these nodes.

Between plates without friction its cube turns by 18 degrees while it is squeezed by the first fifth, and stays so, whatever the step, the
tolerance and the damping. A friction of 0.1 holds it.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ...contract import mesh
from ...engines.zozo.press import put
from ...engines.zozo.surface import Closed
from .scene import Array, Rigid, Run, Scene, Soft, surface, volume
from .truth import lame

WALL = 0.001  # m above it a wall begins to push


def run(scene: Scene, step: float = 1 / 240, newton: int = 4, tolerance: float = 1e-4) -> Run:
    """`newton`: how often a step is solved at least, `tolerance`: of the linear solver. The makers leave them at 0 and 1e-3."""
    soft, started = scene.soft, time.perf_counter()
    if soft.law != "log" or soft.cells.shape[1] != 4 or {r.move for r in scene.rigid} - {"still", "path"}:
        raise ValueError("here this solver does solids with the logarithm, and pieces that stand still or go a path")
    from frontend import App

    app, count = App.create("bench"), round(scene.duration / step)
    made, t = app.scene.create(), np.arange(count + 1) * step
    _add_soft(app, made, scene)
    for r in scene.rigid:
        _add_rigid(app, made, r, t, scene)
    fixed = made.build()
    session = app.session.create(fixed)
    asked = {"gravity": [0, 0, -scene.gravity], "dt": step, "fps": 1 / step, "frames": count}
    for key, value in (asked | {"min-newton-steps": newton, "cg-tol": tolerance}).items():
        session.param.set(key, value)
    session = session.build()
    session.run_until_frame(1)
    loaded = time.perf_counter()
    session.release(blocking=True)
    done = time.perf_counter()
    own = fixed._map_by_name["soft"]
    x = np.stack([session.get.vertex(k)[0][own] for k in range(count + 1)]).astype(float)
    z = np.stack([[r.z(now) if r.move == "path" else r.pos[2] for r in scene.rigid] for now in t]).reshape(len(t), -1)
    pieces = [closed(r) for r in scene.rigid]
    force = np.stack([presses(scene, x[k], pieces, z[k]) for k in range(len(t))])
    return Run(t, x, z, np.ones_like(z), force, loaded - started, done - loaded, info={"nodes": len(soft.x)})


def _add_soft(app: Any, made: Any, scene: Scene) -> None:
    soft = scene.soft
    density = float(soft.mass.sum() / volume(soft.x, soft.cells).sum())
    body = put(
        app, made, "soft", mesh.Mesh(soft.x, surface(soft.cells)), soft.radius, soft.cells, model="snhk", density=density,
        poiss_rat=soft.poisson, young_mod=soft.young / density, friction=scene.friction, deformation_damping=soft.loss,
    )  # fmt: skip
    if soft.held.any():
        body.pin(np.flatnonzero(soft.held).tolist())


def _add_rigid(app: Any, made: Any, r: Rigid, t: Array, scene: Scene) -> None:
    if r.kind == "plane":
        wall = made.add.invisible.wall([0, 0, r.pos[2] + scene.soft.radius - WALL], [0, 0, 1])
        wall.param.set("friction", scene.friction)
        return
    body = _shape(r)
    piece = put(app, made, r.name, body.moved(r.pos), scene.soft.radius, friction=scene.friction).pin()
    if r.move == "path":
        way = [np.array([*r.pos[:2], r.z(now)]) for now in t]
        upright, ways = [np.array([1.0, 0, 0, 0])] * len(t), [{"interpolation": "LINEAR"}] * (len(t) - 1)
        piece.transform_keyframes(body.vertices, list(t), way, upright, [np.ones(3)] * len(t), ways, np.zeros(3))


def _shape(r: Rigid) -> mesh.Mesh:
    return mesh.box(2 * np.array(r.size)) if r.kind == "box" else mesh.Mesh(r.verts, r.faces)


def closed(r: Rigid) -> Closed | None:
    """The surface of a piece at height 0; None for the ground."""
    if r.kind == "plane":
        return None
    body = _shape(r).moved([*r.pos[:2], 0])
    return Closed(body.vertices, body.faces)


def presses(scene: Scene, x: Array, pieces: list[Closed | None], z: Array) -> list[float]:
    """N along z on every piece, by the nodes that touch it."""
    push, near = pushed(scene.soft, x)[:, 2] - scene.soft.mass * scene.gravity, 1.5 * scene.soft.radius
    above = lambda piece, at: (
        x[:, 2] - at if piece is None else piece.beside(x - [0, 0, at], min(24, len(piece.faces)))[0]
    )
    return [float(push[above(piece, at) < near].sum()) for piece, at in zip(pieces, z, strict=True)]


def pushed(soft: Soft, x: Array) -> Array:
    """(N, 3) N, the elastic force on every node: W = mu/2 (Ic - 3 - 2 ln J) + lambda/2 ln^2 J per unloaded volume."""
    edges = lambda at: (at[soft.cells[:, 1:]] - at[soft.cells[:, :1]]).transpose(0, 2, 1)
    rest, (mu, la) = np.linalg.inv(edges(soft.x)), lame(soft.young, soft.poisson)
    stretch = edges(x) @ rest
    back = np.linalg.inv(stretch).transpose(0, 2, 1)
    stress = mu * (stretch - back) + la * np.log(np.linalg.det(stretch))[:, None, None] * back
    pull = volume(soft.x, soft.cells)[:, None, None] * stress @ rest.transpose(0, 2, 1)
    force = np.zeros_like(x)
    np.add.at(force, soft.cells[:, 1:], -pull.transpose(0, 2, 1))
    np.add.at(force, soft.cells[:, 0], pull.sum(2))
    return force
