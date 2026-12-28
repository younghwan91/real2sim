"""The weight goes its way into the two bodies, in ZOZO's contact solver.

The solver's own Python package, `frontend`, is only there in the container. It stops at the first crossing that it cannot avoid. Then the
scene is built again from the last good sample and goes on with half the step; the speed of cloth and filling is lost with that, which
matters to neither here.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from ...contract import Refused, geom, mesh
from . import Numbers
from .bodies import Bodies
from .cover import Cloth
from .filling import Filling

STEP = 1 / 60  # s
GENTLE, GENTLE_S = 1 / 240, 0.15  # s, the step in the first moments, in which the cloth finds its place
GROWN_S = 0.25  # s, in which the cloth gets its lengths without load: at once it would spring open
DAMPING = 0.01  # s, of cloth and filling
# m; two things begin to push at the mean of theirs
GAPS = {"cover": 0.0005, "filling": 0.0015, "weight": 0.001, "beside": 0.0002}
TABLE = -0.0009  # m: the push of a wall begins 1 mm above it
BEND = 1.28e-5  # the solver's unit of bending: energy of a hinge = BEND * bend * area density * edge^2 / (both areas) * angle^2 / 2
TRIES = 5

State = tuple[np.ndarray, np.ndarray]  # (M, 3) and (N, 3) m, the nodes of cover and filling
Add = Callable[..., Any]  # `put` into one scene


def press(bodies: Bodies, pos: np.ndarray, quat: np.ndarray, hz: float, numbers: Numbers) -> tuple[np.ndarray, int]:
    """(S, M, 3) m: the nodes of the cover at every sample of the weight's way, `pos` (S, 3) and `quat` (S, 4), `hz` per second. And how
    many starts that took."""
    from frontend import Utils

    Utils.check_gpu()  # without its graphics card this is a failure and no refusal
    kept: list[State] = [(bodies.cloth.start, bodies.filling.start)]
    for tried in range(TRIES):
        first = len(kept) - 1
        more, why = _go_on(bodies, kept[-1], tried, pos[first:], quat[first:], hz, numbers)
        kept += more
        if len(kept) == len(pos):
            return np.stack([cover for cover, _ in kept]).astype(float), tried + 1
        print(f"start {tried + 1} came to sample {len(kept)} of {len(pos)}: {why}")
        del kept[max(1, len(kept) - 1) :]  # the last sample may already be bent by what went wrong
    raise Refused(
        "solver_stopped", f"the cloth was pressed for {len(kept)} of {len(pos)} samples in {TRIES} starts: {why}"
    )


def _go_on(
    bodies: Bodies, now: State, tried: int, pos: np.ndarray, quat: np.ndarray, hz: float, numbers: Numbers
) -> tuple[list[State], str]:
    """The samples after `now` that the solver gets to, and why it stopped when these are not all."""
    try:
        session, index = _session(bodies, now, tried, pos, quat, hz, numbers)
    except ValueError as error:  # before its first step it looks for things that go through each other
        return [], str(error)
    why = ""
    try:
        session.start(blocking=True)
    except (RuntimeError, ValueError) as error:  # what it raises when the solver has given up
        why = str(error)
    more = []
    for k in range(1, session.get.latest_frame() + 1):
        places = session.get.vertex(k)[0]
        if not np.isfinite(places).all():
            return more, why or "places that are no numbers"
        more.append((places[index["cover"]], places[index["filling"]]))
    return more, why


def _session(
    bodies: Bodies, now: State, tried: int, pos: np.ndarray, quat: np.ndarray, hz: float, numbers: Numbers
) -> tuple[Any, dict[str, list[int]]]:
    """The solver before its first step from `now` on, and which of its nodes are those of each thing. In a first try the cover still has
    to find its lengths without load."""
    from frontend import App

    app = App.create(f"folds{tried}")
    scene = app.scene.create()
    scene.add.invisible.wall([0, 0, TABLE], [0, 0, 1]).param.set("friction", numbers.table_friction)
    add = functools.partial(put, app, scene)
    _add_cover(add, bodies.cloth, now[0], tried == 0, numbers)
    _add_filling(add, bodies.filling, now[1], numbers)
    _add_weight(add, bodies.weight, pos, quat, hz, numbers)
    for k, other in enumerate(bodies.beside):
        add(f"beside{k}", other, GAPS["beside"], friction=numbers.beside_friction).pin()
    fixed = scene.build()
    session = app.session.create(fixed)
    asked = {"gravity": [0, 0, -geom.GRAVITY], "dt": GENTLE, "fps": hz, "frames": len(pos) - 1, "min-newton-steps": 2}
    for key, value in asked.items():
        session.param.set(key, value)
    session.param.dyn("dt").time(GENTLE_S).hold().change(STEP / 2**tried)
    return session.build(), fixed._map_by_name


def put(
    app: Any, scene: Any, name: str, shape: mesh.Mesh, gap: float, cells: np.ndarray | None = None, **values: Any
) -> Any:
    """Puts a surface or, with `cells`, a solid into a scene of the solver."""
    faces = shape.faces.astype(np.int32)
    if cells is None:
        app.asset.add.tri(name, shape.vertices, faces)
    else:
        app.asset.add.tet(name, shape.vertices, faces, cells.astype(np.int32))
    thing = scene.add(name)
    for key, value in {"contact_gap": gap, **values}.items():
        thing.param.set(key.replace("_", "-"), value)
    return thing


def _add_cover(add: Add, cloth: Cloth, now: np.ndarray, fresh: bool, numbers: Numbers) -> Any:
    """Woven: `baraff-witkin` is stiff along two yarns, with its mu, and soft in shear, with its lambda."""
    area, ratio = numbers.cover_kg_m2, numbers.cover_shear / numbers.cover
    poisson = ratio / (2 * (1 + ratio))
    cover = add(
        "cover", mesh.Mesh(now, cloth.faces), GAPS["cover"], model="baraff-witkin", density=area, poiss_rat=poisson,
        young_mod=2 * (1 + poisson) * numbers.cover / area, bend=3 * numbers.bending / area / BEND,
        friction=numbers.rub, deformation_damping=DAMPING,
    )  # fmt: skip
    yarns = cloth.flat[cloth.faces].astype(np.float32)
    yarns[mesh.turned(cloth.flat, cloth.faces) < 0, :, 0] *= -1  # the lower panel is seen from its other side
    cover.set_uv(list(yarns))
    if fresh:
        cover.set_rest_vert_anim([0.0, GROWN_S], np.stack([now, cloth.unloaded]))
    else:
        cover.set_rest_vert_anim([0.0], cloth.unloaded[None])
    return cover


def _add_filling(add: Add, body: Filling, now: np.ndarray, numbers: Numbers) -> None:
    """`snhk` is the name under which our law stands in the solver, see law.patch."""
    stiff = numbers.young / numbers.density
    filling = add(
        "filling", mesh.Mesh(now, mesh.surface(body.cells)), GAPS["filling"], body.cells, model="snhk",
        density=numbers.density, poiss_rat=numbers.poisson, young_mod=stiff, friction=numbers.rub, deformation_damping=DAMPING,
    )  # fmt: skip
    filling.set_param_spatial("young-mod", body.loose, numbers.fluffed_share * stiff)
    filling.set_rest_vert_anim([0.0], body.unloaded[None])


def _add_weight(add: Add, body: mesh.Mesh, pos: np.ndarray, quat: np.ndarray, hz: float, numbers: Numbers) -> None:
    weight = add("weight", body.moved(pos[0], quat[0]), GAPS["weight"], friction=numbers.weight_friction)
    count = len(pos)
    ways = [{"interpolation": "LINEAR"}] * (count - 1)
    weight.pin().transform_keyframes(
        body.vertices, list(np.arange(count) / hz), list(pos), list(quat), [np.ones(3)] * count, ways, np.zeros(3)
    )
