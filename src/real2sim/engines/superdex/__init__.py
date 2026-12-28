"""SuperDex Physics 1.2.0 (first-party code Apache-2.0) as an engine: `load(scene, params, **settings).run(candidates)`.

One implicit step on the CPU for everything: fillings of tetrahedra, their covers, rigid things, contact and friction. It runs
only in the container of `image.py`, whose engine library knows two more laws (`filling.patch`, `woven.patch`).

What this adapter decides:

- **The filling** has the law of docs/contract.md, compiled; `filling.py` is its formula. Every cell has its own stiffness, so a
  top that is still loose is no extra cost.
- **A loose cover** is a shell that touches the filling and slides on it. Unloaded it is its flat cut with the seam sewn shorter.
  Its two yarns push as well as they pull, and between them there is a shear; `woven.py` has the formula. Without `cover_shear` it
  is alike in all directions.
- **A tied cover** shares the nodes of the filling's surface. It pulls when it is stretched and hardly pushes: its folds are
  smaller than its triangles.
- **Contact** is a stiffness per area on points of every triangle of the soft thing against a distance field of the other one. It
  begins `gap` outside of the surface. Between a loose cover and its filling it is softer, `inner`: as stiff as elsewhere it kept the
  solver from coming down, and the force on a weight was up to 5 % off a converged run. Now it is 1 % off (three pillows, 13 mm cloth).
- **A rope** pulls and turns by the laws of `contract.Rope`, and the hand goes by the plain mean of the pull over 0.1 s.
- **The start** is found before each run, and kept for candidates with the same numbers: unloaded shapes and a height of the table with
  which the soft things lie still where they are seen (`rest.py`). Every search begins at what is seen. One that begins at the rest of
  another set ends elsewhere, by up to 4 N of 15 on the weight, for a cloth has many ways to lie: a result would hang on the order of runs.
- **`loss`** is a share of the work of one push. The engine has a damping time, which is 0.1 x loss x the length of the push.

This engine is here for soft things: of a rigid one that moves only the first part of its collision shape touches anything, and
`restitution` is left out.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from collections.abc import Mapping, Sequence

import numpy as np

from ...contract import Params, Refused, Rollout, Scene, only_simulated, placed
from ...contract.artifacts import PARAM_NAME

NAME, VERSION = "superdex", "1.2.0"
DENSITY = 1000.0  # what the masses in scene.xml stand for
POSSIBLE = {
    "friction": (0.0, math.inf), "restitution": (0.0, 0.95), "density": (1e-3, math.inf), "let_go": (0.0, 0.99),
    "young": (1e-3, math.inf), "poisson": (0.0, 0.45), "exponent": (0.0, 10.0), "tension": (0.0, 1.0), "loss": (0.0, 1.0),
    "fluffed": (0.0, math.inf), "fluffed_share": (1e-3, 1.0),
    "cover": (0.0, math.inf), "cover_shear": (1e-3, math.inf), "slack": (-0.2, 0.2), "bending": (1e-9, math.inf),
    "rub": (0.0, math.inf),
}  # fmt: skip


@dataclasses.dataclass(frozen=True)
class Settings:
    dt: float = 0.0  # s; 0: one step for each shape that the scene asks for, `Scene.soft_hz`
    iterations: int = 8  # Newton steps at most
    linear: float = 0.0  # share of the residual that each of them may leave to the linear solver; 0: the engine decides, 0.01 or less
    samples: str = "P1Q6"  # contact points per surface triangle: P1Q3, P1Q6, EXPERIMENTAL_P1Q12
    contact: float = 1e8  # Pa per metre of overlap
    inner: float = 1e7  # the same between a loose cover and its own filling
    gap: float = 5e-4  # m
    field: float = 0.008  # m, grid of the distance field of a filling under a loose cover
    push: float = 0.0  # s, how long the push lasts that `loss` speaks of; 0: 2.5 on a rope, 0.08 for a thing that falls
    finer: int = 0  # how often each triangle of a loose cover is cut in four
    cloth_damping: float = 0.01  # s
    tie: float = 3e3  # N/m, between a node of the filling and its node of a tied cover
    toe: float = 0.01  # strain at which a tied cover has reached the stiffness it is given
    threads: int = 0  # besides the calling one; with some of them a run is no longer the same twice


class Simulator:
    engine = f"{NAME}@{VERSION}"

    def __init__(self, scene: Scene, params: Params, settings: Settings) -> None:
        for name, q in params.values.items():
            if q.engine not in (None, NAME):
                raise Refused("other_engine", f"{name} was fitted for {q.engine}; fit it again for {NAME}")
        for i, what in scene.soft.items():
            if what.kind != "solid":
                raise Refused("not_a_solid", f"{i} is a {what.kind}; this engine only moves solids")
        for r in scene.ropes:
            if r.point is None:
                raise Refused("rope_on_soft", f"{r.id} holds a soft thing; this engine hangs only rigid ones on ropes")
        self.scene, self.params, self.settings = scene, params, settings
        self.values = {name: q.value for name, q in params.values.items()}
        # Starts by their numbers: shapes and the height of the table
        self.found: dict[tuple, tuple[dict[str, tuple[np.ndarray, ...]], float]] = {}
        moving = [i for i, role in scene.roles.items() if role == "dynamic"]
        others = {*scene.roles, "support"}
        pairs = {frozenset(p) for p in itertools.product(moving, others) if p[0] != p[1]}
        name = lambda i: "support" if i == "support" else scene.surfaces[i]
        self.needed = sorted({f"/pairs/{'__'.join(sorted(map(name, p)))}:friction" for p in pairs})
        self._check(self.values)

    def _check(self, values: Mapping[str, float]) -> None:
        known = {
            "objects": set(self.scene.roles),
            "drivers": {i for i, role in self.scene.roles.items() if role == "driver"},
            "pairs": {*self.scene.surfaces.values(), "support"},
            "materials": {what.material for what in self.scene.soft.values()},
            "ropes": {rope.id for rope in self.scene.ropes},
        }
        for name, value in values.items():
            parts = PARAM_NAME.fullmatch(name)
            named = {parts["a"], parts["b"]} if parts and parts["a"] else {name.rpartition(":")[0].rpartition("/")[2]}
            if not parts or not named <= known[name.split("/")[1]]:
                raise Refused("unknown_parameter", f"{name} means nothing in this scene")
            low, high = POSSIBLE.get(name.rpartition(":")[2], (-math.inf, math.inf))
            if not (math.isfinite(value) and low <= value <= high):
                raise Refused("impossible_value", f"{name} = {value:g} is not a number from {low:g} to {high:g}")
        only_simulated(self.scene, values, {*POSSIBLE, "twist"}, loose=True)
        wanted = {f"/materials/{what.material}:{k}" for what in self.scene.soft.values() for k in ("young", "poisson")}
        loose = [what.material for what in self.scene.soft.values() if what.cover == "loose"]
        wanted |= {f"/materials/{material}:{k}" for material in loose for k in ("cover", "rub")}
        if lacking := sorted(wanted - set(values)):
            raise Refused("no_material", f"nobody says how stiff or smooth it is: {', '.join(lacking)}")
        if lacking := [name for name in self.needed if name not in values]:
            raise Refused("no_friction", f"these surfaces can touch and have no value: {', '.join(lacking)}")

    def run(self, candidates: Sequence[dict[str, float]]) -> list[Rollout | None]:
        from .world import Lost, World  # superdex is only there in the container

        out: list[Rollout | None] = []
        for c in candidates:
            values = self.values | c
            self._check(values)
            scene = placed(self.scene, values)
            key = tuple(sorted((k, v) for k, v in values.items() if not k.startswith("/ropes/")))
            try:
                if key not in self.found:
                    self.found[key] = World.start(scene, values, self.settings)
                shapes, low = self.found[key]
                out.append(World(scene, values, self.settings, shapes, low).run())
            except Lost as error:
                warnings.warn(f"a run is given up: {error}", stacklevel=2)
                out.append(None)
        return out


def load(scene: Scene, params: Params, **settings: object) -> Simulator:
    return Simulator(scene, params, Settings(**settings))
