"""Newton 1.9.0 with Warp 1.20.1 as an engine: `load(scene, params, **settings).run(candidates)`.

Its `SolverVBD` (vertex block descent, Chen et al. 2024, with Planar DAT, arXiv 2604.15513) solves a filling, its
loose cover and a rigid thing on them in one minimisation per step. The cover is a cloth of its own that only touches
the filling, so it slides on it and folds. It runs only in the container of `image.py`: on a graphics card in earnest,
on a CPU for tests.

What this adapter decides:

- **The filling** has the law of docs/contract.md, as energy with its first and second derivative in Newton's own solve
  (`laws.py`). `newton_kernels.py` says what else it changes in Newton's kernels; the installed files stay as they are.
- **The cover** gets a mesh of its own from the scene's cloth (`cover.py`): fine around the place where something will
  press, coarse elsewhere. Its yarns push as well as they pull, and so it folds. Where edges are longer than `folds`,
  too long for that by docs/contract.md, it only pulls, and `Rollout.settings` has the share that is finer. Every run so
  far had `folds` at 6.2 mm; 13.5 mm, which the contract asks for, has not been tried. Its size without load is that
  of its flat panels times 1 + `slack`. The seam is a cord sewn shorter by `gathered`, and the cloth beside it is stiffer.
- **Contact** begins `gap` between cloth and filling and 1 mm between cloth and rigid things. Cloth on filling and
  cloth on cloth have one friction, `rub`. Rigid things do not touch each other or the table: a run in which one would
  is given up.
- **The strap** pulls as `contract.Rope` says; one that does not stretch gives 2 mm under the whole weight.
- **The unloaded shape** of the filling is found before each run; a run that does not find it is given up.
- **`loss`** is a share of the work of one push. Newton has a damping time: 0.1 x loss x the length of the push.

It refuses `tension` other than 1, covers tied to their filling, a second soft thing, sheets, and ropes that hold a
soft thing.

Newton (first-party code) and Warp are under Apache-2.0. `laws.py`, `newton_kernels.py` and `steps.py` are ours; the
second holds some lines of Newton's `particle_vbd_kernels.py` to find the places that it changes (Copyright 2025 The
Newton Developers, Apache-2.0). Newton's text with these changes exists only in the container's temporary folder and
is not given away.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence

import numpy as np

from ...contract import Params, Refused, Rollout, Scene, only_simulated, placed
from ...contract.artifacts import PARAM_NAME
from . import cover

NAME, VERSION = "newton", "1.9.0"
DENSITY = 1000.0  # what the masses in scene.xml stand for
POSSIBLE = {
    "friction": (0.0, math.inf), "density": (1e-3, math.inf), "young": (1e-3, math.inf), "poisson": (0.0, 0.45),
    "exponent": (0.0, 10.0), "loss": (0.0, 1.0), "cover": (0.0, math.inf), "slack": (-0.05, 0.5),
    "rub": (1e-3, math.inf), "bending": (0.0, math.inf), "cover_shear": (1e-3, math.inf), "let_go": (0.0, 0.99),
    "fluffed": (0.0, math.inf), "fluffed_share": (1e-3, 1.0),
}  # fmt: skip


@dataclasses.dataclass(frozen=True)
class Settings:
    device: str = "cuda:0"
    hz: float = 600  # steps per second at least; an even number of them makes one sample of the soft things
    sweeps: int = 10  # per step
    gap: float = 2e-3  # m, where contact between cloth and filling begins
    contact: float = 200.0  # N/m, of every node that touches; at most about 10 x young x the size of a cell
    fine: float = 3e-3  # m, edges of the cloth beside and behind the place where something presses
    before: float = 5e-3  # m, the same in front of it, towards the camera
    coarse: float = 12e-3  # m, far away
    reach: float = 0.15  # m, how far from that place it is fine
    folds: float = 13.5e-3  # m, cloth on longer edges only pulls
    cloth: float = 0.135  # kg/m2, a part of the thing's mass
    cord: float = 60.0  # N, what the seam pulls with per strain
    stitched: float = 0.01  # m beside the seam in which the cloth lies double
    stitches: float = 100.0  # times as stiff against bending there
    corrections: int = 3  # of the unloaded shape
    push: float = 0.0  # s, how long the push lasts that `loss` speaks of; 0: 2.5 on a rope or a driver, 0.08 for a fall


class Simulator:
    engine = f"{NAME}@{VERSION}"

    def __init__(self, scene: Scene, params: Params, settings: Settings) -> None:
        for name, q in params.values.items():
            if q.engine not in (None, NAME):
                raise Refused("other_engine", f"{name} was fitted for {q.engine}; fit it again for {NAME}")
        for i, what in scene.soft.items():
            if what.kind != "solid":
                raise Refused("not_a_solid", f"{i} is a {what.kind}; this engine only moves solids and their covers")
        if len(scene.soft) != 1:
            raise Refused("not_simulated", f"this engine takes scenes with one soft thing; here are {len(scene.soft)}")
        for r in scene.ropes:
            if r.point is None:
                raise Refused("rope_on_soft", f"{r.id} holds a soft thing; this engine hangs only rigid ones on ropes")
        self.scene, self.params, self.settings = scene, params, settings
        self.values = {name: q.value for name, q in params.values.items()}
        self.cloths: dict[str, cover.Cloth] = {}
        self._check(self.values)

    def _check(self, values: Mapping[str, float]) -> None:
        s, simulated = self.scene, dict(values)
        mine = {s.surfaces[i] for i in s.soft}
        for name, value in values.items():
            parts = PARAM_NAME.fullmatch(name)
            if not parts:
                raise Refused("unknown_parameter", f"{name} means nothing in this scene")
            if parts["a"] and not mine & {parts["a"], parts["b"]}:
                del simulated[name]  # two rigid things; that they do not touch stands in `Rollout.settings`
            low, high = POSSIBLE.get(name.rpartition(":")[2], (-math.inf, math.inf))
            if not (math.isfinite(value) and low <= value <= high):
                raise Refused("impossible_value", f"{name} = {value:g} is not a number from {low:g} to {high:g}")
        only_simulated(s, simulated, POSSIBLE, loose=True)
        for i, what in s.soft.items():
            loose, of = what.cover == "loose", f"/materials/{what.material}:"
            if not loose and values.get(of + "cover"):
                raise Refused("not_simulated", f"the cover of {i} is tied to its filling, this engine does loose ones")
            if loose and i not in s.cover_flat:
                raise Refused("no_panels", f"nobody says how the cloth of {i} was cut (cover_flat)")
            wanted = ["young", "poisson", *(["cover", "rub"] if loose else [])]
            if lacking := [of + k for k in wanted if not values.get(of + k) and k != "poisson" or of + k not in values]:
                raise Refused("no_material", f"nobody says what it is like: {', '.join(lacking)}")
            others = {"support", *(s.surfaces[k] for k in s.roles if k not in s.soft)}
            pairs = (f"/pairs/{'__'.join(sorted((s.surfaces[i], k)))}:friction" for k in sorted(others))
            if lacking := [name for name in pairs if name not in values]:
                raise Refused("no_friction", f"these surfaces can touch and have no value: {', '.join(lacking)}")

    def run(self, candidates: Sequence[dict[str, float]]) -> list[Rollout | None]:
        from .world import World  # Newton is only there in the container

        out = []
        for c in candidates:
            values = self.values | c
            self._check(values)
            scene = placed(self.scene, values)
            world = World(scene, values, self.settings, {i: self._cloth(scene, i) for i in scene.cover0})
            out.append(world.run())
            self.drawn = getattr(world, "cloths", {})  # the cloth itself, finer than the scene's, for `geometry.draw`
        return out

    def _cloth(self, scene: Scene, i: str) -> cover.Cloth:
        """The cloth in triangles of our own, cut once; a candidate that moves the thing takes it along."""
        base, spot, s = self.scene, pressed(self.scene), self.settings

        def length(x: np.ndarray) -> np.ndarray:
            off = x[:, :2] - spot
            least = s.fine + (s.before - s.fine) * np.clip(-off[:, 1] / 0.04, 0, 1)
            return np.clip(least + 0.11 * (np.linalg.norm(off, axis=1) - s.reach), least, max(s.coarse, s.before))

        if i not in self.cloths:
            self.cloths[i] = cover.cut(base.cover0[i], base.cover_faces[i], base.cover_flat[i], length)
        cloth = self.cloths[i]
        return dataclasses.replace(cloth, nodes=cover.along(base.cover0[i], scene.cover0[i], cloth.nodes))


def pressed(scene: Scene) -> np.ndarray:
    """(2,) m, world: the place over which something hangs that will come down; without it far away from everything."""
    for r in scene.ropes:
        return np.asarray(scene.pos0[r.body][:2], float)
    for i, role in scene.roles.items():
        if role == "driver":
            return np.asarray(scene.driver_pos[i][-1][:2], float)
        if role == "dynamic" and i in scene.pos0:
            return np.asarray(scene.pos0[i][:2], float)
    return np.array([1e3, 1e3])


def load(scene: Scene, params: Params, **settings: object) -> Simulator:
    return Simulator(scene, params, Settings(**settings))
