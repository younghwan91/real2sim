"""MuJoCo 4.2.0 (Apache-2.0) as an engine: `load(scene, params, **settings).run(candidates)`.

What `scene.xml` leaves open and this adapter decides:

- Contacts are explicit pairs with the friction of their two surfaces; nothing else touches. The cone is elliptic, the
  pyramidal one lets things slide 32-41 % too far off the axes.
- Friction and restitution are exact, by one rule for all contacts: `contact.py` corrects a lift that MuJoCo's solver
  gives to everything that slides. As the step shrinks, a row of dominoes converges to a solver with hard contacts.
- A box with rounded edges is the box inside it with the radius as contact margin: everything within that distance of
  the inner box, which is the same solid. One shape per block, three times as fast as two boxes and four capsules.
- What rolls is held back by `rolling`, see `rolling.py`.
- A driver is a free body too heavy for anything to move. Every sample sets its pose and the velocity that takes it to
  the next one, so that it pushes and drags like the real thing; a mocap body would count as standing still.

Known limits: one friction number per pair, so nothing holds better at rest than while it slides; nothing resists
turning on the spot; a blow is not handed on through bodies that touch. `settings["unsettled_share"]` says
how many steps missed their goals: none in the domino, below 2 % with a friction of 3, and beyond 5 % a run counts as
broken. A single run of a row of dominoes is luck to some millimetres, with an exact solver too, because a hair
decides which block hits which first: compare means over scattered starts.

A scene with soft things or ropes goes to `soft.py`, which builds on this class and says what is different there.

One rollout per candidate. Many candidates are shared out to `threads` processes, which all simulators have in common
and which stay ready for the next call. The same inputs give the same bytes, alone or among others.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import math
import os
from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from ...contract import Params, Refused, Rollout, Scene, geom, only_simulated, placed
from ...contract.artifacts import PARAM_NAME
from . import contact, helpers
from .rolling import Brake

NAME = "mujoco"
DENSITY = 1000.0  # what the masses in scene.xml stand for
DRIVER_MASS = 1000.0  # kg; a contact changes its speed by less than a ten-thousandth of the other body's
SHARE = 8  # fewer candidates than this are not worth a process of their own
UNSETTLED = 0.05  # of the steps of a run: with more that miss their goals it counts as broken
# By the end of a name. With a restitution of 1 a block that lands flat would gain speed at every bounce.
POSSIBLE = {
    "friction": (0.0, math.inf), "restitution": (0.0, 0.95), "rolling": (0.0, math.inf), "density": (1e-3, math.inf),
    "young": (1e-3, math.inf), "poisson": (0.0, 0.45), "exponent": (0.0, 10.0), "loss": (0.0, 1.0),
    "cover": (0.0, math.inf), "bending": (0.0, math.inf), "let_go": (0.0, 0.99), "tension": (0.0, 1.0),
    "slack": (0.0, 1.0), "stretch": (1.0, 5.0), "leads": (0.0, math.inf),
}  # fmt: skip


@dataclasses.dataclass(frozen=True)
class Settings:
    """The cheapest values that pass the checks in tests/engines and the overlap line on the domino clips."""

    dt: float = 1 / 960  # s, at most: a whole number of steps makes one sample
    give: float = 0.01  # share of an approach that one step leaves over; it spreads a load over the corners of a box
    impratio: float = 10.0  # how much stiffer friction is than the normal force: less creep at rest
    iterations: int = 50
    tolerance: float = 1e-10


class Simulator:
    engine = f"{NAME}@{mujoco.__version__}"
    # What it computes with, see `contract.only_simulated`.
    reads: tuple[str, ...] = ("friction", "restitution", "rolling", "density", "lean_x", "lean_y")

    def __init__(self, scene: Scene, params: Params, settings: Settings, threads: int | None) -> None:
        for name, q in params.values.items():
            if q.engine not in (None, NAME):
                raise Refused("other_engine", f"{name} was fitted for {q.engine}; fit it again for {NAME}")
        self.scene, self.params, self.settings = scene, params, settings
        self.threads = threads or min(16, len(os.sched_getaffinity(0)))
        self.values = {name: q.value for name, q in params.values.items()}
        self.steps, self.dt = self._pace(settings.dt)
        self.rigid = {i: role for i, role in scene.roles.items() if i not in scene.soft}
        self.dynamic = [i for i, role in self.rigid.items() if role == "dynamic"]
        self._compile()
        self._check(self.values)

    def _pace(self, dt: float) -> tuple[int, float]:
        """Steps per sample, and s per step."""
        steps = math.ceil(1 / self.scene.record_hz / dt - 1e-9)
        return steps, 1 / self.scene.record_hz / steps

    # --- the model ---------------------------------------------------------------------------------

    def _compile(self) -> None:
        spec = mujoco.MjSpec.from_file(str(self.scene.xml))
        spec.option.timestep = self.dt
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = self.settings.impratio
        spec.option.iterations = self.settings.iterations
        spec.option.tolerance = self.settings.tolerance
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        for i in self.scene.driver_t:
            body = spec.body(i)
            body.mocap = False
            body.add_freejoint(name=i)
            body.explicitinertial, body.gravcomp = True, 1
            body.mass, body.inertia = DRIVER_MASS, [DRIVER_MASS] * 3
        shapes = self._shapes(spec)
        for a, b in itertools.combinations(shapes, 2):
            if "dynamic" in (self.rigid.get(a), self.rigid.get(b)):
                for (g, r), (other, s) in itertools.product(shapes[a], shapes[b]):
                    if a != "support" or r == s:
                        spec.add_pair(geomname1=g, geomname2=other, condim=3, margin=r + s + contact.NEAR)
        self._add(spec)
        self.model = spec.compile()
        # What each contact pair is called in the parameters, in the order of the model: the compiler sorts the pairs.
        bodies = self.model.geom_bodyid[np.stack([self.model.pair_geom1, self.model.pair_geom2], -1)]
        surface = {"world": "support"} | self.scene.surfaces
        self.surfaces = [
            "/pairs/" + "__".join(sorted(surface[self.model.body(b).name] for b in pair)) for pair in bodies
        ]
        self.needed = list(self.surfaces)  # what must have a friction
        self.mass, self.inertia = self.model.body_mass.copy(), self.model.body_inertia.copy()
        self.light = np.concatenate([self._dofs(i) for i in self.dynamic]) if self.dynamic else np.arange(0)

    def _add(self, spec: mujoco.MjSpec) -> None:
        """For what is not in scene.xml."""

    def _shapes(self, spec: mujoco.MjSpec) -> dict[str, list[tuple[str, float]]]:
        """{body: [(geom, rounding)]}. `support` gets one more plane for every rounding there is."""
        shapes: dict[str, list[tuple[str, float]]] = {"support": [("support", 0.0)]}
        for i in self.rigid:
            shapes[i] = []
            for k, g in enumerate(spec.body(i).geoms):
                g.name = g.name or f"{i}/{k}"
                radius = float(g.userdata[0]) if g.type == mujoco.mjtGeom.mjGEOM_BOX and len(g.userdata) else 0.0
                g.size = [s - radius if radius else s for s in g.size]
                shapes[i].append((g.name, radius))
        # MuJoCo puts a contact halfway between the two shapes. A plane lowered by the radius brings it to the surface.
        for radius in sorted({r for parts in shapes.values() for _, r in parts if r}):
            plane = spec.worldbody.add_geom(name=f"support/{radius:.9g}", type=mujoco.mjtGeom.mjGEOM_PLANE)
            plane.size, plane.pos = [0, 0, 1], [0, 0, -radius]
            shapes["support"].append((plane.name, radius))
        for g in spec.geoms:
            g.contype = g.conaffinity = 0  # only explicit pairs touch
        return shapes

    def _dofs(self, body: str) -> np.ndarray:
        start = self.model.joint(body).dofadr[0]
        return np.arange(start, start + 6)

    def _places(self, body: str) -> np.ndarray:
        start = self.model.joint(body).qposadr[0]
        return np.arange(start, start + 7)

    # --- parameters --------------------------------------------------------------------------------

    def _check(self, values: Mapping[str, float]) -> None:
        known = {
            "objects": set(self.scene.roles),
            "drivers": set(self.scene.driver_t),
            "pairs": set(self.scene.surfaces.values()) | {"support"},
            "tables": {"support"},
            "materials": {what.material for what in self.scene.soft.values()},
            "ropes": {rope.id for rope in self.scene.ropes},
        }
        for name in values:
            parts = PARAM_NAME.fullmatch(name)
            named = {parts["a"], parts["b"]} if parts and parts["a"] else {name.rpartition(":")[0].rpartition("/")[2]}
            if not parts or not named <= known[name.split("/")[1]]:
                raise Refused("unknown_parameter", f"{name} means nothing in this scene")
        for name, value in values.items():
            low, high = POSSIBLE.get(name.rpartition(":")[2], (-math.inf, math.inf))
            if not (math.isfinite(value) and low <= value <= high):
                raise Refused("impossible_value", f"{name} = {value:g} is not a number from {low:g} to {high:g}")
        only_simulated(self.scene, values, self.reads)
        missing = sorted({f"{name}:friction" for name in self.needed} - set(values))
        if missing:
            raise Refused("no_friction", f"these surfaces can touch and have no value: {', '.join(missing)}")

    def _with(self, values: Mapping[str, float]) -> mujoco.MjModel:
        model = copy.copy(self.model)
        for k, name in enumerate(self.surfaces):
            others = (values.get(f"{name}:{kind}", 0.0) for kind in ("restitution", "rolling"))
            model.pair_friction[k] = contact.surface(values[f"{name}:friction"], *others)
        model.pair_solimp[:, :2] = 1 - self.settings.give
        lean = [values.get(f"/tables/support:lean_{axis}", 0.0) for axis in "xy"]
        model.opt.gravity = self.model.opt.gravity - self.model.opt.gravity[2] * np.array([*lean, 0.0])
        for i in self.dynamic:
            share = values.get(f"/objects/{i}:density", DENSITY) / DENSITY
            body = self.model.body(i).id
            model.body_mass[body], model.body_inertia[body] = self.mass[body] * share, self.inertia[body] * share
        self._fill(model, values)
        mujoco.mj_setConst(model, mujoco.MjData(model))
        # The solver stops at a tolerance relative to this mean, which must not see the weight of the drivers.
        if len(self.light):
            model.stat.meaninertia = model.dof_M0[self.light].mean()
        return model

    def _fill(self, model: mujoco.MjModel, values: Mapping[str, float]) -> None:
        """For what `_add` has put there."""

    # --- running -----------------------------------------------------------------------------------

    def run(self, candidates: Sequence[dict[str, float]]) -> list[Rollout | None]:
        if not candidates:
            return []
        for c in candidates:
            self._check(self.values | c)
        jobs = [(v, placed(self.scene, v)) for v in (self.values | c for c in candidates)]
        clock = self._clock()
        for i, t in ((i, scene.driver_t[i]) for _, scene in jobs for i in scene.driver_t):
            if t[0] > clock[0] + 1e-9 or t[-1] < clock[-1] - 1e-9:
                known, asked = (f"{a:.3f} to {b:.3f} s" for a, b in ((t[0], t[-1]), (clock[0], clock[-1])))
                raise Refused("driver_unknown", f"with its delay {i} is known from {known}; the run lasts from {asked}")
        count = min(self.threads, len(jobs) // SHARE)
        return helpers.run(count, self._all, jobs) if count > 1 else self._all(jobs)

    def _clock(self) -> np.ndarray:
        count = round(self.scene.duration * self.scene.record_hz) + 1
        return self.scene.t0 + np.arange(count) / self.scene.record_hz

    def _all(self, jobs: Sequence[tuple[dict[str, float], Scene]]) -> list[Rollout | None]:
        return [self._one(values, scene) for values, scene in jobs]

    def _one(self, values: Mapping[str, float], scene: Scene) -> Rollout | None:
        model, clock = self._with(values), self._clock()
        data = mujoco.MjData(model)
        for i in self.dynamic:
            data.qpos[self._places(i)] = np.concatenate([scene.pos0[i], scene.quat0[i]])
            data.qvel[self._dofs(i)] = _velocity(scene.linvel0[i], scene.angvel0[i], scene.quat0[i])
        drivers = [(self._places(i), self._dofs(i), *_schedule(scene, i, clock)) for i in scene.driver_t]
        states, overlap = np.empty((len(clock), model.nq)), np.zeros(len(clock))
        brake = Brake(model) if model.pair_friction[:, 3].any() else None
        first, seen, unsettled = {}, set(), 0
        for k, t in enumerate(clock):
            for places, dofs, pose, speed in drivers:
                data.qpos[places], data.qvel[dofs] = pose[k], speed[k]
            states[k] = data.qpos
            for n in range(self.steps):
                gap, force, settled = contact.step(model, data, brake)
                unsettled += not settled
                if not len(gap):
                    continue
                if n == 0:
                    overlap[k] = max(0.0, -gap.min())
                touching = data.contact.geom[force > 0]
                if touching.tobytes() not in seen:
                    seen.add(touching.tobytes())
                    for pair in model.geom_bodyid[touching].tolist():
                        first.setdefault(tuple(sorted(pair)), t + n * self.dt)
        share = unsettled / (len(clock) * self.steps)
        if not np.isfinite(states).all() or share > UNSETTLED:
            return None
        return self._result(clock, states, overlap, first, share)

    def _result(
        self,
        clock: np.ndarray,
        states: np.ndarray,
        overlap: np.ndarray,
        first: Mapping[tuple[int, int], float],
        unsettled: float,
    ) -> Rollout:
        pos, quat = {}, {}
        for i, role in self.rigid.items():
            if role == "static":
                body = self.model.body(i)
                pos[i], quat[i] = (np.tile(x, (len(clock), 1)) for x in (body.pos, body.quat))
            else:
                q = self._places(i)
                pos[i], quat[i] = states[:, q[:3]], states[:, q[3:]]
        names = ["support", *(self.model.body(k).name for k in range(1, self.model.nbody))]
        contacts = [
            {"t": float(t), **dict(zip("ab", sorted(names[k] for k in pair)))}
            for pair, t in sorted(first.items(), key=lambda item: (item[1], item[0]))
        ]
        settings = dataclasses.asdict(self.settings) | {
            "dt": self.dt, "integrator": "euler", "cone": "elliptic", "solver": "newton", "rounding": "margin",
            "contacts": "exact friction and restitution", "unsettled_share": round(unsettled, 5),
        }  # fmt: skip
        return Rollout(clock, pos, quat, overlap, contacts, self.engine, settings)


def load(scene: Scene, params: Params, *, threads: int | None = None, **settings: float) -> Simulator:
    """`threads`: how many candidates run at once; the results do not depend on it."""
    if scene.soft or scene.ropes:
        from .soft import SoftSettings, SoftSimulator

        return SoftSimulator(scene, params, SoftSettings(**settings), threads)
    return Simulator(scene, params, Settings(**settings), threads)


def _velocity(linear: np.ndarray, angular: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """A free joint wants the linear velocity in world axes and the angular one in body axes."""
    turned = np.einsum("...ji,...j->...i", geom.quat_to_mat(quat), angular)
    return np.concatenate([np.broadcast_to(linear, turned.shape), turned], -1)


def _schedule(scene: Scene, driver: str, clock: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 7) pose of a driver at every sample and (T, 6) the velocity that takes it to the next one."""
    step = clock[1] - clock[0]
    series = Rollout(scene.driver_t[driver], {driver: scene.driver_pos[driver]}, {driver: scene.driver_quat[driver]})
    pos, quat = series.at(driver, np.append(clock, clock[-1] + step))
    linear = np.diff(pos, axis=0) / step
    angular = geom.quat_to_rotvec(geom.quat_mul(geom.quat_conj(quat[:-1]), quat[1:])) / step
    return np.concatenate([pos, quat], -1)[:-1], np.concatenate([linear, angular], -1)
