"""MuJoCo 4.2.0 (Apache-2.0) as an engine: `load(scene, params, **settings).run(candidates)`.

What `scene.xml` leaves open and this adapter decides:

- Contacts are explicit pairs with the friction of their two surfaces; nothing else touches. The cone is elliptic, the
  pyramidal one lets things slide 32-41 % too far off the axes.
- A box with rounded edges is the box inside it with the radius as contact margin: everything within that distance of the
  inner box, which is the same solid. One shape per block, three times as fast as two boxes and four capsules.
- A driver is a free body too heavy for anything to move. Every sample sets its pose and the velocity that takes it to
  the next one, so that it pushes and drags like the real thing; a mocap body would count as standing still.
- A pair without restitution is a stiff, critically damped spring. With restitution e, a contact turns the approach speed
  v into -e v within one step. This second model rebounds right from 0.2 on and hardly at all below 0.15, but things that
  slide on each other hop: it moves the last places of a row of dominoes by 3-12 mm.
  Keep restitution at 0 where nothing visibly bounces; `settings["restitution_model"]` of a rollout says which model ran.
- Friction always has the time constant `contact_s`. As stiff as the contact with restitution it would throw sliding things
  up (MuJoCo's cone couples the two: a leaning block slides 6 % off); softer it cannot stop a slide within an impact, and
  the domino's last blocks come to rest 2-10 mm away from a converged solution.
- Known limit: a glancing blow is about 40 % too strong. The solver lets a contact that slides part with friction x sliding
  speed, and a blow pays for that at once. No setting of MuJoCo changes it, nor does a smaller step.

One rollout per candidate, all candidates at once on `threads` threads, none inside a rollout: the same inputs give the
same bytes, alone or among others.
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
from mujoco.batch import Batch

from ...contract import Params, Refused, Rollout, Scene, geom, placed
from ...contract.artifacts import PARAM_NAME

NAME = "mujoco"
DENSITY = 1000.0  # what the masses in scene.xml stand for
DRIVER_MASS = 1000.0  # kg; a contact changes its speed by less than a ten-thousandth of the other body's
# By the end of a name. With a restitution of 1 a block that lands flat would gain speed at every bounce.
POSSIBLE = {"friction": (0.0, math.inf), "restitution": (0.0, 0.95), "density": (1e-3, math.inf)}


@dataclasses.dataclass(frozen=True)
class Settings:
    """The cheapest values that pass the checks in tests/engines and the overlap line on the domino clips."""

    dt: float = 1 / 960  # s, at most: a whole number of steps makes one sample
    contact_s: float = 0.003  # time constant of friction, and of a contact that does not bounce; at least two steps
    impratio: float = 10.0  # how much stiffer friction is than the normal force: less creep at rest
    iterations: int = 50
    tolerance: float = 1e-10


@dataclasses.dataclass
class Touch:
    """Two bodies that may touch: where their contact sensor writes, and the distance at which they do."""

    a: str
    b: str
    sensor: int
    margin: float


class Simulator:
    engine = f"{NAME}@{mujoco.__version__}"

    def __init__(self, scene: Scene, params: Params, settings: Settings, threads: int | None) -> None:
        for name, q in params.values.items():
            if q.engine not in (None, NAME):
                raise Refused("other_engine", f"{name} was fitted for {q.engine}; fit it again for {NAME}")
        self.scene, self.settings = scene, settings
        self.threads = threads or min(16, len(os.sched_getaffinity(0)))
        self.values = {name: q.value for name, q in params.values.items()}
        self.steps = math.ceil(1 / scene.record_hz / settings.dt - 1e-9)
        self.dt = 1 / scene.record_hz / self.steps
        self.dynamic = [i for i, role in scene.roles.items() if role == "dynamic"]
        self._compile()
        self._check(self.values)

    # --- the model ---------------------------------------------------------------------------------

    def _compile(self) -> None:
        spec = mujoco.MjSpec.from_file(str(self.scene.xml))
        spec.option.timestep = self.dt
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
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
        self.touches: list[Touch] = []
        for a, b in itertools.combinations(shapes, 2):
            if "dynamic" in (self.scene.roles.get(a), self.scene.roles.get(b)):
                self._pair(spec, a, b, shapes)
        self.model = spec.compile()
        # What each contact pair is called in the parameters, in the order of the model: the compiler sorts the pairs.
        bodies = self.model.geom_bodyid[np.stack([self.model.pair_geom1, self.model.pair_geom2], -1)]
        surface = {"world": "support"} | self.scene.surfaces
        self.surfaces = [
            "/pairs/" + "__".join(sorted(surface[self.model.body(b).name] for b in pair)) for pair in bodies
        ]
        self.mass, self.inertia = self.model.body_mass.copy(), self.model.body_inertia.copy()
        self.light = np.concatenate([self._dofs(i) for i in self.dynamic]) if self.dynamic else np.arange(0)

    def _shapes(self, spec: mujoco.MjSpec) -> dict[str, list[tuple[str, float]]]:
        """{body: [(geom, rounding)]}. `support` gets one more plane for every rounding there is."""
        shapes: dict[str, list[tuple[str, float]]] = {"support": [("support", 0.0)]}
        for i in self.scene.roles:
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

    def _pair(self, spec: mujoco.MjSpec, a: str, b: str, shapes: Mapping[str, list[tuple[str, float]]]) -> None:
        margins: dict[float, list[tuple[str, str]]] = {}
        for (g, r), (h, s) in itertools.product(shapes[a], shapes[b]):
            if a != "support" or r == s:
                spec.add_pair(geomname1=g, geomname2=h, condim=3, margin=r + s)
                margins.setdefault(r + s, []).append((g, h))
        body, shape = mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_GEOM
        for margin, pairs in margins.items():
            whole = [(body, "world" if a == "support" else a, b)] if len(margins) == 1 else [(shape, *p) for p in pairs]
            for kind, first, second in whole:
                self.touches.append(Touch(*sorted((a, b)), len(self.touches), margin))
                sensor = spec.add_sensor(type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=kind, objname=first)
                sensor.reftype, sensor.refname = kind, second
                sensor.intprm = [FOUND | DIST, MINDIST, 1]

    def _dofs(self, body: str) -> np.ndarray:
        start = self.model.joint(body).dofadr[0]
        return np.arange(start, start + 6)

    def _places(self, body: str) -> np.ndarray:
        start = self.model.joint(body).qposadr[0]
        return np.arange(start, start + 7)

    # --- parameters --------------------------------------------------------------------------------

    def _check(self, values: Mapping[str, float]) -> None:
        objects = set(self.scene.roles)
        surfaces = set(self.scene.surfaces.values()) | {"support"}
        for name in values:
            parts = PARAM_NAME.fullmatch(name)
            named = {parts["a"], parts["b"]} if parts and parts["a"] else {name.rpartition(":")[0].rpartition("/")[2]}
            if not parts or not named <= (surfaces if parts["a"] else objects):
                raise Refused("unknown_parameter", f"{name} means nothing in this scene")
        for name, value in values.items():
            low, high = POSSIBLE.get(name.rpartition(":")[2], (-math.inf, math.inf))
            if not (math.isfinite(value) and low <= value <= high):
                raise Refused("impossible_value", f"{name} = {value:g} is not a number from {low:g} to {high:g}")
        missing = sorted({f"{name}:friction" for name in self.surfaces} - set(values))
        if missing:
            raise Refused("no_friction", f"these surfaces can touch and have no value: {', '.join(missing)}")

    def _with(self, values: Mapping[str, float]) -> mujoco.MjModel:
        model = copy.copy(self.model)
        for k, name in enumerate(self.surfaces):
            model.pair_friction[k] = [values[f"{name}:friction"]] * 2 + [0, 0, 0]
            model.pair_solref[k], model.pair_solimp[k] = self._spring(values.get(f"{name}:restitution", 0.0))
            model.pair_solreffriction[k] = self.settings.contact_s, 1
        for i in self.dynamic:
            share = values.get(f"/objects/{i}:density", DENSITY) / DENSITY
            body = self.model.body(i).id
            model.body_mass[body], model.body_inertia[body] = self.mass[body] * share, self.inertia[body] * share
        mujoco.mj_setConst(model, mujoco.MjData(model))
        # The solver stops at a tolerance relative to this mean, which must not see the weight of the drivers.
        if len(self.light):
            model.stat.meaninertia = model.dof_M0[self.light].mean()
        return model

    def _spring(self, restitution: float) -> tuple[tuple[float, float], tuple[float, ...]]:
        """solref and solimp."""
        if restitution <= 0:
            return (self.settings.contact_s, 1.0), (0.95, 0.99, 0.0005, 0.5, 2.0)
        return (-1000.0, -(1 + restitution) / self.dt), (0.995, 0.995, 0.001, 0.5, 2.0)

    # --- running -----------------------------------------------------------------------------------

    def run(self, candidates: Sequence[dict[str, float]]) -> list[Rollout | None]:
        if not candidates:
            return []
        for c in candidates:
            self._check(self.values | c)
        values = [self.values | c for c in candidates]
        scenes = [placed(self.scene, v) for v in values]
        count = round(self.scene.duration * self.scene.record_hz) + 1
        clock = self.scene.t0 + np.arange(count) / self.scene.record_hz
        for i, t in ((i, scene.driver_t[i]) for scene in scenes for i in scene.driver_t):
            if t[0] > clock[0] + 1e-9 or t[-1] < clock[-1] - 1e-9:
                known, asked = (f"{a:.3f} to {b:.3f} s" for a, b in ((t[0], t[-1]), (clock[0], clock[-1])))
                raise Refused("driver_unknown", f"with its delay {i} is known from {known}; the run lasts from {asked}")
        batch = Batch(self.model, len(values), min(self.threads, len(values)))
        batch.set_models([self._with(v) for v in values])
        qpos, qvel = batch.bind("qpos"), batch.bind("qvel")
        for n, scene in enumerate(scenes):
            for i in self.dynamic:
                qpos[n, self._places(i)] = np.concatenate([scene.pos0[i], scene.quat0[i]])
                qvel[n, self._dofs(i)] = _velocity(scene.linvel0[i], scene.angvel0[i], scene.quat0[i])
        drivers = [(self._places(i), self._dofs(i), *_schedule(scenes, i, clock)) for i in self.scene.driver_t]
        margin = np.array([t.margin for t in self.touches])
        states = np.empty((len(values), count, self.model.nq))
        overlap = np.zeros((len(values), count))
        first = np.full((len(values), len(self.touches)), np.inf)
        record = {"sensordata": np.empty((len(values), self.steps, self.model.nsensordata))}
        found = record["sensordata"].reshape(len(values), self.steps, len(self.touches), 2)
        for k in range(count):
            for q, v, pose, speed in drivers:
                qpos[:, q], qvel[:, v] = pose[:, k], speed[:, k]
            states[:, k] = qpos
            batch.rollout(self.steps, record=("sensordata",), out=record)  # contacts of the state before each step
            touching = found[..., 0] > 0
            if touching.any():
                overlap[:, k] = np.where(touching[:, 0], margin - found[:, 0, :, 1], 0).max(-1, initial=0)
                new = touching.any(1) & np.isinf(first)
                if new.any():
                    first[new] = (clock[k] + touching.argmax(1) * self.dt)[new]
        broken = batch.warning[..., 1].any(-1) | ~np.isfinite(states).all((1, 2))
        return [
            None if broken[n] else self._result(clock, states[n], overlap[n], first[n], v) for n, v in enumerate(values)
        ]

    def _result(
        self,
        clock: np.ndarray,
        states: np.ndarray,
        overlap: np.ndarray,
        first: np.ndarray,
        values: Mapping[str, float],
    ) -> Rollout:
        pos, quat = {}, {}
        for i, role in self.scene.roles.items():
            if role == "static":
                body = self.model.body(i)
                pos[i], quat[i] = (np.tile(x, (len(clock), 1)) for x in (body.pos, body.quat))
            else:
                q = self._places(i)
                pos[i], quat[i] = states[:, q[:3]], states[:, q[3:]]
        start: dict[tuple[str, str], float] = {}
        for touch, t in zip(self.touches, first):
            start[touch.a, touch.b] = min(start.get((touch.a, touch.b), np.inf), float(t))
        contacts = [{"t": t, "a": a, "b": b} for t, a, b in sorted((t, *p) for p, t in start.items()) if t < np.inf]
        bounces = any(value > 0 for name, value in values.items() if name.endswith(":restitution"))
        settings = dataclasses.asdict(self.settings) | {
            "dt": self.dt, "integrator": "implicitfast", "cone": "elliptic", "solver": "newton", "rounding": "margin",
            "restitution_model": "second" if bounces else "none",
        }  # fmt: skip
        return Rollout(clock, pos, quat, overlap, contacts, self.engine, settings)


FOUND, DIST = (1 << int(x) for x in (mujoco.mjtConDataField.mjCONDATA_FOUND, mujoco.mjtConDataField.mjCONDATA_DIST))
MINDIST = 1  # of the matching contacts, the deepest one


def load(scene: Scene, params: Params, *, threads: int | None = None, **settings: float) -> Simulator:
    """`threads`: how many candidates run at once; the results do not depend on it."""
    return Simulator(scene, params, Settings(**settings), threads)


def _velocity(linear: np.ndarray, angular: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """A free joint wants the linear velocity in world axes and the angular one in body axes."""
    turned = np.einsum("...ji,...j->...i", geom.quat_to_mat(quat), angular)
    return np.concatenate([np.broadcast_to(linear, turned.shape), turned], -1)


def _schedule(scenes: Sequence[Scene], driver: str, clock: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, T, 7) pose of a driver at every sample and (N, T, 6) the velocity that takes it to the next one."""
    step = clock[1] - clock[0]
    made: dict[float, tuple[np.ndarray, np.ndarray]] = {}  # by the start of its series: only a delay tells them apart
    for scene in scenes:
        t = scene.driver_t[driver]
        if t[0] not in made:
            series = Rollout(t, {driver: scene.driver_pos[driver]}, {driver: scene.driver_quat[driver]})
            pos, quat = series.at(driver, np.append(clock, clock[-1] + step))
            linear = np.diff(pos, axis=0) / step
            angular = geom.quat_to_rotvec(geom.quat_mul(geom.quat_conj(quat[:-1]), quat[1:])) / step
            made[t[0]] = np.concatenate([pos, quat], -1)[:-1], np.concatenate([linear, angular], -1)
    rows = [made[scene.driver_t[driver][0]] for scene in scenes]
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])
