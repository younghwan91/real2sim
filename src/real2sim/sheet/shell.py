"""A hand lays a sheet of paper or card on things that do not move: `load(scene, params).run(candidates)`, with MuJoCo 4.2.0 (Apache-2.0).

- **The sheet** is MuJoCo's own flex of triangles, stretching and bending (Crouzeix-Raviart triangles, Quaglino 2012). It bends a strip as
  the heavy elastica does, also over an edge, a cylinder and a table: tests/sheet.
- **It runs on its own**, not beside a soft pillow: a sheet is a million times stiffer along than across, and conjugate gradients, which
  carry the pillow, do not find its balance. Newton's method does.
- **The start.** The sheet hangs still as it is seen at t0. So it has a small curl without load, which `_curl` finds for the numbers of
  each candidate.
- **The hand** is a driver, and the nodes of the patch that bears its name move with it. It goes its way until the sheet first touches
  something. From then on it goes down at the pace of its way and is led sideways by the sheet, at `/drivers/<id>:leads` metres a second for
  every newton. It slows down over the last `slow` metres and stops when its shape stands `gap` above what lies below. Without that number
  it goes its way like a machine, and crumples the sheet.

Not done: two sheets that touch each other, a sheet that touches itself, rigid things that move, ropes. The first two are not looked for,
the others refused.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping, Sequence
from typing import Any

import mujoco
import numpy as np

from ..contract import Params, Refused, Rollout, Scene, geom, mesh
from ..engines.mujoco import DENSITY, DRIVER_MASS, Simulator, _schedule

TOUCH = 2  # contact bit of sheets and of what they touch
PUSH, STOP = 20.0, 100.0  # of contacts, in units of the step: an overlap goes within some 5 steps and nothing bounces
CLOSE = 1e-4  # m; how far from where it is seen a sheet may hang at the start
LOOKS = 8  # steps from one look at how much way is left for the hand to the next
SLOWEST = 0.1  # share of its pace with which it goes the last bit, or it would never arrive
ABOVE = 0.02  # m; it looks down from this far above the corners of its shape
SOLID = np.array([1, 1, 1, 1, 1, 0], np.uint8)  # groups of shapes it sees: all but its own, which are in the last one
# Young's modulus Pa, thickness m and Poisson's ratio of the plate that MuJoCo computes with
Numbers = tuple[float, float, float]


@dataclasses.dataclass(frozen=True)
class ShellSettings:
    dt: float = 1 / 240  # s, at most
    give: float = 0.01  # share of the force of a contact that MuJoCo turns into softness
    impratio: float = 10.0
    iterations: int = 50
    tolerance: float = 1e-7
    damping: float = 0.002  # s, of the sheet's own bending
    air: float = 0.3  # 1/s, how fast still air stops a sheet that swings
    hand: float = 0.2  # kg, what the sheet has to move when it leads the hand
    slow: float = 0.015  # m
    gap: float = 0.001  # m


class ShellSimulator(Simulator):
    reads = ("friction", "density", "young", "poisson", "bending", "leads")

    def _pace(self, dt: float) -> tuple[int, float]:
        """A whole number of steps lies between two samples of the nodes."""
        return 1, 1 / self.scene.soft_hz / np.ceil(1 / self.scene.soft_hz / dt - 1e-9)

    # --- the model ---------------------------------------------------------------------------------

    def _compile(self) -> None:
        self.plates = {i: self._plate(i, self.values) for i in self.scene.soft}
        super()._compile()
        surfaces = self.scene.surfaces
        paper, others = {surfaces[i] for i in self.scene.soft}, {surfaces[i] for i in self._still()} | {"support"}
        self.needed += ["/pairs/" + "__".join(sorted(pair)) for pair in itertools.product(paper, others)]
        self.light = np.flatnonzero(self.model.body_mass[self.model.dof_bodyid] < 1)
        self.curls: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}

    def _still(self) -> list[str]:
        return [i for i, role in self.rigid.items() if role == "static"]

    def _plate(self, i: str, values: Mapping[str, float]) -> Numbers:
        """The even plate that stretches and bends as the material does: paper bends less than its thickness says."""
        what = self.scene.soft[i]
        young, poisson = (values.get(f"/materials/{what.material}:{k}", 1.0) for k in ("young", "poisson"))
        poisson = min(poisson, 0.45)
        own = young * what.thickness**3 / 12 / (1 - poisson**2)
        thickness = what.thickness * np.sqrt(values.get(f"/materials/{what.material}:bending", own) / own)
        return young * what.thickness / thickness, thickness, poisson

    def _add(self, spec: mujoco.MjSpec) -> None:
        scene, option, settings = self.scene, spec.option, self.settings
        if odd := [i for i, what in scene.soft.items() if what.kind != "sheet"]:
            raise Refused("not_a_sheet", f"{', '.join(odd)}: this engine only bends sheets")
        if self.dynamic or scene.ropes:
            raise Refused(
                "things_move", "beside a sheet this engine has drivers and things that stand still, no others"
            )
        option.integrator, option.solver = mujoco.mjtIntegrator.mjINT_DISCRETE, mujoco.mjtSolver.mjSOL_NEWTON
        table = spec.worldbody.add_geom(name="support/sheet", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])
        for g in (table, *(g for i in self._still() for g in spec.body(i).geoms)):
            g.contype, g.conaffinity, g.priority, g.condim = 0, TOUCH, 1, 3
            g.margin = float(g.userdata[0]) if g.type == mujoco.mjtGeom.mjGEOM_BOX and len(g.userdata) else 0.0
        for i in scene.driver_t:
            self._jaws(spec, i)
        for i, what in scene.soft.items():
            held = {n: hand for hand, patch in what.patches.items() if hand in scene.driver_t for n in patch}
            _sheet(
                spec, i, scene.soft0[i], scene.cells[i], self.plates[i], what.thickness, settings.damping, held, scene
            )

    def _jaws(self, spec: mujoco.MjSpec, hand: str) -> None:
        """The part of a hand that holds the sheet and may be led sideways. It carries the shape by which the hand sees how much way is
        left, and touches nothing."""
        body, shapes = spec.body(hand), []
        for g in body.geoms:
            round_edge = float(g.userdata[0]) if g.type == mujoco.mjtGeom.mjGEOM_BOX and len(g.userdata) else 0.0
            shapes.append((g.type, [x + round_edge for x in g.size], list(g.pos), list(g.quat), g.meshname))
            g.group = 5
        jaws = body.add_body(name=f"{hand}/jaws")
        jaws.explicitinertial, jaws.gravcomp, jaws.mass = True, 1, self.settings.hand
        jaws.ipos, jaws.inertia = [0, 0, 0], [1e-3] * 3
        turn = geom.quat_to_mat(np.array(body.quat))
        for n in range(2):  # sideways in the world, as the hand stands at the start
            jaws.add_joint(name=f"{hand}/led{n}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=turn[n])
        for n, (kind, size, pos, quat, shape) in enumerate(shapes):
            jaws.add_geom(name=f"{hand}/shape{n}", type=kind, size=size, pos=pos, quat=quat, meshname=shape,
                          contype=0, conaffinity=0, mass=0, group=5)  # fmt: skip

    def _check(self, values: Mapping[str, float]) -> None:
        super()._check(values)
        for i, what in self.scene.soft.items():
            if lacking := [k for k in ("young", "poisson") if f"/materials/{what.material}:{k}" not in values]:
                raise Refused("no_material", f"nobody says the {' and the '.join(lacking)} of {i}")
            if moved := [k for k in ("dx", "dy", "dyaw") if values.get(f"/objects/{i}:{k}")]:
                raise Refused(
                    "held_sheet", f"{i} starts where its hand holds it, {' and '.join(moved)} would tear it off"
                )

    def _with(self, values: Mapping[str, float]) -> mujoco.MjModel:
        if any(self._plate(i, values) != plate for i, plate in self.plates.items()):
            own, self.values = self.values, dict(values)
            self._compile()
            self.values = own
        return super()._with(values)

    def _fill(self, model: mujoco.MjModel, values: Mapping[str, float]) -> None:
        model.geom_solref[:] = model.flex_solref[:] = [-PUSH / self.dt**2, -STOP / self.dt]
        model.geom_solimp[:, :2] = model.flex_solimp[:, :2] = 1 - self.settings.give
        surface = {"world": "support"} | self.scene.surfaces
        for i in self.scene.soft:
            for g in np.flatnonzero(model.geom_conaffinity == TOUCH):
                pair = "__".join(sorted((surface[i], surface[model.body(model.geom_bodyid[g]).name])))
                model.geom_friction[g, 0] = values[f"/pairs/{pair}:friction"]
            Sheet(self, model, i, values).fill(model)
        for hand in self.scene.driver_t:
            leads = _leads(hand, values)
            for n in range(2):  # what it takes to push it sideways by a metre a second, N
                model.dof_damping[model.joint(f"{hand}/led{n}").dofadr[0]] = 1 / leads if leads else DRIVER_MASS

    # --- running -----------------------------------------------------------------------------------

    def _one(self, values: Mapping[str, float], scene: Scene) -> Rollout | None:
        model, clock = self._with(values), self._clock()
        times = scene.t0 + np.arange(int(np.ceil((clock[-1] - clock[0]) / self.dt - 1e-9)) + 1) * self.dt
        data, every = mujoco.MjData(model), round(1 / scene.soft_hz / self.dt)
        sheets = [Sheet(self, model, i, values) for i in scene.soft]
        hands = [Hand(self, model, scene, i, times, _leads(i, values)) for i in scene.driver_t]
        for sheet in sheets:
            for hand in hands:
                data.qvel[sheet.dofs] = hand.speed[0, :3]
        poses, pushes = np.empty((len(times), len(hands), 7)), np.zeros((len(times), len(hands), 3))
        nodes: dict[str, list[np.ndarray]] = {sheet.name: [] for sheet in sheets}
        overlap, squeeze, first = np.zeros(len(times)), np.ones(len(times)), {}
        names = [*(model.body(b).name for b in range(model.nbody)), *scene.soft]
        for k, t in enumerate(times):
            for n, hand in enumerate(hands):
                poses[k, n] = hand.move(data, k, bool(first))
            for sheet in sheets:
                here = sheet.nodes(data)
                squeeze[k] = min(squeeze[k], (mesh.sizes(here, sheet.cells) / sheet.areas).min())
                if k % every == 0:
                    nodes[sheet.name].append(here.astype(np.float32))
                data.qfrc_applied[sheet.dofs] = -self.settings.air * sheet.mass[:, None] * data.qvel[sheet.dofs]
            mujoco.mj_step(model, data)
            for n, hand in enumerate(hands):
                pushes[k, n] = hand.push(data)
            if not np.isfinite(data.qpos).all():
                return None
            touch = data.contact
            if data.ncon:
                overlap[k] = max(0.0, -touch.dist.min())
                who = np.where(touch.geom >= 0, model.geom_bodyid[touch.geom], model.nbody + touch.flex)
                for pair in np.unique(who[touch.dist < 0], axis=0):
                    first.setdefault(tuple(sorted("support" if x == 0 else names[x] for x in pair)), float(t))
        return self._told(clock, times, scene, sheets, hands, poses, pushes, nodes, overlap, squeeze, first)

    def _told(
        self,
        clock: np.ndarray,
        times: np.ndarray,
        scene: Scene,
        sheets: Sequence[Sheet],
        hands: Sequence[Hand],
        poses: np.ndarray,
        pushes: np.ndarray,
        nodes: Mapping[str, list[np.ndarray]],
        overlap: np.ndarray,
        squeeze: np.ndarray,
        first: Mapping[tuple[str, str], float],
    ) -> Rollout:
        between = lambda x: np.apply_along_axis(lambda one: np.interp(clock, times, one), 0, x)
        pos, quat = {}, {}
        for i in self._still():
            body = self.model.body(i)
            pos[i], quat[i] = (np.tile(x, (len(clock), 1)) for x in (body.pos, body.quat))
        for n, i in enumerate(scene.driver_t):
            pos[i], turn = between(poses[:, n, :3]), between(poses[:, n, 3:])
            quat[i] = turn / np.linalg.norm(turn, axis=1, keepdims=True)
        count = int((clock[-1] - clock[0]) * scene.soft_hz + 1e-6) + 1
        settings = dataclasses.asdict(self.settings) | {
            "dt": self.dt, "integrator": "discrete", "solver": "newton", "cone": "elliptic", "contacts": "mujoco",
            "touches_itself": False, "support": "endless" if scene.support else "as given",
            "leads": {i: hand.leads for i, hand in zip(scene.driver_t, hands)},
            "driver_force": "all that the sheet puts on the hand, 0.5 N of noise while it moves",
        }  # fmt: skip
        contacts = [{"t": t, "a": a, "b": b} for (a, b), t in sorted(first.items(), key=lambda item: item[1])]
        return Rollout(
            clock, pos, quat, between(overlap), contacts, self.engine, settings,
            soft_t=scene.t0 + np.arange(count) / scene.soft_hz,
            soft={i: np.stack(series[:count]) for i, series in nodes.items()},
            unloaded={sheet.name: sheet.unloaded for sheet in sheets},
            squeeze=between(squeeze),
            driver_force={i: between(pushes[:, n]) for n, i in enumerate(scene.driver_t)},
        )  # fmt: skip

    def _curl(self, i: str, values: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
        """The sheet without load, (N, 3) m, and its angle at every edge: such that it hangs still where it is seen, held as it is."""
        density = values.get(f"/objects/{i}:density", DENSITY)
        key = i, density, *self.plates[i]
        if key not in self.curls:
            scene, what = self.scene, self.scene.soft[i]
            held = sorted({n for hand, patch in what.patches.items() if hand in scene.driver_t for n in patch})
            self.curls[key] = curl(scene.soft0[i], scene.cells[i], self.plates[i], density * what.thickness, held)
        return self.curls[key]


class Sheet:
    """One sheet in one model."""

    def __init__(
        self, simulator: ShellSimulator, model: mujoco.MjModel, name: str, values: Mapping[str, float]
    ) -> None:
        scene = simulator.scene
        self.name, self.cells, self.what = name, np.asarray(scene.cells[name], int), scene.soft[name]
        self.density = values.get(f"/objects/{name}:density", DENSITY)
        self.flex = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
        first = model.flex_vertadr[self.flex]
        bodies, self.local = model.flex_vertbodyid[first : first + len(scene.soft0[name])], model.flex_vert[first:]
        self.own = np.array([model.body(b).name.startswith(f"{name}/") for b in bodies])
        joints = model.body_jntadr[bodies[self.own]][:, None] + np.arange(3)
        self.bodies, self.places, self.dofs = bodies[self.own], model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.home = model.body_pos[self.bodies]
        self.areas = mesh.sizes(scene.soft0[name], self.cells)
        shares = np.bincount(self.cells.ravel(), np.repeat(self.areas / 3, 3)) * self.what.thickness * self.density
        self.mass = shares[self.own]
        self.holders = [
            (np.flatnonzero(bodies == b), Led(model, model.body(b).name.partition("/")[0]))
            for b in set(bodies[~self.own])
        ]
        self.unloaded, self.angles = simulator._curl(name, values)

    def fill(self, model: mujoco.MjModel) -> None:
        model.body_mass[self.bodies], model.body_inertia[self.bodies] = self.mass, self.mass[:, None] * 1e-5
        start = model.flex_bendingadr[self.flex]
        model.flex_bending[start : start + len(self.angles)] = self.angles

    def nodes(self, data: mujoco.MjData) -> np.ndarray:
        out = np.empty((len(self.own), 3))
        out[self.own] = self.home + data.qpos[self.places]
        for which, led in self.holders:
            pos, quat = led.pose(data)
            out[which] = pos + self.local[which] @ geom.quat_to_mat(quat).T
        return out


class Led:
    """Where the part of a hand is that may be led sideways."""

    def __init__(self, model: mujoco.MjModel, hand: str) -> None:
        self.place, self.dof = model.joint(hand).qposadr[0], model.joint(hand).dofadr[0]
        joints = [model.joint(f"{hand}/led{n}") for n in range(2)]
        self.led, self.led_dofs = [j.qposadr[0] for j in joints], [j.dofadr[0] for j in joints]
        self.axes = np.array([j.axis for j in joints])

    def pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        pos, quat = np.split(data.qpos[self.place : self.place + 7].copy(), [3])
        return pos + geom.quat_to_mat(quat) @ (data.qpos[self.led] @ self.axes), quat


class Hand(Led):
    """A driver during one run."""

    def __init__(
        self, simulator: ShellSimulator, model: mujoco.MjModel, scene: Scene, name: str, times: np.ndarray, leads: float
    ) -> None:
        super().__init__(model, name)
        self.model, self.settings, self.leads = model, simulator.settings, leads
        self.way, self.speed = _schedule(scene, name, times)
        self.step, self.high, self.left = simulator.dt, 0.0, np.inf  # high: above the place on its way
        jaws = model.body(f"{name}/jaws").id
        self.shapes = np.flatnonzero(model.geom_bodyid == jaws)
        self.corners = np.array(list(itertools.product((-1, 1), repeat=3)))

    def move(self, data: mujoco.MjData, k: int, touched: bool) -> np.ndarray:
        """Puts the hand where it is at step k and gives it the speed to its next place. Returns its pose."""
        speed, led = self.speed[k].copy(), touched and self.leads > 0
        if led:
            if k % LOOKS == 0:
                self.left = self._way_left(data)
            down = min(speed[2], 0.0) * self.step
            pace = float(np.clip(self.left / self.settings.slow, SLOWEST, 1)) if self.left > 0 else 0.0
            speed[2] *= pace
            self.left += down * pace
        else:
            data.qpos[self.led] = data.qvel[self.led_dofs] = 0
        data.qpos[self.place : self.place + 7] = self.way[k] + [0, 0, self.high, 0, 0, 0, 0]
        data.qvel[self.dof : self.dof + 6] = speed
        self.high += (speed[2] - self.speed[k, 2]) * self.step
        return np.concatenate(self.pose(data))

    def push(self, data: mujoco.MjData) -> np.ndarray:
        """(3,) N, how the sheet pushes it."""
        dofs = slice(self.dof, self.dof + 3)
        return data.qfrc_spring[dofs] + data.qfrc_constraint[dofs]

    def _way_left(self, data: mujoco.MjData) -> float:
        """m, straight down from the corners of its shape to what lies below."""
        left, hit = np.inf, np.zeros(1, np.int32)
        for g in self.shapes:
            for corner in self.corners * self.model.geom_aabb[g, 3:]:
                place = data.geom_xpos[g] + data.geom_xmat[g].reshape(3, 3) @ (self.model.geom_aabb[g, :3] + corner)
                above = place + [0, 0, ABOVE]
                far = mujoco.mj_ray(self.model, data, above, np.array([0, 0, -1.0]), SOLID, 1, -1, hit)
                left = min(left, far - ABOVE if far >= 0 else np.inf)
        return left - self.settings.gap


def _leads(hand: str, values: Mapping[str, float]) -> float:
    """m/s for a newton, how fast the sheet leads it sideways; 0: it goes its way like a machine, sideways and down."""
    return values.get(f"/drivers/{hand}:leads", 0.0)


def curl(
    seen: np.ndarray, cells: np.ndarray, plate: Numbers, weight: float, held: Sequence[int], rounds: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) m, a sheet without load that hangs still as `seen` when some of its nodes are held, and its angle at every edge as MuJoCo
    counts it. `weight`: kg/m^2. A sheet that nobody holds is taken as it is."""
    spec = mujoco.MjSpec()
    option = spec.option
    # In long steps nothing swings and every node goes to where the forces balance.
    option.timestep, option.tolerance = 0.05, 1e-9
    option.integrator, option.solver = mujoco.mjtIntegrator.mjINT_DISCRETE, mujoco.mjtSolver.mjSOL_NEWTON
    mass = np.bincount(cells.ravel(), np.repeat(mesh.sizes(seen, cells) / 3, 3)) * weight
    _sheet(spec, "sheet", seen, cells, plate, plate[1], 0.0, dict.fromkeys(held, ""), None, mass)
    model = spec.compile()
    data, free = mujoco.MjData(model), np.setdiff1d(np.arange(len(seen)), held)
    wanted = edge_angles(model, seen)
    if not len(held):
        return seen, wanted
    angles = wanted.copy()
    for _ in range(rounds):
        hangs = _rest(model, data, seen, free, angles)
        if np.linalg.norm(hangs - seen, axis=1).max() < CLOSE:
            model.opt.gravity[:] = 0
            return _rest(model, data, seen, free, angles), angles
        angles += wanted - edge_angles(model, hangs)
    raise Refused("too_soft_to_hang", "no shape without load was found with which the sheet would hang as it is seen")


def _rest(
    model: mujoco.MjModel, data: mujoco.MjData, seen: np.ndarray, free: np.ndarray, angles: np.ndarray
) -> np.ndarray:
    """(N, 3) m, where the nodes come to rest when these are the angles without load."""
    model.flex_bending[: len(angles)] = angles
    mujoco.mj_resetData(model, data)
    for _ in range(100):
        mujoco.mj_step(model, data)
    out = seen.copy()
    out[free] += data.qpos.reshape(-1, 3)
    return out


def edge_angles(model: mujoco.MjModel, nodes: np.ndarray) -> np.ndarray:
    """(E,) rad, by how much a sheet is bent at each edge, 0 at its rim, with MuJoCo's sign."""
    edges, flap = model.flex_edge[: model.nflexedge], model.flex_edgeflap[: model.nflexedge]
    inside = (flap >= 0).all(1)
    a, b, c, d = (nodes[x] for x in (*edges[inside].T, *flap[inside].T))
    along, one, two = b - a, np.cross(b - a, c - a), np.cross(d - a, b - a)
    out = np.zeros(len(edges))
    sine = (np.cross(one, two) * along).sum(1) / np.linalg.norm(along, axis=1)
    out[inside] = np.arctan2(sine, (one * two).sum(1))
    return out


def _sheet(
    spec: mujoco.MjSpec,
    name: str,
    nodes: np.ndarray,
    cells: np.ndarray,
    plate: Numbers,
    thickness: float,
    damping: float,
    held: Mapping[int, str],
    scene: Scene | None,
    mass: np.ndarray | None = None,
) -> None:
    """Every node a body with three slides; a held one is a place on the jaws of its hand, or stands still when there is no scene."""
    bodies, local = [], np.zeros_like(nodes)
    for k, place in enumerate(nodes):
        if k in held and scene:
            hand = held[k]
            start = Rollout(scene.driver_t[hand], {hand: scene.driver_pos[hand]}, {hand: scene.driver_quat[hand]})
            pos, quat = start.at(hand, scene.t0)
            bodies.append(f"{hand}/jaws")
            local[k] = (place - pos) @ geom.quat_to_mat(quat)
            continue
        body = spec.worldbody.add_body(name=f"{name}/{k}", pos=place)
        bodies.append(body.name)
        if k in held:
            continue
        for axis in np.eye(3):
            body.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
        own = 1e-4 if mass is None else float(mass[k])
        # Without `ipos` MuJoCo puts the centre of mass at the place of the body, measured from the body.
        body.explicitinertial, body.ipos, body.mass, body.inertia = True, [0, 0, 0], own, [own * 1e-5] * 3
    flex = spec.add_flex(name=name)
    flex.dim, flex.vertbody, flex.elem = 2, bodies, np.asarray(cells).ravel().tolist()
    if scene and held:
        flex.vert = local.ravel().tolist()
    flex.young, flex.thickness, flex.poisson = plate
    flex.elastic2d, flex.damping, flex.radius = 3, damping, thickness / 2  # 3: it bends and stretches
    flex.condim, flex.priority, flex.selfcollide = 3, 0, mujoco.mjtFlexSelf.mjFLEXSELF_NONE
    flex.contype, flex.conaffinity = (TOUCH, 0) if scene else (0, 0)


def load(scene: Scene, params: Params, *, threads: int | None = None, **settings: Any) -> ShellSimulator:
    return ShellSimulator(scene, params, ShellSettings(**settings), threads)
