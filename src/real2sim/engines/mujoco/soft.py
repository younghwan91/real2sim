"""Scenes in which things bend or hang on ropes.

What is different from the rigid scenes of `__init__.py`:

- **MuJoCo carries, the material is ours.** Every node of a soft solid is a body with three slides, all of them together
  are one MuJoCo flex. It brings the contacts and the implicit solve (`integrator="discrete"`); the force comes from
  `filling.py` in every step and replaces MuJoCo's own. MuJoCo's cells only say how stiff the solver has to take the solid
  to be, and at rest that does not matter.
- **The shape without load** is found before each run (`_unloaded`), from the shape as it is seen and the numbers of the
  candidate, and kept for candidates with the same numbers. A pillow then starts within 0.2 mm of the seen shape and
  moves by less than half a millimetre in the next seconds, also where it hangs over the edge of a table, as long as the
  shapes in the scene do not overlap. Where the cover is cut 3 % larger than the solid and the filling is weak in tension, it
  creeps by 1 mm. An underside that is seen up to 2.5 mm above the table is laid flat on it, because nothing soft can stand
  on the two or three nodes that are lowest. What does not lie still where it was seen, because it falls or hangs, would
  start somewhere else: such a run is given up, with a warning.
- **Triangles touch, not tetrahedra.** MuJoCo 4.2.0 loses contacts between the tetrahedra of a flex and any other shape,
  each for a single step: between a cube of foam and a plate in 13 of 235 steps, at most 4 of 25. A node that is pressed
  and has lost its contact is millimetres deep in the other thing one step later, 7.3 mm there. The triangles of the
  surface lost none in the same test. They are a second flex on the same nodes, which is the cover as well.
- **Contacts are MuJoCo's**, not those of `contact.py`: that rule needs Euler's step, a flex needs the discrete one. Under a
  thing that stands on a pillow the difference is a few thousandths of a millimetre per step. Where a rigid thing slides
  over a rigid one the rule would be needed: such a run is given up, with a warning.
- **`loss`** is a share of the work of one push. MuJoCo has a damping time, which is 0.05 times the length of the push for a
  loss of one half, less the time step, because the implicit step damps by as much on its own. Only the filling is damped:
  MuJoCo would also slow down a cover that hangs loose.

A table with an outline (`Scene.support`) is a board for soft things, which may hang over its edge; for rigid ones it is
endless.

Not done: sheets and strands, covers that only touch their filling, ropes on soft things, two kinds of cloth in one scene, `rolling`;
the bending of a cover, `restitution` (what bounces is the filling), the edge of a table under rigid things. The first five are
refused, the other three are named in `Rollout.settings`. So is the share of the steps in which the solver ran into its limit,
`unsolved_share`.
"""

from __future__ import annotations

import dataclasses
import itertools
import warnings
from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from ...contract import Refused, Rollout, Scene, mesh
from . import DENSITY, Simulator, _schedule, _velocity, rope
from .contact import NEAR
from .filling import Cover, Filling, Law

TOUCH = 2  # contact bit of flexes: they touch each other and all geoms, geoms still meet only through pairs
# The search for the unloaded shape
LONG = 0.05  # s; in one step of this length nothing swings, and every node goes where the forces on it push
SETTLE = 10, 0.025  # steps and s per step, after which a thing shows where it stands
TRIES, ROUNDS = 3, 12  # at most so often the rounds and the settling are done, and so many rounds each time
MEMORY = 8  # rounds that the next shape is mixed from
BALANCED = 2e-5  # m; a long step that moves no node further than this ends the rounds
CLOSE = 2e-4  # m; when neither the last round nor settling moves a node further than this, the search is over
LOOSE = 0.02  # share of a cover's stiffness that the solver sees in the search where the cloth hangs loose
GRIP = 0.25  # share of the friction that the rounds count on: what needs all of it slips a little at the start of a run
SINK = 1e-4  # m; how deep a thing lies in the table when it begins to settle, so that it touches from the first step on
NEARBY = 2.5e-3  # m; what is seen this close above the table lies on it
AWAY = 5e-3  # m; what has to start further than this from where it was seen does not lie still there
PUSH, STOP = 20.0, 100.0  # of contacts, in units of the step: overlaps go within some 5 steps and nothing bounces
SLIDES = 0.02  # m/s
LIFT, FAR = 10.0, 100.0  # m; so far away are rigid things while the unloaded shape is looked for; nothing is out there
SKIN = 1e-4  # m; the triangles of a surface touch at this distance, and the table lies lower by as much for them
THICK = 0.05  # m, half of a table top
SKEW = 0.02  # m; how far the corners of a table top may be from those of a rectangle
SHEET = 3e-4  # m; thickness of a cover in MuJoCo's cells: only its product with the stiffness counts


@dataclasses.dataclass(frozen=True)
class SoftSettings:
    dt: float = 1 / 240  # s, at most
    give: float = 0.01  # share of the force of a contact that MuJoCo turns into softness
    impratio: float = 10.0
    iterations: int = 100
    tolerance: float = 1e-6
    push: float = 0.0  # s, how long the push lasts that `loss` speaks of; 0: 2.5 on a rope, 0.08 for a thing that falls


class SoftSimulator(Simulator):
    # `bending` and `restitution` are left out, and `Rollout.settings` says so.
    reads = ("friction", "restitution", "density", "young", "poisson", "exponent", "tension", "loss", "cover", "slack",
             "bending", "twist")  # fmt: skip

    # --- the model ---------------------------------------------------------------------------------

    def _pace(self, dt: float) -> tuple[int, float]:
        """One step may cover several samples: a soft thing moves slowly compared with the 480 samples of a second."""
        hz = self.scene.record_hz
        self.samples = max(1, int(dt * hz + 1e-9))  # per step
        while self.samples > 1 and round(hz / self.scene.soft_hz) % self.samples:
            self.samples -= 1
        steps, step = super()._pace(dt) if self.samples == 1 else (1, self.samples / hz)
        return steps, step

    def _add(self, spec: mujoco.MjSpec) -> None:
        scene, option = self.scene, spec.option
        for i, what in scene.soft.items():
            if what.kind != "solid":
                raise Refused("not_a_solid", f"{i} is a {what.kind}; this engine only moves solids")
        if len({scene.surfaces[i] for i in scene.soft}) > 1:
            raise Refused("two_kinds_of_cloth", "all soft things of a scene must have the same surface")
        option.integrator, option.solver = mujoco.mjtIntegrator.mjINT_DISCRETE, mujoco.mjtSolver.mjSOL_CG
        spec.memory = 400 * 1024**2
        table = spec.worldbody.add_geom(name="support/soft", type=mujoco.mjtGeom.mjGEOM_PLANE)
        table.size, table.pos, table.contype = [0, 0, 1], [0, 0, -SKIN], 0
        if scene.support:  # soft things may hang over its edge
            table.type = mujoco.mjtGeom.mjGEOM_BOX
            middle, turn, half = _board(np.asarray(scene.support, float))
            table.pos, table.size = [*middle, -SKIN - THICK], [*half, THICK]
            table.quat = [np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
        shapes = [table, *(g for i in self.rigid for g in spec.body(i).geoms)]
        for g in shapes:
            g.conaffinity, g.priority, g.condim = TOUCH, 1, 3
            g.margin = float(g.userdata[0]) if g.type == mujoco.mjtGeom.mjGEOM_BOX and len(g.userdata) else 0.0
        for pair in spec.pairs:
            pair.margin -= NEAR
        for i in scene.soft:
            nodes = []
            for k, place in enumerate(scene.soft0[i]):
                node = spec.worldbody.add_body(name=f"{i}/{k}", pos=place)
                for axis in np.eye(3):
                    node.add_joint(type=mujoco.mjtJoint.mjJNT_SLIDE, axis=axis)
                node.explicitinertial, node.mass, node.inertia = True, 1e-3, [1e-8] * 3
                nodes.append(node.name)
            solid = _flex(spec, i, 3, nodes, scene.cells[i])
            solid.elastic3d = 1
            cover = _flex(spec, f"{i}/cover", 2, nodes, mesh.surface(scene.cells[i]))
            cover.contype = cover.conaffinity = TOUCH
            cover.radius, cover.thickness, cover.elastic2d = SKIN, SHEET, 2
        for r in scene.ropes:
            if r.point is None:
                raise Refused("rope_on_soft", f"{r.id} holds a soft thing; this engine hangs only rigid ones on ropes")
            rope.add(spec, r)

    def _compile(self) -> None:
        super()._compile()
        surfaces = self.scene.surfaces
        cloth = {surfaces[i] for i in self.scene.soft}
        others = {surfaces[i] for i in self.rigid} | {"support"} | (cloth if len(self.scene.soft) > 1 else set())
        self.needed += ["/pairs/" + "__".join(sorted(pair)) for pair in itertools.product(cloth, others)]
        self.found: dict[tuple, list[tuple[np.ndarray, np.ndarray]]] = {}  # unloaded shape and start of every thing

    def _check(self, values: Mapping[str, float]) -> None:
        super()._check(values)
        for what in self.scene.soft.values():
            lacking = [f"/materials/{what.material}:{k}" for k in ("young", "poisson")]
            if lacking := [name for name in lacking if name not in values]:
                raise Refused("no_material", f"nobody says how stiff it is: {', '.join(lacking)}")

    def _fill(self, model: mujoco.MjModel, values: Mapping[str, float]) -> None:
        self._harden(model, STOP / self.dt, PUSH / self.dt**2)
        model.geom_solimp[:, :2] = model.flex_solimp[:, :2] = 1 - self.settings.give
        surface = {"world": "support"} | self.scene.surfaces
        for i in self.scene.soft:
            friction = lambda other: values["/pairs/" + "__".join(sorted((surface[i], other))) + ":friction"]  # noqa: B023
            for g in np.flatnonzero(model.geom_conaffinity == TOUCH):
                model.geom_friction[g, 0] = friction(surface[model.body(model.geom_bodyid[g]).name])
            model.flex_friction[_flex_id(model, f"{i}/cover"), 0] = (
                friction(surface[i]) if len(self.scene.soft) > 1 else 0
            )
            Thing(self, model, i, self.scene.soft0[i], values).fill(model)
        self.light = np.flatnonzero(model.body_mass[model.dof_bodyid] < rope.MASS)

    def _harden(self, model: mujoco.MjModel, damping: float, push: float) -> None:
        """How contacts act on an overlap: acceleration per m/s, and per metre."""
        model.geom_solref[:] = model.flex_solref[:] = model.pair_solref[:] = [-push, -damping]

    # --- running -----------------------------------------------------------------------------------

    def _one(self, values: Mapping[str, float], scene: Scene) -> Rollout | None:
        model, clock = self._with(values), self._clock()
        data = mujoco.MjData(model)
        things = [Thing(self, model, i, nodes, values) for i, nodes in scene.soft0.items()]
        starts = self._unloaded(model, data, things, values)
        for thing, start in zip(things, starts):
            if not (off := _most(start - thing.seen)) <= AWAY:
                why = f"{thing.name} does not lie still where it was seen and would start {1e3 * off:.0f} mm away"
                warnings.warn(f"a run is given up: {why}", stacklevel=2)
                return None
        times = scene.t0 + np.arange(-(-(len(clock) - 1) * self.steps // self.samples) + 1) * self.dt
        mujoco.mj_resetData(model, data)
        for thing, start in zip(things, starts):
            thing.put(data, start)
        for i in self.dynamic:
            data.qpos[self._places(i)] = np.concatenate([scene.pos0[i], scene.quat0[i]])
            data.qvel[self._dofs(i)] = _velocity(scene.linvel0[i], scene.angvel0[i], scene.quat0[i])
        holds = [rope.Hold(model, data, r, scene.t0) for r in scene.ropes]
        drivers = [(self._places(i), self._dofs(i), *_schedule(scene, i, times)) for i in scene.driver_t]
        log = Log(self, model, len(times), things, holds)
        for k, t in enumerate(times):
            for places, dofs, pose, speed in drivers:
                data.qpos[places], data.qvel[dofs] = pose[k], speed[k]
            log.before(k, data, [hold.move(data, t) for hold in holds])
            _step(model, data, things)
            log.after(k, t, data)
            for hold in holds:
                hold.free = hold.free and hold.rope.body not in log.touched
            if not np.isfinite(data.qpos).all() or log.rubbed:
                why = f"{log.rubbed} slide over each other" if log.rubbed else "it left the finite numbers"
                warnings.warn(f"a run is given up at {t:.3f} s: {why}", stacklevel=2)
                return None
        return log.rollout(clock, times, scene)

    def _unloaded(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        things: Sequence[Thing],
        values: Mapping[str, float],
    ) -> list[np.ndarray]:
        """Gives every thing its shape without load and returns the places of its nodes at the start.

        In every round the things are laid down as they are seen, with shapes without load to try, and one long step tells
        where their nodes are pushed. The next shapes are mixed from those of the last rounds so that the pushes cancel
        (`_mix`). When hardly any push is left the things may settle for a moment. Nodes that touch something then are laid
        down where they came to it, and the rounds begin again, until hardly anything moves or it gets worse. The start is
        where the things stood after the best try."""
        if not things:
            return []
        key = tuple(sorted((k, v) for k, v in values.items() if not k.startswith("/ropes/")))
        if key not in self.found:
            option, changed = model.opt, (model.flex_damping, model.geom_friction, model.flex_friction)
            numbers, arrays = (option.timestep, option.iterations, option.tolerance), [x.copy() for x in changed]
            option.iterations, option.tolerance, model.flex_damping[:] = 200, 1e-7, 0
            cuts = np.cumsum([len(thing.seen) for thing in things])[:-1]
            starts = [self._laid(thing) for thing in things]
            shape, best = np.concatenate(starts), None
            for _ in range(TRIES):
                tried, pushed = [], []
                model.geom_friction[:], model.flex_friction[:] = (GRIP * x for x in arrays[1:])
                for _ in range(ROUNDS):
                    push = self._moves(model, data, things, starts, np.split(shape, cuts))
                    if not _most(push) >= BALANCED:
                        break
                    tried.append(shape)
                    pushed.append(-push)
                    shape = _mix(tried, pushed)
                    if any(thing.folds(part) for thing, part in zip(things, np.split(shape, cuts))):
                        shape = tried[-1] - push
                model.geom_friction[:], model.flex_friction[:] = arrays[1:]
                settled = self._moves(model, data, things, starts, np.split(shape, cuts), *SETTLE)
                if best and not _most(settled) < best[0]:
                    break
                best = _most(settled), [(x, thing.nodes(data)) for thing, x in zip(things, np.split(shape, cuts))]
                if max(_most(push), best[0]) < CLOSE:
                    break
                starts = [thing.lay(data, *x) for thing, *x in zip(things, starts, np.split(settled, cuts))]
            self.found[key] = best[1]
            option.timestep, option.iterations, option.tolerance = numbers
            for x, was in zip(changed, arrays):
                x[:] = was
            self._harden(model, STOP / self.dt, PUSH / self.dt**2)
        for thing, (shape, _) in zip(things, self.found[key]):
            thing.rest(shape)
        return [start for _, start in self.found[key]]

    def _laid(self, thing: Thing) -> np.ndarray:
        """The seen shape with its underside flat on the table. Seen shapes are a millimetre or two uneven there, and on the
        few nodes that are lowest nothing soft can stand."""
        nodes, low = thing.seen.copy(), np.unique(thing.cover.faces)
        if self.scene.support:
            middle, turn, half = _board(np.asarray(self.scene.support, float))
            way = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
            low = low[(np.abs((nodes[low, :2] - middle) @ way) <= half).all(1)]
        if len(low) and nodes[low, 2].min() < NEARBY:
            nodes[:, 2] -= max(0, nodes[low, 2].min())
            nodes[low, 2] = np.where(nodes[low, 2] < NEARBY, 0, nodes[low, 2])
        return nodes

    def _moves(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        things: Sequence[Thing],
        starts: Sequence[np.ndarray],
        shapes: Sequence[np.ndarray],
        steps: int = 1,
        dt: float = LONG,
    ) -> np.ndarray:
        """How far the nodes of all soft things go that lie at `starts` with `shapes` as their shapes without load, the rigid
        things far away. In a single step contacts only hold what they touch, in several they push overlaps apart."""
        mujoco.mj_resetData(model, data)
        for i in [*self.dynamic, *self.scene.driver_t]:
            data.qpos[self._places(i)[2]] += LIFT
        model.opt.timestep = dt
        # Critically damped contacts: with the damping of the run they would still be on their way.
        self._harden(model, 2 * PUSH**0.5 / self.dt, 0 if steps == 1 else PUSH / self.dt**2)
        for thing, start, shape in zip(things, starts, shapes):
            thing.rest(shape)
            thing.put(data, start if steps == 1 else start - [0, 0, SINK])
            thing.loosen(steps == 1)
            model.flex_margin[thing.sheet] = SKIN if steps == 1 else 0
        for _ in range(steps):
            _step(model, data, things)
            if not np.abs(data.qpos).max() < FAR:  # it has blown up
                return np.full((sum(map(len, starts)), 3), np.nan)
        moves = [thing.nodes(data) - start for thing, start in zip(things, starts)]
        if steps == 1:  # under its weight the thing sinks a little into soft contacts, as a whole
            moves = [move - _whole(start, move) for move, start in zip(moves, starts)]
        return np.concatenate(moves)


class Thing:
    """One soft solid in one model."""

    def __init__(
        self,
        simulator: SoftSimulator,
        model: mujoco.MjModel,
        name: str,
        start: np.ndarray,
        values: Mapping[str, float],
    ) -> None:
        scene, settings = simulator.scene, simulator.settings
        self.name, self.cells, self.seen = name, np.asarray(scene.cells[name], int), start
        get = lambda key, absent: values.get(f"/materials/{scene.soft[name].material}:{key}", absent)
        self.law = Law(get("young", 0.0), get("poisson", 0.0), get("exponent", 3.0), get("tension", 1.0))
        self.cloth, self.density = get("cover", 0.0), values.get(f"/objects/{name}:density", DENSITY)
        push = settings.push or (2.5 if scene.ropes else 0.08)
        self.damping = max(0.0, 0.1 * get("loss", 0.0) * push - simulator.dt)
        self.solid, self.sheet = _flex_id(model, name), _flex_id(model, f"{name}/cover")
        first = model.flex_vertadr[self.solid]
        self.bodies = model.flex_vertbodyid[first : first + len(self.seen)]
        joints = model.body_jntadr[self.bodies][:, None] + np.arange(3)
        self.places, self.dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
        self.home = model.body_pos[self.bodies]
        self.filling = Filling(self.cells, len(self.seen))
        self.cover = Cover(mesh.surface(self.cells), len(self.seen), get("slack", 0.0))
        self.stiffness = _stiffness(model, self.solid, len(self.cells), 24)
        self.sheet_stiffness = _stiffness(model, self.sheet, len(self.cover.faces), 21)
        self.taut = self.sheet_stiffness.copy()  # once `fill` was there
        self.volumes = mesh.sizes(self.seen, self.cells)

    def fill(self, model: mujoco.MjModel) -> None:
        """Mass, damping, and the stiffness MuJoCo's cells were not made with (they have Lame numbers of 1 and 0)."""
        mass = np.bincount(self.cells.ravel(), np.repeat(self.volumes / 4, 4)) * self.density
        model.body_mass[self.bodies], model.body_inertia[self.bodies] = mass, mass[:, None] * 1e-5
        model.flex_damping[self.solid], model.flex_damping[self.sheet] = self.damping, 0
        self.stiffness[:, :22] *= self.law.mu
        self.sheet_stiffness *= self.cloth

    def rest(self, unloaded: np.ndarray) -> None:
        self.unloaded = unloaded
        self.filling.rest(unloaded)
        self.cover.rest(unloaded)

    def put(self, data: mujoco.MjData, nodes: np.ndarray) -> None:
        data.qpos[self.places] = nodes - self.home

    def nodes(self, data: mujoco.MjData) -> np.ndarray:
        return data.qpos[self.places] + self.home

    def loosen(self, on: bool) -> None:
        """Whether the solver knows which cloth hangs loose in the seen shape. In a run cloth can become taut within a step,
        so there it takes all of it to be taut."""
        share = np.maximum(self.cover.taut(self.seen) ** 2, LOOSE) if on else np.ones(1)
        self.sheet_stiffness[:] = self.taut * share[:, None]

    def lay(self, data: mujoco.MjData, start: np.ndarray, move: np.ndarray) -> np.ndarray:
        """The next start after the thing has settled: nodes that touch something stay where they came to it, the others go
        back to where they were, or as much lower as all those that touch have come down."""
        held = np.linalg.norm(data.qfrc_constraint[self.dofs], axis=1) > 0
        if not held.any():
            return start + move
        least = move[held][np.linalg.norm(move[held], axis=1).argmin()]
        return np.where(held[:, None], start + move, start + least)

    def folds(self, unloaded: np.ndarray) -> bool:
        """Whether a cell of this shape would have hardly any volume, or be inside out."""
        return bool((mesh.sizes(unloaded, self.cells) < 0.2 * self.volumes).any())

    def load(self, data: mujoco.MjData) -> None:
        """Before `mj_step1`: our force, and our stiffness against being squeezed where MuJoCo reads its own."""
        nodes = self.nodes(data)
        self.push = self.filling.forces(nodes, self.law)
        if self.cloth:
            self.push += self.cover.forces(nodes, self.cloth)
        self.stiffness[:, 22] = self.volumes * np.maximum(self.filling.stiffness + self.law.mu, 0) / 2

    def replace(self, data: mujoco.MjData) -> None:
        """Between `mj_step1` and `mj_step2`: our force in place of MuJoCo's."""
        data.qfrc_applied[self.dofs] = self.push - data.qfrc_spring[self.dofs]


class Log:
    """What is written down during a run."""

    def __init__(
        self,
        simulator: SoftSimulator,
        model: mujoco.MjModel,
        count: int,
        things: Sequence[Thing],
        holds: Sequence[rope.Hold],
    ) -> None:
        self.simulator, self.model, self.things, self.holds = simulator, model, things, holds
        scene = simulator.scene
        self.every = max(1, round(1 / scene.soft_hz / simulator.dt))
        self.states = {i: np.empty((count, 7)) for i, role in simulator.rigid.items() if role != "static"}
        self.ends = np.empty((count, len(holds), 7))  # low, top, pull
        self.pushes = {i: (simulator._dofs(i)[:3], np.zeros((count, 3))) for i in scene.driver_t}
        self.nodes: dict[str, list[np.ndarray]] = {thing.name: [] for thing in things}
        self.overlap, self.squeeze = np.zeros(count), np.ones(count)
        self.names = [
            "support",
            *(model.body(k).name for k in range(1, model.nbody)),
            *(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, k).partition("/")[0] for k in range(model.nflex)),
        ]
        self.table = model.geom("support/soft").id
        self.first: dict[tuple[str, str], float] = {}
        self.touched: set[str] = set()
        self.seen: set[bytes] = set()
        self.unsolved, self.rubbed = 0, ""

    def before(self, k: int, data: mujoco.MjData, ends: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> None:
        for i, series in self.states.items():
            series[k] = data.qpos[self.simulator._places(i)]
        for n, (low, top, pull) in enumerate(ends):
            self.ends[k, n] = [*low, *top, pull]
        if k % self.every == 0:
            for thing in self.things:
                self.nodes[thing.name].append(thing.nodes(data).astype(np.float32))

    def after(self, k: int, t: float, data: mujoco.MjData) -> None:
        self.squeeze[k] = min((thing.filling.squeeze.min() for thing in self.things), default=1.0)
        self.unsolved += data.solver_niter.max() >= self.model.opt.iterations
        for dofs, series in self.pushes.values():
            series[k] = data.qfrc_constraint[dofs]
        if not data.ncon:
            return
        touch = data.contact
        air = SKIN * ((touch.flex >= 0).sum(1) - (touch.geom == self.table).any(1))  # between the bare surfaces
        self.overlap[k] = max(0.0, -(touch.dist + air - touch.includemargin).min())
        loaded = (touch.efc_address >= 0) & (data.efc_force[np.maximum(touch.efc_address, 0)] > 0)
        rigid = loaded & (touch.geom >= 0).all(1)
        if rigid.any():
            row = touch.efc_address[rigid]
            fast = np.hypot(data.efc_vel[row + 1], data.efc_vel[row + 2]) > SLIDES
            if fast.any():
                g = touch.geom[rigid][fast][0]
                self.rubbed = " and ".join(sorted(self.names[self.model.geom_bodyid[x]] for x in g))
        who = np.where(touch.geom >= 0, self.model.geom_bodyid[touch.geom], self.model.nbody + touch.flex)[loaded]
        if who.tobytes() not in self.seen:
            self.seen.add(who.tobytes())
            for pair in np.unique(who, axis=0):
                names = sorted(self.names[x] for x in pair)
                self.first.setdefault(tuple(names), t)
                self.touched.update(names)

    def rollout(self, clock: np.ndarray, times: np.ndarray, scene: Scene) -> Rollout:
        between = lambda x: _between(times, x, clock)
        pos, quat = {}, {}
        for i, role in self.simulator.rigid.items():
            if role == "static":
                body = self.model.body(i)
                pos[i], quat[i] = (np.tile(x, (len(clock), 1)) for x in (body.pos, body.quat))
                continue
            series = self.states[i]
            turned = (series[1:, 3:] * series[:-1, 3:]).sum(1) < 0  # the same turn, written with the other sign
            series[:, 3:] *= np.cumprod(np.append(1, np.where(turned, -1, 1)))[:, None]
            pos[i], turn = between(series[:, :3]), between(series[:, 3:])
            quat[i] = turn / np.linalg.norm(turn, axis=1, keepdims=True)
        ends = between(self.ends.reshape(len(times), -1)).reshape(len(clock), -1, 7)
        ropes = [hold.rope.id for hold in self.holds]
        settings = dataclasses.asdict(self.simulator.settings) | {
            "dt": self.simulator.dt, "integrator": "discrete", "cone": "elliptic", "solver": "cg", "rounding": "margin",
            "contacts": "mujoco", "cells": "tetrahedra, 0.7 of the energy from node averages",
            "damping_s": {thing.name: round(thing.damping + self.simulator.dt, 5) for thing in self.things},
            "bending_of_covers": "none", "rebound_of_contacts": "none", "support": "endless for rigid things" if scene.support else "as given",
            "unsolved_share": round(self.unsolved / len(times), 5),
        }  # fmt: skip
        count = int((clock[-1] - clock[0]) * scene.soft_hz + 1e-6) + 1
        contacts = [
            {"t": float(t), "a": a, "b": b} for (a, b), t in sorted(self.first.items(), key=lambda x: (x[1], x[0]))
        ]
        soft = bool(self.things)
        return Rollout(
            clock, pos, quat, between(self.overlap), contacts, self.simulator.engine, settings,
            soft_t=scene.t0 + np.arange(count) / scene.soft_hz if soft else None,
            soft={name: np.stack(nodes[:count]) for name, nodes in self.nodes.items()},
            unloaded={thing.name: thing.unloaded for thing in self.things},
            squeeze=between(self.squeeze) if soft else None,
            driver_force={i: between(series) for i, (_, series) in self.pushes.items()},
            rope_low={i: ends[:, n, :3] for n, i in enumerate(ropes)},
            rope_top={i: ends[:, n, 3:6] for n, i in enumerate(ropes)},
            rope_pull={i: ends[:, n, 6] for n, i in enumerate(ropes)},
        )  # fmt: skip


def _flex(spec: mujoco.MjSpec, name: str, dim: int, nodes: list[str], cells: np.ndarray) -> mujoco.MjsFlex:
    """Cells between bodies. Its stiffness has the Lame numbers 1 and 0, `Thing.fill` scales it."""
    flex = spec.add_flex(name=name)
    flex.dim, flex.vertbody, flex.elem = dim, nodes, np.asarray(cells).ravel().tolist()
    flex.young, flex.poisson = 2.0 if dim == 3 else 1 / SHEET, 0.0
    flex.damping, flex.condim, flex.priority = 1.0, 3, 0
    flex.contype = flex.conaffinity = 0
    flex.selfcollide = mujoco.mjtFlexSelf.mjFLEXSELF_NONE
    return flex


def _flex_id(model: mujoco.MjModel, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)


def _stiffness(model: mujoco.MjModel, flex: int, cells: int, numbers: int) -> np.ndarray:
    """(cells, numbers) what the solver takes the cells of a flex to resist with; writing here changes the model."""
    first = model.flex_stiffnessadr[flex]
    return model.flex_stiffness.reshape(-1)[first : first + cells * numbers].reshape(cells, numbers)


def _step(model: mujoco.MjModel, data: mujoco.MjData, things: Sequence[Thing]) -> None:
    for thing in things:
        thing.load(data)
    mujoco.mj_step1(model, data)
    for thing in things:
        thing.replace(data)
    mujoco.mj_step2(model, data)


def _board(corners: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Middle, turn and half sizes of the rectangle that four corners in a row come closest to."""
    if len(corners) != 4:
        raise Refused(
            "no_rectangle", f"the table top has {len(corners)} corners; under soft things it has to be a rectangle"
        )
    sides = np.roll(corners, -1, 0) - corners
    along, across = sides[0] - sides[2], sides[1] - sides[3]
    across_turned = np.array([across[1], -across[0]]) * np.sign(along @ [across[1], -across[0]])
    way = along + across_turned
    lengths = np.linalg.norm(sides, axis=1)
    half = np.array([lengths[0] + lengths[2], lengths[1] + lengths[3]]) / 4
    middle, turn = corners.mean(0), float(np.arctan2(way[1], way[0]))
    there = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    there = middle + there @ [[np.cos(turn), np.sin(turn)], [-np.sin(turn), np.cos(turn)]]
    if (off := np.linalg.norm(there - corners, axis=1).max()) > SKEW:
        raise Refused(
            "no_rectangle", f"the corners of the table top are up to {100 * off:.0f} cm off the nearest rectangle"
        )
    return middle, turn, half


def _whole(nodes: np.ndarray, move: np.ndarray) -> np.ndarray:
    """The part of a small move that turns and shifts the nodes as one."""
    arm = nodes - nodes.mean(0)
    shift = move.mean(0)
    inertia = (arm * arm).sum() * np.eye(3) - arm.T @ arm
    return shift + np.cross(np.linalg.solve(inertia, np.cross(arm, move).sum(0)), arm)


def _most(move: np.ndarray) -> float:
    return float(np.linalg.norm(move, axis=1).max())


def _mix(tried: Sequence[np.ndarray], pushed: Sequence[np.ndarray]) -> np.ndarray:
    """The next shape to try, from the last ones and the way in which each of them should have been different: the mix of
    them in which these ways cancel best, and one step from there (Anderson 1965, J. ACM 12, 547)."""
    shape, way = tried[-1], pushed[-1]
    if len(tried) == 1:
        return shape + way
    shapes, ways = (np.diff(series[-MEMORY - 1 :], axis=0).reshape(-1, shape.size) for series in (tried, pushed))
    square = ways @ ways.T
    shares = np.linalg.solve(square + (1e-10 * np.trace(square) + 1e-30) * np.eye(len(square)), ways @ way.ravel())
    return shape + way - (shares @ (shapes + ways)).reshape(shape.shape)


def _between(times: np.ndarray, x: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """Straight lines between the steps."""
    k = np.clip(np.searchsorted(times, clock + 1e-9, "right") - 1, 0, len(times) - 2)
    u = np.clip((clock - times[k]) / (times[k + 1] - times[k]), 0, 1).reshape(-1, *[1] * (x.ndim - 1))
    return x[k] * (1 - u) + x[k + 1] * u
