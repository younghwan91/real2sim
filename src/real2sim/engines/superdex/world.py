"""One run in SuperDex: from a scene and numbers to its actors, step by step, and back to a `Rollout`. Container only."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import mujoco
import numpy as np
import superdex.physics as sdp

from ...contract import Refused, Rollout, Rope, Scene, firmness, geom, mesh
from . import DENSITY, VERSION, Settings, cloth, woven
from .rest import CLOSE, ROUNDS, Places, search

FEEL = 0.1  # s; the hand goes by the mean pull of this time
GIVE = 5e-3  # m; what a strap that is no rubber band stretches when it carries the whole thing
STILL = 0.1  # s per step while things settle: nothing swings
REST, CALM = 20, 5e-5  # steps at most before a run, until 95 % of the nodes move by less than so many m in one
RESTLESS = 5e-4  # m that they may move at most then
FAR = 0.02  # m that half of a thing may lie beside where it is seen
# Before a film no node at all may move by so many m, in a step while things settle and then in 0.25 s of the run, or after so many steps
STIR, WAIT = 1e-4, (40, 300)
# s after the first touch and m around it in which the error of the start is given back, see `run`
BACK, NEAR = 0.4, (0.1, 0.25)
CLOTH = 1300.0  # kg/m3 of a cover's thickness
SMALLEST = 3e-3  # of its volume; so far a cell of a filling follows the law
TOUCH = 0.02  # N; from here on two things touch
BOX = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], float)


class Lost(Exception):
    """There is no start or no end, and why."""


def _f(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, np.float32).ravel()


def _i(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x, np.int32).ravel()


def _pose(pos: np.ndarray, quat: np.ndarray = (1, 0, 0, 0)) -> sdp.TransformRT:
    w, x, y, z = (float(v) for v in quat)
    return sdp.TransformRT(rotation=sdp.Quaternion(x, y, z, w), translation=[float(v) for v in pos])


def _place(actor: sdp.Actor) -> tuple[np.ndarray, np.ndarray]:
    at = actor.get_root_transform()
    q = np.array([at.rotation[k] for k in (3, 0, 1, 2)], float)
    return np.array(list(at.translation), float), q / np.linalg.norm(q)


def _nodes(actor: sdp.Actor) -> np.ndarray:
    """In the world: the engine lets the frame of a soft thing follow it."""
    own = np.array(actor.get_mesh().coordinates, float) + np.array(actor.get_displacements(), float)
    pos, quat = _place(actor)
    return own.reshape(-1, 3) @ geom.quat_to_mat(quat).T + pos


def _between(times: np.ndarray, x: np.ndarray, when: np.ndarray) -> np.ndarray:
    """Straight lines between the steps."""
    k = np.clip(np.searchsorted(times, when + 1e-9, "right") - 1, 0, len(times) - 2)
    u = np.clip((when - times[k]) / (times[k + 1] - times[k]), 0, 1).reshape(-1, *[1] * (x.ndim - 1))
    return x[k] * (1 - u) + x[k + 1] * u


@dataclasses.dataclass
class Rigid:
    """A rigid body of scene.xml: its convex parts in its own frame, mass and inertia at 1000 kg/m3."""

    parts: list[mesh.Mesh]
    mass: float
    inertia: np.ndarray
    pos: np.ndarray
    quat: np.ndarray

    @staticmethod
    def read(scene: Scene) -> dict[str, Rigid]:
        model, out = mujoco.MjModel.from_xml_path(str(scene.xml)), {}
        for i in scene.roles:
            if i in scene.soft:
                continue
            body, parts = model.body(i), []
            for g in np.flatnonzero(model.geom_bodyid == body.id):
                kind, size = model.geom_type[g], model.geom_size[g]
                if kind == mujoco.mjtGeom.mjGEOM_MESH:
                    first, count = (int(x[model.geom_dataid[g]]) for x in (model.mesh_vertadr, model.mesh_vertnum))
                    part = mesh.hull(model.mesh_vert[first : first + count])
                elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                    part = mesh.box(2 * size, float(model.geom_user[g][0]) if model.nuser_geom else 0.0)
                elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                    part = mesh.sphere(float(size[0]))
                elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    part = mesh.cylinder(float(size[0]), 2 * float(size[1]))
                else:
                    raise ValueError(f"{i} has a shape that this engine does not know: {mujoco.mjtGeom(kind).name}")
                parts.append(part.moved(model.geom_pos[g], model.geom_quat[g]))
            turn = geom.quat_to_mat(body.iquat)
            out[i] = Rigid(parts, float(body.mass[0]), turn @ np.diag(body.inertia) @ turn.T, body.pos, body.quat)
        return out


class Hand:
    """The upper end of one rope, and what the rope does to the thing it holds."""

    def __init__(self, rope: Rope, scene: Scene, weight: float, dt: float) -> None:
        self.rope, self.weight, self.dt = rope, weight, dt
        self.point, self.first = np.asarray(rope.point, float), scene.quat0[rope.body]
        self.top, self.low = rope.upper(scene.t0), scene.held(rope)
        self.stiffness, self.length = weight / GIVE, float(np.linalg.norm(self.top - self.low)) - GIVE
        self.damping = 0.5 * np.sqrt(self.stiffness * weight / geom.GRAVITY)
        self.shares = np.ones(max(1, round(FEEL / dt)))  # of the weight that it carried, the last 0.1 s
        self.pull, self.free, self.count = weight, True, 0

    def act(self, actor: sdp.Actor, t: float, touched: bool) -> None:
        """Pulls and turns during the step that begins at t; the hand goes down for as long as that step lasts."""
        pos, quat = _place(actor)
        arm = geom.quat_to_mat(quat) @ self.point
        spin, speed = (np.array(list(v), float) for v in (actor.get_angular_velocity(), actor.get_linear_velocity()))
        self.free &= not touched
        after = self.rope.next(self.top, t, self.dt, float(self.shares.mean()), self.free)
        self.low, self.before, self.top = pos + arm, self.top, after
        line = self.before - self.low
        far = float(np.linalg.norm(line))
        along = line / far
        longer = float(((after - self.before) / self.dt - speed - np.cross(spin, arm)) @ along)
        if self.rope.stretch > 1:
            self.pull = self.weight * self.rope.pull(self.before, self.low, longer)
        else:
            self.pull = max(0.0, self.stiffness * (far - self.length) + self.damping * longer)
        push = self.pull * along
        moment = np.cross(arm, push) + self.rope.twist(self.pull, far, self.rope.turned(self.first, quat)) * along
        actor.set_external_forces_on_dofs([0, 1, 2, 3, 4, 5], [*push.tolist(), *moment.tolist()])
        self.shares[self.count % len(self.shares)] = self.pull / self.weight
        self.count += 1


class World:
    def __init__(
        self,
        scene: Scene,
        values: Mapping[str, float],
        settings: Settings,
        found: Mapping[str, tuple[np.ndarray, ...]],
        low: float,
        *,
        alone: bool = False,
    ) -> None:
        """`found`: of every soft thing its unloaded shape, the places of its nodes at the start and, if they are known, those
        of its loose cover. `low`: m by which the table is lowered so that the soft things lie where they are seen.
        `alone`: without the rigid things that move, for the search for these."""
        if not sdp.is_initialized():
            sdp.initialize(num_worker_threads=settings.threads)
        self.scene, self.values, self.settings = scene, values, settings
        self.low, self.unloaded = low, {i: x[0] for i, x in found.items()}
        self.world = sdp.create_scene("real2sim")
        self.world.set_gravity([0, 0, -geom.GRAVITY])
        solver, sleep = self.world.get_solver_params(), self.world.get_sleep_params()
        solver.non_linear_solver.max_iter, sleep.can_sleep = settings.iterations, False
        # It calls a step lost whose residual grows 10,000 times, and from a start at rest the first touch does that.
        solver.non_linear_solver.explosion_control = False
        # Its own line search asks more often and brings no run nearer to a converged one.
        solver.non_linear_solver.line_search_type = sdp.LineSearchType.ARMIJO
        if settings.threads:  # what it takes by itself runs on a single core
            solver.linear_solver.solver_type = sdp.LinearSolverType.PARALLEL_CG
        if settings.linear:
            solver.non_linear_solver.linear_tolerance_strategy = sdp.LinearToleranceStrategy.CONSTANT
            solver.linear_solver.rel_tol = settings.linear
        self.world.set_solver_params(solver)
        self.world.set_sleep_params(sleep)
        self.rigid = Rigid.read(scene)
        self.moving: dict[str, sdp.Actor] = {}
        self.driven: dict[str, sdp.Actor] = {}
        self.ways: dict[str, Rollout] = {}
        self.named: dict[str, list[sdp.Actor]] = {}  # the actors that others touch
        self._support()
        for i, body in self.rigid.items():
            if not alone or scene.roles[i] == "static":
                self._add_rigid(i, body)
        self.fillings: dict[str, sdp.Actor] = {}
        self.covers: dict[str, sdp.Actor] = {}
        for i in scene.soft:
            self._add_soft(i, *found[i])
        surface = lambda i: "support" if i == "support" else scene.surfaces[i]
        for a in [*scene.soft, *self.moving]:
            for b in self.named:
                if a != b and a in self.named:
                    pair = "__".join(sorted((surface(a), surface(b))))
                    friction = float(values[f"/pairs/{pair}:friction"])
                    both = sdp.ContactPairParamsOverride(coulomb_friction_coefficient=friction)
                    # A sheet is no obstacle in this engine: a loose cover meets the filling below the cover of another thing
                    for one in self.named[a]:
                        for other in dict.fromkeys(
                            [*self.named[b], *([self.fillings[b]] if b in self.fillings else [])]
                        ):
                            self.world.set_contact_pair_params_override(one.get_handle(), other.get_handle(), both)

    def close(self) -> None:
        sdp.destroy_scene(self.world)

    def step(self, dt: float) -> bool:
        """Whether the solver came down to its tolerance."""
        self.world.step(dt)
        stats = self.world.get_solver_stats()
        if stats.convergence_status == sdp.ConvergenceStatus.DIVERGED or not np.isfinite(stats.residual_norm):
            self.close()
            raise Lost("the solver diverged")
        return stats.convergence_status == sdp.ConvergenceStatus.CONVERGED

    # --- what is in it -----------------------------------------------------------------------------

    def _touch(self) -> sdp.ContactParams:
        s = self.settings
        return sdp.ContactParams(
            penalty_coefficient=s.contact, penalty_threshold_default=s.gap, penalty_smoothing_half_distance=s.gap / 2
        )

    def _support(self) -> None:
        """The table top as far as it goes."""
        p = sdp.RigidActorParams()
        p.name = p.layer = "support"
        p.is_static, p.contact = True, self._touch()
        if self.scene.support:
            corners = np.asarray(self.scene.support, float)
            edge = corners[1] - corners[0]
            half = np.array([np.linalg.norm(edge), np.linalg.norm(corners[2] - corners[1]), 0.1]) / 2
            yaw = np.arctan2(edge[1], edge[0])
            faces = mesh.hull(BOX)
            p.shape = sdp.create_tri_mesh_shape(_f(faces.vertices * half), _i(faces.faces))
            p.collider_type = sdp.ColliderType.BOX
            middle = [*corners.mean(0), -half[2] - self.low]
            p.world_from_local = _pose(middle, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        else:
            p.shape = sdp.create_plane_shape(normal=[0, 0, 1], distance=-self.low)
        self.named["support"] = [self.world.create_rigid_actor(p)]

    def _add_rigid(self, i: str, body: Rigid) -> None:
        role = self.scene.roles[i]
        still = role == "static"
        # The parts of a still thing are actors of their own. Of a moving one the first part carries all the weight:
        # the others are handles and horns, which do not reach the soft thing.
        for part in body.parts if still else body.parts[:1]:
            p = sdp.RigidActorParams()
            p.name = p.layer = i
            p.is_static, p.contact = role != "dynamic", self._touch()  # a driver goes its way whatever it meets
            p.shape = sdp.create_tri_mesh_shape(_f(part.vertices), _i(part.faces))
            p.sdf = sdp.GridSdfParams(
                resolution_mode=sdp.GridSdfResolutionMode.EXPLICIT, resolution_delta=[0.008 if still else 0.003] * 3
            )
            if still:
                p.world_from_local = _pose(body.pos, body.quat)
            elif role == "driver":
                way = {i: self.scene.driver_pos[i]}, {i: self.scene.driver_quat[i]}
                self.ways[i] = Rollout(self.scene.driver_t[i], *way)
                p.world_from_local = _pose(*self.ways[i].at(i, self.scene.t0))
            else:
                share = self.values.get(f"/objects/{i}:density", DENSITY) / DENSITY
                a = body.inertia * share
                p.mass, p.center_of_mass = body.mass * share, [0, 0, 0]
                p.moment_of_inertia = [a[0, 0], a[0, 1], a[0, 2], a[1, 1], a[1, 2], a[2, 2]]
                p.world_from_local = _pose(self.scene.pos0[i], self.scene.quat0[i])
                p.linear_velocity = self.scene.linvel0[i].tolist()
                p.angular_velocity = self.scene.angvel0[i].tolist()
            actor = self.world.create_rigid_actor(p)
            self.named.setdefault(i, []).append(actor)
            if not still:
                (self.moving if role == "dynamic" else self.driven)[i] = actor

    def _add_soft(self, i: str, unloaded: np.ndarray, start: np.ndarray, sheet: np.ndarray | None = None) -> None:
        scene, s = self.scene, self.settings
        what, cells = scene.soft[i], np.asarray(scene.cells[i], int)
        get = lambda key, absent: self.values.get(f"/materials/{what.material}:{key}", absent)
        stiffness = get("cover", 0.0) if what.thickness else 0.0
        loose, heavy = what.cover == "loose", CLOTH * what.thickness if stiffness else 0.0
        # It weighs what it weighs as it is seen, whatever its unloaded shape is, and the cloth is a part of that.
        whole = self.values.get(f"/objects/{i}:density", DENSITY) * float(mesh.sizes(scene.soft0[i], cells).sum())
        skin = (scene.cover0[i], scene.cover_faces[i]) if loose else (scene.soft0[i], mesh.surface(cells))
        whole -= heavy * float(mesh.sizes(*skin).sum())
        if whole <= 0:
            raise Refused("cover_too_heavy", f"{i} weighs less than its cover alone")
        p = sdp.SoftActorParams()
        p.name = p.layer = i
        p.shape = sdp.create_tet_mesh_shape(_f(unloaded), _i(cells))
        m = sdp.SoftMaterialParams()
        m.type = sdp.SoftMaterialType.ACTIVE_NEO_HOOKEAN  # with a fibre without stiffness: our law, see filling.patch
        fibre = sdp.ActiveAnisoArapMaterialParams(
            alpha=0.0, length=get("exponent", 3.0), aniso_dir=[get("tension", 1.0), SMALLEST, 0]
        )
        solid = lambda share: sdp.ActiveNeoHookeanMaterialParams(
            passive_isotropic=sdp.NeoHookeanMaterialParams(
                youngs_modulus=get("young", 0) * share, poisson_ratio=get("poisson", 0)
            ),
            active_anisotropic=fibre,
        )
        m.active_neo_hookean, m.density = solid(1.0), whole / float(mesh.sizes(unloaded, cells).sum())
        m.stiffness_damping_coefficient = self.damping(i)
        p.material, p.contact = m, self._touch()
        p.boundary_element_type = getattr(sdp.ActorBoundaryElementType, s.samples)
        more = sdp.experimental.ExperimentalSoftActorParams()
        if loose:  # the cover meets a distance field that bends with the filling
            more.collider_type = sdp.ColliderType.SDF
            more.sdf = sdp.GridSdfParams(
                resolution_mode=sdp.GridSdfResolutionMode.EXPLICIT, resolution_delta=[s.field] * 3
            )
        filling = sdp.experimental.create_soft_actor(self.world, p, more)
        filling.set_node_positions_local(_f(start))
        firm = firmness(scene, self.values, i)
        for k in np.flatnonzero(firm != 1).tolist():
            m.active_neo_hookean = solid(float(firm[k]))
            sdp.experimental.set_soft_material_params_field(filling, m, k)
        self.fillings[i], self.named[i] = filling, [filling]
        if not stiffness:
            self._ask(filling)
            return
        common = {
            "bending_alpha": 0.0, "bending_beta": get("bending", 5e-6), "areal_density": heavy,
            "stiffness_damping_coefficient": s.cloth_damping,
        }  # fmt: skip
        flat, larger = scene.cover_flat.get(i), 1 + get("slack", 0.0)
        if loose:
            seen = scene.cover0[i]
            known = [seen, seen if sheet is None else sheet, *([] if flat is None else [flat])]
            (seen, places, *cut), faces = cloth.finer(known, np.asarray(scene.cover_faces[i], int), s.finer)
            rest = larger * (np.c_[cut[0], np.zeros(len(seen))] if cut else seen)
        else:
            used, faces = np.unique(mesh.surface(cells), return_inverse=True)
            rest, places, faces = larger * unloaded[used], start[used], faces.reshape(-1, 3)
        c = sdp.ShellActorParams()
        c.name = c.layer = f"{i}/cover"
        if loose and flat is not None:  # without a shear of its own it is alike in all directions
            numbers = woven.engine_numbers(stiffness, get("cover_shear", stiffness / 2), what.gathered)
        elif loose:  # nobody knows how it was cut: an even sheet
            numbers = {"membrane_lambda": 0.3 * stiffness, "membrane_mu": 0.4 * stiffness}
        else:  # pulls with 3 k e^2, which has the slope `stiffness` at the strain `toe`; pushes with a hundredth of it
            weak = stiffness / 100
            stiffening = stiffness / (6 * s.toe) / weak
            numbers = {"membrane_lambda": 0.0, "membrane_mu": weak, "membrane_strain_stiffening_scale": stiffening}
        c.material = sdp.ShellMaterialParams(**numbers, **common)
        c.shape = sdp.create_tri_mesh_shape(_f(rest), _i(faces))
        c.contact, c.collider_type = self._touch(), sdp.ColliderType.NONE
        cover = self.covers[i] = self.world.create_shell_actor(c)
        cover.set_node_positions_local(_f(places))
        around = ["support", *self.rigid]
        if loose:  # it is what everything else touches
            self.named[i] = [cover]
            self._ask(cover)
            for layer in around:
                self.world.enable_layer_contact_symmetric(i, layer, False)
            inner = sdp.ContactPairParamsOverride(
                penalty_coefficient=s.inner, coulomb_friction_coefficient=float(get("rub", 0.0))
            )
            self.world.set_contact_pair_params_override(cover.get_handle(), filling.get_handle(), inner)
            return
        self._ask(filling)
        for layer in [*around, i]:
            self.world.enable_layer_contact_symmetric(c.layer, layer, False)
        for k, node in enumerate(used.tolist()):
            self.world.create_deformable_node_to_deformable_node_constraint(
                actor_a=filling.get_handle(),
                actor_b=cover.get_handle(),
                node_index_a=node,
                node_index_b=k,
                stiffness=s.tie,
            )

    def _ask(self, skin: sdp.Actor) -> None:
        for query in (sdp.QueryType.CONTACT_POINTS, sdp.QueryType.TOTAL_CONTACT_FORCE):
            skin.register_query(query)

    def damping(self, i: str) -> float:
        """s. A push of the length T gives back 1 - `loss` of its work when the damping time is about 0.1 loss T."""
        loss = self.values.get(f"/materials/{self.scene.soft[i].material}:loss", 0.0)
        return 0.1 * loss * (self.settings.push or (2.5 if self.scene.ropes else 0.08))

    # --- the start -----------------------------------------------------------------------------------

    def _everywhere(self) -> np.ndarray:
        return np.concatenate([_nodes(a) for a in [*self.fillings.values(), *self.covers.values()]])

    def settle(self, most: int, calm: float, share: float = 0.95) -> float:
        """At most so many steps, until this share of the nodes moves by less than `calm` m in one. Returns by how much it does."""
        before, moved = self._everywhere(), 0.0
        for _ in range(most):
            self.step(STILL)
            now = self._everywhere()
            before, moved = now, float(np.quantile(np.linalg.norm(now - before, axis=1), share))
            if moved < calm:
                break
        return moved

    def wait(self) -> None:
        """Until the last fold of a cover has snapped over, which takes seconds."""
        self.settle(WAIT[0], STIR, share=1.0)
        dt = self.settings.dt or 1 / self.scene.soft_hz
        some, before = max(1, round(0.25 / dt)), self._everywhere()
        for _ in range(WAIT[1] // some):
            for _ in range(some):
                self.step(dt)
            now = self._everywhere()
            if np.linalg.norm(now - before, axis=1).max() < STIR:
                break
            before = now

    def lie(self) -> Places:
        """Where the nodes of every filling and, if it is loose, of its cover are. The world is closed."""
        loose = {i for i, what in self.scene.soft.items() if what.cover == "loose"}
        cover = lambda i: [_nodes(self.covers[i])] if i in loose & set(self.covers) else []
        places = {i: (_nodes(a), *cover(i)) for i, a in self.fillings.items()}
        self.close()
        return places

    @staticmethod
    def start(
        scene: Scene, values: Mapping[str, float], settings: Settings, rest: int | None = None
    ) -> tuple[Places, float]:
        """The shape that each soft thing would have without weight and neighbours, so that with them it lies still where it is seen, with the
        places of its nodes and its loose cover then, and by how much the table is lowered. `rest`: steps at most in which it calms down.
        Without it a scene in which something moves freely waits for the last fold as well: that is a film, and it shows each of them. Where
        things are led somebody asks a question, often hundreds of them."""
        # A cover creeps over its filling until no friction is left to hold it. With a tenth of it that takes a tenth of the time
        rubs = {f"/materials/{what.material}:rub" for what in scene.soft.values()} & set(values)
        slippery = {**values, **{name: 0.1 * values[name] for name in rubs}}
        settings = dataclasses.replace(settings, finer=0)  # the cloth is cut finer afterwards, as it lies then
        roughly = dataclasses.replace(settings, linear=0.1)

        def lie(shapes: Places, low: float, most: int, calm: float) -> Places:
            world = World(scene, slippery, roughly, shapes, low, alone=True)
            world.settle(most, calm)
            return world.lie()

        shapes, low = search(scene.soft0, scene.cells, lie, settings.gap)
        world = World(scene, values, settings, shapes, low, alone=True)
        if (moved := world.settle(rest or REST, CALM)) > RESTLESS:
            raise Lost(f"no rest: 95 % of all nodes still move by up to {1e3 * moved / STILL:.0f} mm/s")
        if rest is None and scene.pos0:
            world.wait()
        places = world.lie()
        for i, (nodes, *_) in places.items():
            if (beside := np.median(np.linalg.norm(nodes - scene.soft0[i], axis=1))) > FAR:
                raise Lost(f"no rest where it is seen: {i} comes to lie {1e3 * beside:.0f} mm beside that")
        return {i: (shapes[i][0], *x) for i, x in places.items()}, low

    # --- running -------------------------------------------------------------------------------------

    def run(self) -> Rollout:
        scene = self.scene
        dt = self.settings.dt or 1 / scene.soft_hz
        steps = round(scene.duration / dt)
        times = scene.t0 + np.arange(steps + 1) * dt
        hands = [Hand(r, scene, self.moving[r.body].get_mass() * geom.GRAVITY, dt) for r in scene.ropes]
        cells = {i: np.asarray(scene.cells[i], int) for i in scene.soft}
        rest = {i: mesh.sizes(self.unloaded[i], c) for i, c in cells.items()}
        bodies = self.moving | self.driven
        states = {i: [np.concatenate(_place(a))] for i, a in bodies.items()}
        shapes = {i: [_nodes(a)] for i, a in self.fillings.items()}
        sheets = {i: [_nodes(a)] for i, a in self.covers.items()}
        ends, overlap, squeeze, unsolved = [], [0.0], [1.0], 0
        first: dict[tuple[str, str], float] = {}
        pushed = {i: [np.zeros(3)] for i in self.driven}
        for k in range(steps):
            for hand in hands:
                hand.act(self.moving[hand.rope.body], times[k], any(hand.rope.body in pair for pair in first))
            ends.append([[*h.low, *h.before, h.pull] for h in hands])
            for i, a in self.driven.items():
                a.set_root_transform(_pose(*self.ways[i].at(i, times[k + 1])))
            unsolved += not self.step(dt)
            for i, a in bodies.items():
                states[i].append(np.concatenate(_place(a)))
            for i, a in self.fillings.items():
                shapes[i].append(_nodes(a))
            for i, a in self.covers.items():
                sheets[i].append(_nodes(a))
            squeeze.append(
                min((float((mesh.sizes(x[-1], cells[i]) / rest[i]).min()) for i, x in shapes.items()), default=1.0)
            )
            for i, a in bodies.items():
                total = np.zeros(3)
                for j in self.fillings:
                    force = -np.array(list(self.named[j][0].get_contact_force_from_actor_world(a)), float)
                    total += force
                    if np.linalg.norm(force) > TOUCH:
                        first.setdefault(tuple(sorted((i, j))), times[k + 1])
                if i in pushed:
                    pushed[i].append(total)
            points = [p for j in self.fillings for p in self.named[j][0].get_contact_points_world()]
            overlap.append(max((-p.distance for p in points), default=0.0))
        ends.append(ends[-1])
        self.close()
        clock = scene.t0 + np.arange(round(scene.duration * scene.record_hz) + 1) / scene.record_hz
        soft_t = scene.t0 + np.arange(int(scene.duration * scene.soft_hz + 1e-6) + 1) / scene.soft_hz
        at = lambda x, when: _between(times, np.asarray(x), when)
        pos, quat = {}, {}
        for i, body in self.rigid.items():
            if i in states:
                series = np.asarray(states[i])
                flip = np.cumprod(np.append(1, np.where((series[1:, 3:] * series[:-1, 3:]).sum(1) < 0, -1, 1)))
                turn = at(series[:, 3:] * flip[:, None], clock)
                pos[i], quat[i] = at(series[:, :3], clock), turn / np.linalg.norm(turn, axis=1, keepdims=True)
            else:
                pos[i], quat[i] = (np.tile(x, (len(clock), 1)) for x in (body.pos, body.quat))
        soft = {i: np.asarray(x) for i, x in shapes.items()}
        cover = {i: np.asarray(sheets[i])[:, : len(x)] for i, x in scene.cover0.items() if i in sheets}
        beside = {i: x[0] - scene.soft0[i] for i, x in soft.items()}
        beside |= {f"{i}/cover": x[0] - scene.cover0[i] for i, x in cover.items()}
        # The engine's own rest lies a little beside the shape that is seen, and that much is taken off what is written down.
        # Around the first touch it is given back at once: there cells are pressed flat, which it would turn inside out.
        start = min(first.values(), default=np.inf)
        hit = [(i, x) for i, x in states.items() if any(i in pair and t == start for pair, t in first.items())]
        for table, seen, end in ((soft, scene.soft0, ""), (cover, scene.cover0, "/cover")):
            for i, x in table.items():
                kept = np.ones((len(times), len(seen[i]), 1))
                for _, way in hit:
                    centre = np.asarray(way)[np.searchsorted(times, start), :2]
                    far = np.linalg.norm(seen[i][:, :2] - centre, axis=1)
                    near = 1 - np.clip((far - NEAR[0]) / (NEAR[1] - NEAR[0]), 0, 1)
                    kept -= (np.clip((times - start) / BACK, 0, 1)[:, None] * near)[..., None]
                table[i] = at(x - kept * beside[i + end], soft_t).astype(np.float32)
        pulls = at(np.asarray(ends).reshape(steps + 1, -1), clock).reshape(len(clock), len(hands), 7)
        edges = {i: scene.cover0[i][f[:, [1, 2, 0]]] - scene.cover0[i][f] for i, f in scene.cover_faces.items()}
        spread = lambda x: (1e3 * np.quantile(np.linalg.norm(x, axis=1), (0.5, 0.95, 1))).round(2).tolist()
        settings = dataclasses.asdict(self.settings) | {
            "dt": dt, "integrator": "backward euler", "unsolved_share": round(unsolved / steps, 4),
            "support": "as given" if scene.support else "endless", "cells": "tetrahedra with one strain each",
            "left_out": ["restitution"], "damping_s": {i: round(self.damping(i), 4) for i in scene.soft},
            "cloth_edges_mm": {
                i: round(1e3 * float(np.median(np.linalg.norm(e, axis=2))) / 2**self.settings.finer, 1) for i, e in edges.items()
            },
            "start": {"shapes_at_most": ROUNDS, "sag_m": CLOSE, "calm_m": CALM, "step_s": STILL},
            "start_beside_mm": {i: spread(x) for i, x in beside.items()},  # half of the nodes, 95 % and the farthest one
        }  # fmt: skip
        return Rollout(
            clock, pos, quat, at(overlap, clock),
            [{"t": float(t), "a": a, "b": b} for (a, b), t in first.items()], f"superdex@{VERSION}", settings,
            soft_t=soft_t, soft=soft, cover=cover, unloaded=self.unloaded,
            squeeze=at(squeeze, clock), driver_force={i: at(x, clock) for i, x in pushed.items()},
            rope_low={h.rope.id: pulls[:, n, :3] for n, h in enumerate(hands)},
            rope_top={h.rope.id: pulls[:, n, 3:6] for n, h in enumerate(hands)},
            rope_pull={h.rope.id: pulls[:, n, 6] for n, h in enumerate(hands)},
        )  # fmt: skip
