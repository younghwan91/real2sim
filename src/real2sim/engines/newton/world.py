"""One run in Newton: from a scene and numbers to nodes and bodies, step by step, and back to a `Rollout`. Container
only.

Filling, cloth and what lies on them are one minimisation per step (`SolverVBD`, vertex block descent). Cloth and
filling meet in Newton's own self-contact with Planar DAT, which lets no node through another surface.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from collections.abc import Mapping

import mujoco
import numpy as np
from scipy.spatial import cKDTree

from ...contract import Refused, Rollout, Scene, firmness, geom, mesh
from . import DENSITY, VERSION, Settings, cover, geometry, newton_kernels

newton_kernels.install()
import newton
import warp as wp
from newton._src.geometry.kernels import create_soft_contacts

from . import laws, steps

SKIN = 1e-3  # m, from here on cloth touches a rigid thing
LOST = (
    5.0  # mm; when 95 % of the filling's nodes do not come closer than this to where they were seen, a run is given up
)
DAMPING = 2.5e-4  # s, of cloth and contacts: a quarter of the time in which a stretch dies out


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
            inertia = turn @ np.diag(body.inertia) @ turn.T
            out[i] = Rigid(parts, float(body.mass[0]), inertia, np.array(body.pos), np.array(body.quat))
        return out


@dataclasses.dataclass
class Thing:
    """Where the parts of one soft thing are among the nodes and cells of the model."""

    cells: np.ndarray
    nodes: slice
    first_cell: int
    damping: float  # s
    cloth: cover.Cloth | None = None
    cloth_nodes: slice = slice(0, 0)
    ties: tuple[np.ndarray, np.ndarray] | None = None  # how the nodes of `Scene.cover0` hang on the cloth


class World:
    def __init__(
        self, scene: Scene, values: Mapping[str, float], settings: Settings, cloths: Mapping[str, cover.Cloth]
    ) -> None:
        self.scene, self.values, self.settings = scene, values, settings
        self.per = 2 * math.ceil(settings.hz / scene.soft_hz / 2)  # even, so that the two states end as they began
        self.dt = 1 / (self.per * scene.soft_hz)
        self.build = newton.ModelBuilder(gravity=(0.0, 0.0, -geom.GRAVITY))
        self.rub = max(self._of(i, "rub", 1e-3) for i in scene.soft)
        self.rigid, self.moving, self.shapes = Rigid.read(scene), [], []  # shapes: whose each one is
        self.shows_folds = 1.0
        self.things = {i: self._soft(i, cloths.get(i)) for i in scene.soft}
        self._hard()
        self.build.color(include_bending=True)
        self.model = m = self.build.finalize(device=settings.device)
        m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_mu = settings.contact, DAMPING * settings.contact, self.rub
        self.start = m.particle_q.numpy().astype(float)
        self.touch = steps.Touch(m, self._pairs(), create_soft_contacts)
        self.solver = steps.Solver(
            m, iterations=settings.sweeps, particle_enable_self_contact=True, particle_self_contact_margin=settings.gap,
            particle_self_contact_gap=settings.gap, particle_vertex_contact_buffer_size=64,
            particle_edge_contact_buffer_size=192, rigid_body_particle_contact_buffer_size=8192, friction_epsilon=1e-3,
        )  # fmt: skip
        self.states, self.control = (m.state(), m.state()), m.control()

    def _of(self, i: str, key: str, absent: float | None = 0.0) -> float | None:
        return self.values.get(f"/materials/{self.scene.soft[i].material}:{key}", absent)

    # --- what is in it -----------------------------------------------------------------------------

    def _soft(self, i: str, cloth: cover.Cloth | None) -> Thing:
        scene, s, b, still = self.scene, self.settings, self.build, wp.vec3(0.0)
        nodes, cells = np.asarray(scene.soft0[i], float), np.asarray(scene.cells[i], int)
        young, poisson = self._of(i, "young") * firmness(scene, self.values, i), self._of(i, "poisson")
        mu, la = young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))
        push = s.push or (2.5 if scene.ropes or "driver" in scene.roles.values() else 0.08)
        lag = 0.1 * self._of(i, "loss") * push
        # Newton damps the squared stretches, which grow twice as fast as the stretches, and so does their force: a
        # quarter
        mixed = np.array([laws.mix(d, self._of(i, "exponent", 3.0)) for d in lag * young / 4])
        density, share = self.values.get(f"/objects/{i}:density", DENSITY), 0.0
        if cloth:  # the weight of the cloth is a part of the thing's
            whole = density * scene.soft[i].volumes(nodes, cells).sum()
            share = geometry.panels(cloth.flat, cloth.faces)[1].sum() * s.cloth / whole
            if share > 0.9:
                raise Refused("impossible_value", f"{i} weighs {whole:.3g} kg, its cloth alone {share * whole:.3g} kg")
        first = b.particle_count
        b.add_soft_mesh(
            pos=still, rot=wp.quat_identity(), scale=1.0, vel=still, vertices=[wp.vec3(*v) for v in nodes.tolist()],
            indices=cells.ravel().tolist(), density=density * (1 - share), k_mu=mu, k_lambda=la, k_damp=mixed,
            particle_radius=SKIN / 2 if cloth else SKIN,
        )  # fmt: skip
        thing = Thing(cells, slice(first, b.particle_count), b.tet_count - len(cells), lag)
        if cloth:
            self._cloth(i, thing, cloth)
        return thing

    def _cloth(self, i: str, thing: Thing, cloth: cover.Cloth) -> None:
        scene, s, b, still = self.scene, self.settings, self.build, wp.vec3(0.0)
        first, tri, hinge = b.particle_count, b.tri_count, b.edge_count
        pull, shear, larger = self._of(i, "cover"), self._of(i, "cover_shear", None), 1 + self._of(i, "slack")
        rough = np.random.default_rng(0).uniform(0, 2e-4, (len(cloth.nodes), 1))  # or nothing tells it where to fold
        x = cloth.nodes + rough * geometry.normals(cloth.nodes, cloth.faces)
        b.add_cloth_mesh(
            pos=still, rot=wp.quat_identity(), scale=1.0, vel=still, vertices=[wp.vec3(*v) for v in x.tolist()],
            indices=cloth.faces.ravel().tolist(), density=0.0, edge_ke=1.0, edge_kd=0.0, particle_radius=SKIN,
        )  # fmt: skip
        if b.tri_count - tri != len(cloth.faces):
            raise ValueError(f"the cloth of {i} has a triangle without an area")
        flat = cloth.flat * larger
        edges, area = geometry.panels(flat, cloth.faces)
        b.tri_poses[tri:], b.tri_areas[tri:] = np.linalg.inv(edges).tolist(), area.tolist()
        weight = area * s.cloth / larger**2 / 3
        b.particle_mass[first:] = np.bincount(cloth.faces.ravel(), np.repeat(weight, 3), len(x)).tolist()
        corners = cloth.nodes[cloth.faces]
        size = np.mean([np.linalg.norm(corners[:, j] - corners[:, k], axis=1) for j, k in ((0, 1), (1, 2), (2, 0))], 0)
        self.shows_folds = min(self.shows_folds, float(area[size <= s.folds].sum() / area.sum()))
        rows = [(*laws.sheet(pull, shear, DAMPING * pull, slack), 0.0, 0.0) for slack in (False, True)]
        b.tri_materials[tri:] = [rows[int(big)] for big in size > s.folds]
        # hinges: bending stiffness times edge^2 over the area of both triangles, per angle^2; none across the seam;
        # stiffer beside it, where the cloth lies double and is stitched
        e = np.array(b.edge_indices[hinge:]) - first
        along = flat[e[:, 3]] - flat[e[:, 2]]
        beside = [flat[e[:, k]] - flat[e[:, 2]] for k in (0, 1)]
        both = sum(np.abs(along[:, 0] * a[:, 1] - along[:, 1] * a[:, 0]) for a in beside) / 2
        thick = scene.soft[i].thickness
        bend = self._of(i, "bending", pull * thick**2 / 12 / (1 - laws.NARROW**2))
        long = np.linalg.norm(along, axis=1)  # Newton multiplies by it once
        stiff = np.where(cloth.side[e[:, 0]] * cloth.side[e[:, 1]] < 0, 0.0, bend * long / both)
        near = cKDTree(cloth.nodes[: cloth.seam]).query(cloth.nodes)[0] < s.stitched
        stiff = np.where(near[e].all(1), stiff * s.stitches, stiff)
        b.edge_rest_length[hinge:] = long.tolist()
        b.edge_bending_properties[hinge:] = [(k, 0.01 * k) for k in stiff.tolist()]
        line, after = np.arange(cloth.seam), np.roll(np.arange(cloth.seam), -1)
        cord = np.linalg.norm(flat[line] - flat[after], axis=1) * (1 - scene.soft[i].gathered)
        for j, k, length in zip(line, after, cord):
            b.add_spring(first + int(j), first + int(k), s.cord / length, 0.0, control=0.0)
        b.spring_rest_length[-len(cord) :] = cord.tolist()
        thing.cloth, thing.cloth_nodes = cloth, slice(first, b.particle_count)
        cut = scene.cover_flat[i]
        thing.ties = geometry.tie(cut, geometry.sides(scene.cover_faces[i], cut), cloth)

    def _hard(self) -> None:
        """The table and the rigid things. They do not touch each other."""
        scene, b, s = self.scene, self.build, self.settings
        soft = scene.surfaces[next(iter(scene.soft))]

        def feel(surface: str) -> newton.ModelBuilder.ShapeConfig:
            """Newton takes the geometric mean of both sides, and the side of the soft things is `rub`."""
            wanted = self.values[f"/pairs/{'__'.join(sorted((soft, surface)))}:friction"]
            return newton.ModelBuilder.ShapeConfig(
                density=0.0, ke=s.contact, kd=DAMPING * s.contact, mu=wanted**2 / self.rub, gap=0.0
            )

        if scene.support:
            corners = np.asarray(scene.support, float)
            block = mesh.hull(np.concatenate([np.c_[corners, np.full(len(corners), z)] for z in (-SKIN, -0.1)]))
            shape = newton.Mesh(block.vertices, block.faces.ravel(), compute_inertia=False)
            b.add_shape_mesh(-1, mesh=shape, cfg=feel("support"))
        else:
            b.add_ground_plane(height=-SKIN, cfg=feel("support"))
        self.shapes.append("support")
        for i, body in self.rigid.items():
            index, at, role = -1, None, scene.roles[i]
            if role == "static":
                at = _pose(body.pos, body.quat)
            else:
                share = self.values.get(f"/objects/{i}:density", DENSITY) / DENSITY
                pos, quat = (scene.pos0, scene.quat0) if role == "dynamic" else (scene.driver_pos, scene.driver_quat)
                first = (pos[i], quat[i]) if role == "dynamic" else (pos[i][0], quat[i][0])
                index = b.add_body(
                    xform=_pose(*first), mass=body.mass * share, lock_inertia=True, is_kinematic=role == "driver",
                    inertia=wp.mat33(*(body.inertia * share).ravel().tolist()),
                )  # fmt: skip
                self.moving.append(i)
            for part in body.parts:
                shape = newton.Mesh(part.vertices, part.faces.ravel(), compute_inertia=False)
                b.add_shape_mesh(index, xform=at, mesh=shape, cfg=feel(scene.surfaces[i]))
                self.shapes.append(i)

    def _pairs(self) -> np.ndarray:
        """Which nodes are looked at with which shapes: a still thing only with those that start within 15 cm of it."""
        out = []
        for k, i in enumerate(self.shapes):
            near = np.arange(len(self.start))
            if i != "support" and self.scene.roles[i] == "static":
                part = self.rigid[i].parts[self.shapes[:k].count(i)]
                x = part.vertices @ geom.quat_to_mat(self.rigid[i].quat).T + self.rigid[i].pos
                near = near[((self.start > x.min(0) - 0.15) & (self.start < x.max(0) + 0.15)).all(1)]
            out.append(np.stack([near, np.full(len(near), k)], -1))
        return np.concatenate(out)

    # --- running -----------------------------------------------------------------------------------

    def _set(self, nodes: np.ndarray) -> None:
        """Both states: the nodes at rest at these places, the rigid things as at t0."""
        m, speeds = self.model, np.zeros((self.model.body_count, 6), np.float32)
        for k, i in enumerate(self.moving):
            if self.scene.roles[i] == "dynamic":
                speeds[k] = [*self.scene.linvel0[i], *self.scene.angvel0[i]]
        for state in self.states:
            state.particle_q.assign(nodes.astype(np.float32))
            state.particle_qd.zero_()
            if m.body_count:
                state.body_q.assign(m.body_q)
                state.body_qd.assign(speeds)
        self.solver.before.zero_()
        self.solver.reset(self.states[0], flags=0)  # it takes speeds from the poses it remembers

    def _nodes(self) -> np.ndarray:
        """Where the nodes are now: a copy, for on a CPU Warp shows its own memory, which goes on changing."""
        return self.states[0].particle_q.numpy().copy()

    def _loop(self, step, count: int):
        """`count` steps, an even number, as one call; on a graphics card recorded once. The states are used up by
        it."""

        def plain() -> None:
            for _ in range(count // 2):
                step(self.states[0], self.states[1])
                step(self.states[1], self.states[0])

        if not self.model.device.is_cuda:
            return plain
        step(self.states[0], self.states[1])  # loads the kernels, which a recording cannot
        step(self.states[1], self.states[0])
        with wp.ScopedCapture(device=self.model.device) as capture:
            plain()
        return lambda: wp.capture_launch(capture.graph)

    def unload(self) -> tuple[np.ndarray, list[float]]:
        """Finds the shape without weight of every filling, `rest`: it comes to rest without the things that move, the
        error is taken off its unloaded nodes, and it begins again from what is seen. The cloth keeps its cut. Returns
        the places at rest and how far off 95 % of the nodes were before each correction and after the last, mm."""
        m, off, missed = self.model, None, []
        self.rest = {i: self.start[t.nodes].copy() for i, t in self.things.items()}
        away = wp.array([[0, 0, 5.0 + k, 0, 0, 0, 1] for k in range(m.body_count)], dtype=wp.transform, device=m.device)

        def quiet(a, b) -> None:
            a.clear_forces()
            if m.body_count:
                a.body_q.assign(away)
                a.body_qd.zero_()
            slower = 0.97 ** (600 * self.dt)
            wp.launch(steps.calm, dim=m.particle_count, inputs=[slower], outputs=[a.particle_qd], device=m.device)
            self.solver.step(a, b, self.control, self.touch.find(a), self.dt)

        tenth = self._loop(quiet, 2 * round(0.05 / self.dt))
        for turn in range(self.settings.corrections + 1):
            self._set(self.start)
            for _ in range(4):
                tenth()
            settled = self._nodes()
            off = settled - self.start
            far = np.concatenate([np.linalg.norm(off[t.nodes], axis=1) for t in self.things.values()])
            missed.append(round(1e3 * float(np.percentile(far, 95)), 2))
            if turn < self.settings.corrections:
                poses = m.tet_poses.numpy()
                for i, t in self.things.items():
                    self.rest[i] -= off[t.nodes]
                    corners = self.rest[i][t.cells]
                    edges = np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2)
                    poses[t.first_cell : t.first_cell + len(t.cells)] = np.linalg.inv(edges)
                m.tet_poses.assign(poses)
        return settled, missed

    def run(self) -> Rollout | None:
        scene, m, dt = self.scene, self.model, self.dt
        settled, missed = self.unload()
        if not missed[-1] < LOST:
            warnings.warn(
                f"a run is given up: no shape without load was found, it starts {missed[-1]} mm off", stacklevel=2
            )
            return None
        frames = int(scene.duration * scene.soft_hz + 1e-6)
        times = scene.t0 + np.arange(frames * self.per + 1) * dt
        spans = [(t.nodes.start, max(t.nodes.stop, t.cloth_nodes.stop)) for t in self.things.values()]
        note = steps.Notes(m, len(times) - 1, spans, len(self.shapes))
        weights = {i: float(m.body_mass.numpy()[k]) * geom.GRAVITY for k, i in enumerate(self.moving)}
        hands = [
            steps.Hand(m, r, scene, self.moving.index(r.body), weights[r.body], note.count, dt) for r in scene.ropes
        ]
        ways = steps.ways(m, scene, self.moving, times) if "driver" in scene.roles.values() else None
        watched = None
        if ways is not None:
            watched = self.solver.observables([self.solver.ObservableKind.CONTACT_F], contacts=self.touch.contacts)

        def step(a, b) -> None:
            a.clear_forces()
            if ways is not None:
                wp.launch(steps.lead, dim=m.body_count, inputs=[ways, note.clock], outputs=[a.body_q], device=m.device)
            c = self.touch.find(a)
            note.before(a, c)
            for hand in hands:
                hand.act(a, note.clock, note.touched)
            self.solver.step(a, b, self.control, c, dt, observables=watched)
            note.after(b, c, watched)

        one = self._loop(step, self.per)
        self._set(settled)
        note.reset(self.states[0])
        for hand in hands:
            hand.reset()
        shots = [self._nodes()]
        for k in range(frames):
            one()
            shots.append(self._nodes())
            if not np.isfinite(shots[-1]).all() or np.abs(shots[-1]).max() > 1e3:
                gone = scene.t0 + (k + 1) / scene.soft_hz
                warnings.warn(f"a run is given up at {gone:.3f} s: it left the finite numbers", stacklevel=2)
                return None
        for i, low in self._lowest(note).items():
            if low < -SKIN:
                warnings.warn(
                    f"a run is given up: {i} falls on the table, and rigid things do not touch here", stacklevel=2
                )
                return None
        return self._rollout(np.asarray(shots), times, note, hands, missed)

    def _lowest(self, note: steps.Notes) -> dict[str, float]:
        """m, how low any corner of every free rigid thing has been."""
        out, poses = {}, note.read()[0][:: self.per]
        for k, i in enumerate(self.moving):
            if self.scene.roles[i] == "dynamic":
                up = geom.quat_to_mat(np.roll(poses[:, k, 3:], 1, 1))[:, 2]
                corners = np.concatenate([part.vertices for part in self.rigid[i].parts])
                out[i] = float((up @ corners.T + poses[:, k, 2:3]).min())
        return out

    def _rollout(
        self, shots: np.ndarray, times: np.ndarray, note: steps.Notes, hands: list[steps.Hand], missed: list[float]
    ) -> Rollout:
        scene, things = self.scene, self.things
        clock = scene.t0 + np.arange(round(scene.duration * scene.record_hz) + 1) / scene.record_hz
        soft_t = scene.t0 + np.arange(len(shots)) / scene.soft_hz
        at = lambda x, own=times: geometry.between(own, np.asarray(x), clock)
        poses, overlap, first, force = note.read()
        pos, quat = {}, {}
        for i, body in self.rigid.items():
            if i in self.moving:
                series = poses[:, self.moving.index(i)]
                turn = at(geometry.one_side(np.roll(series[:, 3:], 1, 1)))
                pos[i], quat[i] = at(series[:, :3]), turn / np.linalg.norm(turn, axis=1, keepdims=True)
            else:
                pos[i], quat[i] = (np.tile(x, (len(clock), 1)) for x in (body.pos, body.quat))
        # The engine's own rest lies a little beside the shape that is seen; that much is taken off everything written
        # down.
        beside = {i: shots[0, t.nodes] - scene.soft0[i] for i, t in things.items()}
        self.cloths = {i: (t.cloth, shots[:, t.cloth_nodes]) for i, t in things.items() if t.cloth}
        cloth = {
            i: scene.cover0[i] + mesh.carry(x - x[0], *things[i].ties).astype(np.float32)
            for i, (_, x) in self.cloths.items()
        }
        sizes = {i: mesh.sizes(self.rest[i], t.cells) for i, t in things.items()}
        small = [
            min(float((mesh.sizes(x[t.nodes], t.cells) / sizes[i]).min()) for i, t in things.items()) for x in shots
        ]
        firsts = [
            {"t": float(times[k]), "a": min(pair), "b": max(pair)}
            for pair, k in geometry.earliest(first, list(things), self.shapes).items()
        ]
        ends = {h.rope.id: h.read() for h in hands}
        settings = dataclasses.asdict(self.settings) | {
            "solver": "vertex block descent with Planar DAT", "steps_per_second": round(1 / self.dt),
            "unloaded_off_mm": missed, "damping_s": {i: round(t.damping, 4) for i, t in things.items()},
            "support": "as given" if scene.support else "endless", "cells": "tetrahedra with one strain each",
            "cloth_nodes": {i: len(c.nodes) for i, (c, _) in self.cloths.items()},
            "cloth_that_shows_folds": round(self.shows_folds, 3), "friction_of_cloth_on_cloth": self.rub,
            "rigid_things_touch_each_other": False,
            "start_beside_mm": {i: round(1e3 * float(np.linalg.norm(x, axis=1).max()), 2) for i, x in beside.items()},
        }  # fmt: skip
        return Rollout(
            clock, pos, quat, at(overlap), firsts, f"newton@{VERSION}", settings,
            soft_t=soft_t, soft={i: (shots[:, t.nodes] - beside[i]).astype(np.float32) for i, t in things.items()},
            cover={i: x.astype(np.float32) for i, x in cloth.items()}, unloaded=self.rest, squeeze=at(small, soft_t),
            driver_force={i: at(force[:, k]) for k, i in enumerate(self.moving) if scene.roles[i] == "driver"},
            rope_low={i: at(x[:, :3]) for i, x in ends.items()}, rope_top={i: at(x[:, 3:6]) for i, x in ends.items()},
            rope_pull={i: at(x[:, 6]) for i, x in ends.items()},
        )  # fmt: skip


def _pose(pos: np.ndarray, quat: np.ndarray) -> wp.transform:
    """Newton has the real part of a quaternion last."""
    return wp.transform(wp.vec3(*np.asarray(pos, float).tolist()), wp.quat(*np.roll(quat, -1).tolist()))
