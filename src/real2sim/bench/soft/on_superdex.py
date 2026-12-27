"""The scenes in SuperDex Physics 1.2.0 (first-party code Apache-2.0), on the CPU. Runs in containers only (`__main__`).

Solids (four-node tetrahedra), shells and rigid bodies in one implicit solve; contact is a stiffness per area on sample
points of the soft surface against a distance field of the rigid one. Its documentation recommends steps of 10 to 25 ms and
leaves the solver at 4 Newton iterations and a residual of 1e-3; here it may take more, so that a step is really solved.
"""

from __future__ import annotations

import os
import time

import numpy as np

from .scene import Array, Rigid, Run, Scene, volume
from .truth import lame

BOX = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
BOX_FACES = [
    (0, 1, 3),
    (0, 3, 2),
    (4, 6, 7),
    (4, 7, 5),
    (0, 4, 5),
    (0, 5, 1),
    (2, 3, 7),
    (2, 7, 6),
    (0, 2, 6),
    (0, 6, 4),
]
BOX_FACES += [(1, 5, 7), (1, 7, 3)]


def run(
    scene: Scene,
    dt: float = 0.01,
    iterations: int = 20,
    residual: float = 1e-3,
    contact: float = 1e8,
    method: str = "BACKWARD_EULER",
    threads: int = 0,
    samples: str = "DEFAULT",
    double: bool = False,
    budget_s: float = 1e9,
) -> Run:
    """`contact`: stiffness of a surface in Pa per m of overlap (the maker's default is 1e9, for things of 1000 kg/m3).
    `samples`: contact points per surface triangle, "P1Q3" by default."""
    started = time.perf_counter()
    if double:
        os.environ["SUPERDEX_PRECISION"] = "fp64"
    import superdex.physics as sdp

    sdp.initialize(num_worker_threads=threads)
    world = sdp.create_scene("race")
    world.set_gravity([0, 0, -scene.gravity])
    solver = world.get_solver_params()
    solver.non_linear_solver.max_iter, solver.non_linear_solver.abs_tol = iterations, residual
    solver.integration_method = getattr(sdp.IntegrationMethod, method)
    world.set_solver_params(solver)
    soft = _add_soft(sdp, world, scene, contact, samples)
    law = _OwnLaw(sdp, soft, scene) if scene.soft.law == "log" else None
    rigid = [_add_rigid(sdp, world, scene, r, contact) for r in scene.rigid]
    for r in scene.rigid:
        for other in ("soft", *(q.name for q in scene.rigid)):
            if r.only and other not in (r.only, r.name):
                world.enable_layer_contact_symmetric(r.name, other, False)
    steps = round(scene.duration / dt)
    every = max(1, steps // scene.frames)
    out = Run(*(np.zeros(0) for _ in range(5)), info={"nodes": len(scene.soft.x)})
    kept, spent, asked, stopped = [], 0.0, 0, 0
    for i in range(steps):
        now = time.perf_counter()
        for actor, r in zip(rigid, scene.rigid, strict=True):
            if r.move == "path":
                actor.set_root_transform(sdp.TransformRT(translation=[r.pos[0], r.pos[1], r.z((i + 1) * dt)]))
        if scene.soft.led is not None:
            soft.clear_boundary_conditions()
            at = scene.soft.lead((i + 1) * dt).astype(np.float32).ravel()
            soft.add_boundary_condition_nodes_world(scene.soft.led.astype(np.int32), at)
        if law:
            law.apply()
        world.step(dt)
        spent += time.perf_counter() - now
        if i == 0:
            out.load_s, spent = time.perf_counter() - started, 0.0
        stats = world.get_solver_stats()
        asked += stats.max_non_linear_iters
        stopped += stats.convergence_status != sdp.ConvergenceStatus.CONVERGED
        if (i + 1) % every and i < steps - 1:
            continue
        x, t = _place(soft, np.array(soft.get_node_positions_local()).reshape(-1, 3)), (i + 1) * dt
        if not np.isfinite(x).all() or np.abs(x).max() > 5:
            out.state = f"diverged at {t:.3f} s"
            break
        z = np.array([_height(a, r, t) for a, r in zip(rigid, scene.rigid, strict=True)])
        up = np.array([1.0 if r.move != "free" else _turn(a)[2, 2] for a, r in zip(rigid, scene.rigid, strict=True)])
        force = [
            -soft.get_contact_force_from_actor_world(a)[2] if not r.only else 0.0
            for a, r in zip(rigid, scene.rigid, strict=True)
        ]
        kept.append((t, x, z, up, np.array(force)))
        if scene.stop_when_still and t > 0.5 and len(kept) > 3 and np.abs(x - kept[-2][1]).max() < 1e-6:
            break
        if spent > budget_s:
            out.state = f"stopped at {t:.3f} s"
            break
    out.step_s = spent
    if kept:
        out.t, out.x, out.z, out.up, out.force = (np.array(v) for v in zip(*kept, strict=True))
    out.info |= {"iterations": asked / (i + 1), "unfinished_steps": stopped / (i + 1)}
    sdp.shutdown()
    return out


def _touch(sdp, scene: Scene, contact: float, gap: float = 0.0):
    p = sdp.ContactParams()
    p.penalty_coefficient, p.coulomb_friction_coefficient = contact, scene.friction
    p.penalty_threshold_default, p.penalty_smoothing_half_distance = gap, max(gap / 2, 1e-4)
    return p


def _add_soft(sdp, world, scene: Scene, contact: float, samples: str):
    s = scene.soft
    if s.cells.shape[1] == 2:
        raise NotImplementedError("rods: this version gives out no node positions for them, only displacements")
    if s.cells.shape[1] == 3:
        return _add_sheet(sdp, world, scene, contact)
    params = sdp.SoftActorParams()
    params.name, params.layer = "soft", "soft"
    params.shape = sdp.create_tet_mesh_shape(s.x.astype(np.float32).ravel(), s.cells.astype(np.int32).ravel())
    m = sdp.SoftMaterialParams()
    if s.law == "smith":
        m.type = sdp.SoftMaterialType.NEO_HOOKEAN
        m.neo_hookean = sdp.NeoHookeanMaterialParams(youngs_modulus=s.young, poisson_ratio=s.poisson)
    elif s.law == "svk":
        m.type = sdp.SoftMaterialType.ST_VENANT_KIRCHHOFF
        m.st_venant_kirchhoff = sdp.StVenantKirchhoffMaterialParams(youngs_modulus=s.young, poisson_ratio=s.poisson)
    elif s.law == "arap":
        m.type, m.arap = sdp.SoftMaterialType.ARAP, sdp.ArapMaterialParams(stiffness=s.young)
    elif s.law == "log":
        m.type = sdp.SoftMaterialType.ACTIVE_SHAPE_TARGETING_ARAP
        m.active_shape_targeting_arap = sdp.ActiveShapeTargetingArapMaterialParams(stiffness=s.young)
    else:
        raise ValueError(f"SuperDex has no law {s.law}")
    m.density = float(s.mass.sum() / np.abs(volume(s.x, s.cells)).sum())
    m.stiffness_damping_coefficient = s.loss
    params.material, params.contact = m, _touch(sdp, scene, contact, s.radius)
    params.boundary_element_type = getattr(sdp.ActorBoundaryElementType, samples)
    actor = world.create_soft_actor(params)
    held = np.flatnonzero(s.held)
    if len(held):
        actor.add_boundary_condition_nodes_world_permanent(held.astype(np.int32), s.x[held].astype(np.float32).ravel())
    actor.register_query(sdp.QueryType.NODE_POSITIONS)
    if scene.rigid:
        actor.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
    return actor


def _add_sheet(sdp, world, scene: Scene, contact: float):
    s = scene.soft
    p = sdp.ShellActorParams()
    p.name, p.layer, p.contact = "soft", "soft", _touch(sdp, scene, contact, s.radius)
    p.shape = sdp.create_tri_mesh_shape(s.x.astype(np.float32).ravel(), s.cells.astype(np.int32).ravel())
    plate, membrane = s.young * s.thickness**3 / (12 * (1 - s.poisson**2)), s.young * s.thickness
    p.material = sdp.ShellMaterialParams(
        membrane_lambda=membrane * s.poisson / (1 - s.poisson**2),
        membrane_mu=membrane / (2 * (1 + s.poisson)),
        bending_alpha=plate * s.poisson,
        bending_beta=plate * (1 - s.poisson),
        areal_density=float(s.mass.sum() / _area(s.x, s.cells)),
        mass_damping_coefficient=scene.air,
        stiffness_damping_coefficient=s.loss,
    )
    p.collider_type = sdp.ColliderType.NONE
    actor = world.create_shell_actor(p)
    held = np.flatnonzero(s.held)
    actor.add_boundary_condition_nodes_world_permanent(held.astype(np.int32), s.x[held].astype(np.float32).ravel())
    actor.register_query(sdp.QueryType.NODE_POSITIONS)
    return actor


def _area(x: Array, cells: Array) -> float:
    a, b, c = (x[cells[:, k]] for k in range(3))
    return float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)


class _OwnLaw:
    """Any isotropic law, put in from outside before every step.

    The engine's cell with a target shape S and a stiffness k resists with P = k (F - R S). In the principal frame of F, with
    the wanted stresses p_i at the stretches s_i, S = s_i - p_i / k gives P = p exactly where the cell stands. k is the largest
    slope of the law there, so the step never sees a cell softer than it is. Damping comes out as `loss` times k.
    """

    def __init__(self, sdp, actor, scene: Scene) -> None:
        s = scene.soft
        self.sdp, self.actor, self.cells, (self.mu, self.lam) = sdp, actor, s.cells, lame(s.young, s.poisson)
        x = s.x[s.cells]
        self.back = np.linalg.inv(np.stack([x[:, k] - x[:, 0] for k in (1, 2, 3)], -1))
        self.params = actor.get_soft_material_params()
        self.last = s.x
        self.put = np.full((len(s.cells), 7), np.inf)  # what each cell was given last

    def apply(self) -> None:
        x = np.array(self.actor.get_node_positions_local(), float).reshape(-1, 3) if self.last is None else self.last
        self.last = None
        x = x[self.cells]
        f = np.stack([x[:, k] - x[:, 0] for k in (1, 2, 3)], -1) @ self.back
        square, axes = np.linalg.eigh(np.einsum("cki,ckj->cij", f, f))
        stretch = np.sqrt(np.maximum(square, 0.05**2))
        log = np.log(stretch.prod(1))[:, None]
        stress = self.mu * (stretch - 1 / stretch) + self.lam * log / stretch
        slope = (self.mu + (self.mu + self.lam * (1 - log)) / stretch**2).max(1)
        target = np.einsum("cik,ck,cjk->cij", axes, stretch - stress / slope[:, None] - 1, axes)
        six = np.stack([target[:, i, j] for i, j in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))], 1)
        # one call per cell is dear: only cells whose stress would be off by more than a thousandth of the stiffness
        new = np.column_stack([slope, six])
        stale = np.flatnonzero((np.abs(new - self.put) > 1e-3 * np.r_[self.mu, np.ones(6)]).any(1))
        self.put[stale] = new[stale]
        own, put = self.params.active_shape_targeting_arap, self.sdp.experimental.set_soft_material_params_field
        for k, stiff, shape in zip(stale.tolist(), slope[stale].tolist(), six[stale].tolist(), strict=True):
            own.stiffness, own.shape_target_tensor = stiff, shape
            put(self.actor, self.params, k)


def _add_rigid(sdp, world, scene: Scene, r: Rigid, contact: float):
    p = sdp.RigidActorParams()
    p.name, p.layer, p.is_static = r.name, r.name, r.move in ("still", "path")
    p.contact = _touch(sdp, scene, contact, scene.soft.radius)
    p.world_from_local = sdp.TransformRT(translation=list(r.pos))
    if r.kind == "plane":
        p.shape = sdp.create_plane_shape(normal=[0, 0, 1], distance=0.0)
    elif r.kind == "sphere":
        p.shape = sdp.create_sphere_shape([0, 0, 0], r.size[0])
    else:
        box = r.kind == "box"
        verts, faces = (BOX * r.size, np.array(BOX_FACES)) if box else (r.verts, r.faces)
        p.shape = sdp.create_tri_mesh_shape(verts.astype(np.float32).ravel(), faces.astype(np.int32).ravel())
        p.collider_type = sdp.ColliderType.BOX if box else sdp.ColliderType.AUTO
    if not p.is_static:
        p.mass, p.center_of_mass = r.mass, list(r.centre)
        p.moment_of_inertia = [r.inertia[0], 0, 0, r.inertia[1], 0, r.inertia[2]]
    actor = world.create_rigid_actor(p)
    if r.move == "slide":
        centre = np.add(r.pos, r.centre)
        actor.add_boundary_condition_dofs_world_permanent([0, 1, 3, 4, 5], [centre[0], centre[1], 0, 0, 0])
    if r.push:
        actor.set_external_forces_on_dofs([2], [r.push])
    return actor


def _turn(actor) -> Array:
    q = actor.get_root_transform().rotation
    x, y, z, w = (q[k] for k in range(4))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _place(actor, local: Array) -> Array:
    """The engine lets an actor's frame follow it; back to the world."""
    return local @ _turn(actor).T + np.array(list(actor.get_root_transform().translation))


def _height(actor, r: Rigid, t: float) -> float:
    return r.z(t) if r.move == "path" else float(list(actor.get_root_transform().translation)[2])
