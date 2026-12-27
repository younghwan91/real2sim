"""The scenes in Newton 1.9.0 (Apache-2.0) with its solver VBD, on Warp 1.20.1. Runs in containers only (`__main__`).

Settings its tuning guide recommends (docs/concepts/simulation_tuning_vbd): steps of 1/600 s and 10 iterations to start with,
more iterations in proportion to the rings of a finer mesh, contact stiffness within 10 times `k_mu`, no steps below 1/3000 s.
A recorded graph of the steps, as in all its examples, on the CPU too (6 to 25 times faster there).
"""

from __future__ import annotations

import copy
import importlib.util
import os
import sys
import tempfile
import time
from importlib.abc import MetaPathFinder
from pathlib import Path

import numpy as np

from .scene import Rigid, Run, Scene
from .truth import lame

KERNELS = "newton._src.solvers.vbd.particle_vbd_kernels"
LAW = '''
@wp.func
def _log_law(J: float, mu: float, lam: float) -> wp.vec2:
    """Pressure dW/dJ and its slope for W = mu/2 (Ic - 3) - mu ln J + lambda/2 (ln J)^2; a straight line below J = 0.05."""
    at = wp.max(J, 0.05)
    slope = (mu + lam * (1.0 - wp.log(at))) / (at * at)
    return wp.vec2((-mu + lam * wp.log(at)) / at + slope * (J - at), slope)


@wp.func
def assemble_tet_vertex_force_and_hessian('''


class _LogLaw(MetaPathFinder):
    """Newton knows one law for solids, the stable neo-Hookean one. This gives it the logarithmic one, in both of its kernels."""

    def find_spec(self, name, path, target=None):
        if name != KERNELS:
            return None
        text = (Path(path[0]) / "particle_vbd_kernels.py").read_text()
        head, line = "\n@wp.func\ndef assemble_tet_vertex_force_and_hessian(", "    s = lmbd_nh * (J - alpha)\n"
        if text.count(head) != 1 or text.count(line) != 2:
            raise ImportError("this is not Newton 1.9.0: the law of solids is written differently")
        text = text.replace(head, LAW)
        text = text.replace(line, "    law = _log_law(J, mu, lmbd)\n    s, lmbd_nh = law[0], law[1]\n")
        place = Path(tempfile.gettempdir()) / "newton_log_law" / "particle_vbd_kernels.py"
        place.parent.mkdir(exist_ok=True)
        part = place.with_suffix(f".{os.getpid()}")
        part.write_text(text)
        part.replace(place)
        return importlib.util.spec_from_file_location(name, place)


def run(
    scene: Scene,
    dt: float = 1 / 600,
    iterations: int = 10,
    device: str = "cpu",
    contact: float = 10.0,
    whole_surface: bool = True,
    tiles: bool | None = None,
    budget_s: float = 1e9,
    cache: str | None = None,
) -> Run:
    """`contact`: stiffness of a contact in N/m over the shear modulus in Pa. `whole_surface`: faces and edges touch, not nodes only."""
    started = time.perf_counter()
    if scene.soft.law == "log" and KERNELS not in sys.modules:
        sys.meta_path.insert(0, _LogLaw())
    import warp as wp

    if cache:
        wp.config.kernel_cache_dir = cache
    wp.config.quiet = True
    wp.init()
    wp.set_device(device)
    import newton

    model, bodies = _build(wp, newton, scene, contact)
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", enable_rigid_soft_full_surface_contact=whole_surface and bool(scene.rigid)
    )
    contacts = pipeline.contacts()
    tiles = device != "cpu" if tiles is None else tiles
    solver = newton.solvers.SolverVBD(
        model, iterations=iterations, particle_enable_tile_solve=tiles, rigid_body_particle_contact_buffer_size=4096
    )
    a, b, control = model.state(), model.state(), model.control()
    seen = solver.observables({"contact_f"}, contacts=contacts) if scene.rigid else None
    drive = _Drive(wp, scene, model, bodies, dt)
    steps = round(scene.duration / dt)
    every = max(2, 2 * (steps // scene.frames // 2))

    def some() -> None:
        nonlocal a, b
        for k in range(every):
            a.clear_forces()
            drive(a, b)
            if scene.rigid:
                pipeline.collide(a, contacts)
            solver.step(a, b, control, contacts, dt, observables=seen if k == every - 1 else None)
            a, b = b, a

    with wp.ScopedCapture() as capture:
        some()
    if device == "cpu":
        drive.start_again(a, b)
    out = Run(*(np.zeros(0) for _ in range(5)), info={"nodes": len(scene.soft.x)})
    kept, spent = [], 0.0
    for i in range(steps // every):
        now = time.perf_counter()
        wp.capture_launch(capture.graph)
        wp.synchronize_device()
        if i == 0:
            out.load_s = time.perf_counter() - started
        else:
            spent += time.perf_counter() - now
        x, t = a.particle_q.numpy().astype(float), (i + 1) * every * dt
        if not np.isfinite(x).all() or np.abs(x).max() > 5:
            out.state = f"diverged at {t:.3f} s"
            break
        kept.append((t, x, *drive.poses(a), drive.forces(seen, contacts)))
        still = len(kept) > 3 and t > 0.5 and np.abs(x - kept[-2][1]).max() < 1e-6
        if scene.stop_when_still and still:
            break
        if spent > budget_s:
            out.state = f"stopped at {t:.3f} s"
            break
    out.step_s = spent * len(kept) / max(1, len(kept) - 1)  # the first graph run counts as loading
    if kept:
        out.t, out.x, out.z, out.up, out.force = (np.array(v) for v in zip(*kept, strict=True))
    return out


def _build(wp, newton, scene: Scene, contact: float):
    s = scene.soft
    mu, lam = lame(s.young, s.poisson)
    ke = contact * mu
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -scene.gravity))
    points = [wp.vec3(*map(float, p)) for p in s.x]
    place = {"pos": wp.vec3(0, 0, 0), "rot": wp.quat_identity(), "scale": 1.0, "vel": wp.vec3(0, 0, 0)}
    b.add_soft_mesh(
        **place, vertices=points, indices=s.cells.ravel().tolist(), density=1.0, k_mu=mu, k_lambda=lam,
        k_damp=s.loss * mu / 2, particle_radius=s.radius,
    )  # fmt: skip
    for i, (mass, held) in enumerate(zip(s.mass, s.held, strict=True)):
        b.particle_mass[i] = 0.0 if held else float(mass)
    shape = newton.ModelBuilder.ShapeConfig()
    shape.ke, shape.kd, shape.mu, shape.density = ke, 0.0, scene.friction, 0.0
    shape.margin, shape.gap, shape.has_particle_collision = 0.0, 0.0, True
    bodies = [_add_rigid(wp, newton, b, r, shape) for r in scene.rigid]
    b.color()
    model = b.finalize()
    model.soft_contact_ke, model.soft_contact_kd, model.soft_contact_mu = ke, 0.0, scene.friction
    return model, bodies


def _add_rigid(wp, newton, b, r: Rigid, shape) -> int:
    at = wp.transform(wp.vec3(*map(float, r.pos)), wp.quat_identity())
    if r.only:
        shape = copy.copy(shape)  # a tray under a weight: hard, and nothing for the nodes
        shape.ke, shape.has_particle_collision = 1e6, False
    if r.move in ("slide", "free"):
        turn = np.diag(r.inertia if any(r.inertia) else [1e-3 * r.mass] * 3)
        weight = {
            "xform": at,
            "mass": r.mass,
            "com": wp.vec3(*r.centre),
            "inertia": wp.mat33(turn),
            "lock_inertia": True,
        }
        body = b.add_body(**weight) if r.move == "free" else b.add_link(**weight)
        if r.move == "slide":
            b.add_articulation([b.add_joint_prismatic(-1, body, axis=(0, 0, 1), parent_xform=at)])
        at = wp.transform_identity()
    elif r.move == "path":
        body, at = b.add_body(xform=at, is_kinematic=True), wp.transform_identity()
    else:
        body = -1
    if r.kind == "plane":
        b.add_ground_plane(height=r.pos[2], cfg=shape)
    elif r.kind == "box":
        b.add_shape_box(body, xform=at, hx=r.size[0], hy=r.size[1], hz=r.size[2], cfg=shape)
    elif r.kind == "sphere":
        b.add_shape_sphere(body, xform=at, radius=r.size[0], cfg=shape)
    else:
        mesh = newton.Mesh(r.verts.astype(np.float32), r.faces.ravel().astype(np.int32))
        b.add_shape_convex_hull(body, xform=at, mesh=mesh, cfg=shape)
    return body


class _Drive:
    """Launches `newton_kernels` before every step."""

    def __init__(self, wp, scene: Scene, model, bodies: list[int], dt: float) -> None:
        self.wp, self.scene, self.bodies, self.model = wp, scene, bodies, model
        self.count = wp.zeros(1, dtype=wp.int32)
        self.dt = dt

        from . import newton_kernels as k

        self.follow, self.tick, self.push, self.air = k.follow, k.tick, k.push, k.air

    def __call__(self, a, b) -> None:
        wp = self.wp
        wp.launch(self.tick, dim=1, inputs=[self.count])
        for body, r in zip(self.bodies, self.scene.rigid, strict=True):
            if r.move == "path":
                for state in (a, b):
                    wp.launch(self.follow, 1, [state.body_q, body, r.pos[2], self.count, r.speed * self.dt])
            if r.push:
                wp.launch(self.push, 1, [a.body_f, body, r.push])
        if self.scene.air:
            wp.launch(
                self.air, a.particle_count, [a.particle_qd, self.model.particle_mass, a.particle_f, self.scene.air]
            )

    def start_again(self, a, b) -> None:
        """Recording on the CPU also runs what it records."""
        fresh = self.model.state()
        for state in (a, b):
            state.assign(fresh)
        self.count.zero_()

    def poses(self, a) -> tuple[np.ndarray, np.ndarray]:
        """Height of every rigid piece and the cosine of its tilt."""
        q = a.body_q.numpy() if any(k >= 0 for k in self.bodies) else None
        z = [r.pos[2] if k < 0 else q[k][2] for k, r in zip(self.bodies, self.scene.rigid, strict=True)]
        up = [1.0 if k < 0 else 1 - 2 * (q[k][3] ** 2 + q[k][4] ** 2) for k in self.bodies]
        return np.array(z, float), np.array(up, float)

    def forces(self, seen, contacts) -> np.ndarray:
        if seen is None:
            return np.zeros(0)
        first, n = contacts.rigid_contact_max, int(contacts.soft_contact_count.numpy()[0])
        f = seen.contact_f.numpy()[first : first + n].reshape(-1, 6)[:, 2]
        shape = contacts.soft_contact_shape.numpy()[:n]
        return np.array([abs(f[shape == k].sum()) for k in range(len(self.bodies))])
