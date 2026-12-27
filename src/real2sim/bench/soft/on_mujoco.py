"""The scenes in MuJoCo 4.2.0 (Apache-2.0): `flex` with one body per node, the `discrete` integrator, on the CPU.

Settings its documentation recommends for elastic flexes: steps of 1 to 4 ms, solver Newton, CG for large soft tetrahedral
meshes, tolerance 1e-6, damping 0.002 to 0.05 s, elliptic cones with impratio 10 where things must not creep.
"""

from __future__ import annotations

import time

import mujoco as mj
import numpy as np

from .scene import Array, Run, Scene
from .truth import lame


def run(
    scene: Scene,
    dt: float = 0.002,
    solver: str = "newton",
    iterations: int = 100,
    tolerance: float = 1e-8,
    contact_s: float = 0.001,
    contact_d: tuple[float, float] = (0.99, 0.999),
    budget_s: float = 1e9,
) -> Run:
    """`contact_s`: the time in which a contact closes (solref), `contact_d`: how much of it is a hard constraint (solimp).
    MuJoCo scales both by the mass, so a contact is soft where a node of a few tenths of a gram carries newtons: at 0.004 s and
    0.95 to 0.99 a plate sank 16 mm into a pillow and fell through. `budget_s` ends the run when the wall time is spent."""
    started = time.perf_counter()
    m, names = _compile(scene, dt, solver, iterations, tolerance, contact_s, contact_d)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    law = _LogLaw(scene, m, d) if scene.soft.law == "log" else None
    bodies = [m.body(n).id for n in names]
    geoms = [m.geom(n).id for n in names]
    for i, r in enumerate(scene.rigid):
        d.xfrc_applied[bodies[i], 2] = r.push
    paths = [(m.body_mocapid[bodies[i]], r) for i, r in enumerate(scene.rigid) if r.move == "path"]
    nodes, led = len(scene.soft.x), scene.soft.led
    if led is not None:  # three slides each, in the order of the nodes that are not held
        first = 3 * np.searchsorted(np.flatnonzero(~scene.soft.held), led)
        slides, home = first[:, None] + np.arange(3), scene.soft.x[led]
    node_mass = m.body_mass[m.dof_bodyid] * (m.jnt_type[m.dof_jntid] == mj.mjtJoint.mjJNT_SLIDE) if scene.air else None
    steps = round(scene.duration / dt)
    every = max(1, steps // scene.frames)
    out = Run(*(np.zeros(0) for _ in range(5)), info={"dofs": int(m.nv), "nodes": nodes})
    kept: list[tuple] = []
    counts, spent = 0, 0.0
    for i in range(steps):
        now = time.perf_counter()
        if law:
            law.apply()
        for mocap, r in paths:
            d.mocap_pos[mocap, 2] = r.z((i + 1) * dt)
        if node_mass is not None:
            d.qfrc_applied[:] = -scene.air * node_mass * d.qvel
        if led is not None:
            now_at, then = scene.soft.lead(i * dt), scene.soft.lead((i + 1) * dt)
            d.qpos[slides], d.qvel[slides] = now_at - home, (then - now_at) / dt
        mj.mj_step(m, d)
        spent += time.perf_counter() - now
        counts += int(d.solver_niter[0])
        if i == 0:
            out.load_s, spent = time.perf_counter() - started, 0.0
        if (i + 1) % every == 0 or i == steps - 1:
            x = d.flexvert_xpos.copy()
            if not np.isfinite(x).all() or np.abs(x).max() > 5 or d.warning[mj.mjtWarning.mjWARN_BADQACC].number:
                out.state = f"diverged at {d.time:.3f} s"
                break
            kept.append((d.time, x, d.xpos[bodies][:, 2].copy(), d.xmat[bodies][:, 8].copy(), _forces(m, d, geoms)))
            still = len(kept) > 3 and d.time > 0.5 and np.abs(x - kept[-2][1]).max() < 1e-7
            if scene.stop_when_still and still:
                break
            if spent > budget_s:
                out.state = f"stopped at {d.time:.3f} s"
                break
    out.step_s = spent
    if kept:
        out.t, out.x, out.z, out.up, out.force = (np.array(v) for v in zip(*kept, strict=True))
    out.info["iterations"] = counts / (i + 1)
    return out


def _compile(
    scene: Scene,
    dt: float,
    solver: str,
    iterations: int,
    tolerance: float,
    contact_s: float,
    contact_d: tuple[float, float],
) -> tuple[mj.MjModel, list[str]]:
    s = scene.soft
    spec = mj.MjSpec() if s.cells.shape[1] > 2 else _strand(scene)
    o = spec.option
    o.timestep, o.integrator, o.gravity = dt, mj.mjtIntegrator.mjINT_DISCRETE, (0, 0, -scene.gravity)
    o.solver = mj.mjtSolver.mjSOL_CG if solver == "cg" else mj.mjtSolver.mjSOL_NEWTON
    o.iterations, o.tolerance, o.cone, o.impratio = iterations, tolerance, mj.mjtCone.mjCONE_ELLIPTIC, 10.0
    spec.memory = 600 * 1024**2
    if s.cells.shape[1] == 2:
        return spec.compile(), []
    names, weights = [], s.mass.copy()
    if s.led is not None:
        weights[s.led] = 1e3  # kg: what is led is not moved by the soft thing
    for i, (at, mass, held) in enumerate(zip(s.x, weights, s.held, strict=True)):
        body = spec.worldbody.add_body(name=f"n{i}", pos=at)
        for axis in np.eye(3) if not held else ():
            body.add_joint(type=mj.mjtJoint.mjJNT_SLIDE, axis=axis)
        body.explicitinertial, body.mass, body.inertia = True, mass, [mass * 1e-5] * 3
        body.gravcomp = float(mass == 1e3)
        names.append(body.name)
    contact = {"solref": [contact_s, 1], "solimp": [*contact_d, 0.0005, 0.5, 2]}
    contact |= {"condim": 3 if scene.friction else 1, "friction": [scene.friction, 0.005, 0.0001]}
    flex = spec.add_flex(name="soft")
    flex.dim, flex.vertbody, flex.vert = s.cells.shape[1] - 1, names, []
    flex.elem = s.cells.ravel().tolist()
    flex.young, flex.poisson, flex.damping, flex.radius = s.young, s.poisson, s.loss, s.radius
    flex.selfcollide = mj.mjtFlexSelf.mjFLEXSELF_NONE
    if flex.dim == 3:
        flex.elastic3d = 0 if s.law == "svk" else 1
    if flex.dim == 2:
        flex.thickness, flex.elastic2d = s.thickness, 3
    touches = int(bool(scene.rigid))
    for key, value in (contact | {"contype": touches, "conaffinity": touches}).items():
        setattr(flex, key, value)
    return spec_rigid(spec, scene, contact), [r.name for r in scene.rigid]


def _strand(scene: Scene) -> mj.MjSpec:
    """A discrete elastic rod: only the compiler's own `flexcomp` makes the joints for its twist. Points along x, two of them held."""
    s = scene.soft
    step = s.x[1, 0] - s.x[0, 0]
    return mj.MjSpec.from_string(f"""<mujoco><worldbody><body name="hand">
      <flexcomp name="soft" type="grid" dim="1" count="{len(s.x)} 1 1" spacing="{step} {step} {step}" radius="{s.thickness / 2}"
        pos="{s.x[:, 0].mean()} {s.x[0, 1]} {s.x[0, 2]}" mass="{s.mass.sum()}"><edge equality="true" solref="0.001 1" solimp="0.999 0.9999"/><pin id="0 1"/>
        <elasticity young="{s.young}" poisson="{s.poisson}" damping="{s.loss}"/>
        <contact selfcollide="none" contype="0" conaffinity="0"/></flexcomp></body></worldbody></mujoco>""")


def spec_rigid(spec: mj.MjSpec, scene: Scene, contact: dict) -> mj.MjModel:
    kinds = {"box": mj.mjtGeom.mjGEOM_BOX, "sphere": mj.mjtGeom.mjGEOM_SPHERE, "plane": mj.mjtGeom.mjGEOM_PLANE}
    for r in scene.rigid:
        body = spec.worldbody.add_body(name=r.name, pos=r.pos, mocap=r.move == "path")
        if r.move == "slide":
            body.add_joint(type=mj.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1])
        if r.move == "free":
            body.add_freejoint()
        if r.mass:
            body.explicitinertial, body.mass, body.ipos = True, r.mass, r.centre
            body.inertia = r.inertia if any(r.inertia) else [r.mass * 1e-3] * 3
        # bit 1: the soft thing and what it touches; bit 2: pieces that touch one other piece only
        wanted = 2 if any(q.only == r.name for q in scene.rigid) else 0
        shape = {"contype": 2, "conaffinity": 0} if r.only else {"contype": 1, "conaffinity": 1 | wanted}
        if r.kind == "hull":
            mesh = spec.add_mesh(name=r.name)
            mesh.uservert, mesh.userface = r.verts.ravel().tolist(), r.faces.ravel().tolist()
            shape |= {"type": mj.mjtGeom.mjGEOM_MESH, "meshname": r.name}
        else:
            size = (1, 1, 0.1) if r.kind == "plane" else tuple(r.size) + (0,) * (3 - len(r.size))
            shape |= {"type": kinds[r.kind], "size": size}
        body.add_geom(name=r.name, **contact, **shape)
    return spec.compile()


def _forces(m: mj.MjModel, d: mj.MjData, geoms: list[int]) -> Array:
    """Sum along z of what the soft thing presses on each rigid piece, N."""
    total, one = np.zeros(len(geoms)), np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        for k, geom in enumerate(geoms):
            if geom in (c.geom[0], c.geom[1]):
                mj.mj_contactForce(m, d, i, one)
                along = c.frame.reshape(3, 3).T @ one[:3]
                total[k] += along[2] if c.geom[1] == geom else -along[2]
    return total


class _LogLaw:
    """W = mu/2 (Ic - 3) - mu ln J + lambda/2 (ln J)^2 on top of MuJoCo's stable neo-Hookean cells, renewed before every step.

    Its cells hold V (mu/2 (Ic - 3) - mu/2 (J^2 - 1) + b (J - 1)^2) with b in `flex_stiffness[..., 22]` (user_flexcomp.cc,
    ComputeSNH). b takes the slope of the wanted pressure at the present J, the rest of the pressure is an applied force:
    the law is met exactly where the cell stands and to first order within the step.
    """

    FLOOR = 0.05  # below this J the pressure goes on in a straight line

    def __init__(self, scene: Scene, m: mj.MjModel, d: mj.MjData) -> None:
        s = scene.soft
        self.d, self.mu, self.lam = d, *lame(s.young, s.poisson)
        self.cells = m.flex_elem[: s.cells.size].reshape(-1, 4).copy()  # the compiler reorders them
        self.slot = m.flex_stiffness.reshape(-1)[m.flex_stiffnessadr[0] :][: 24 * len(self.cells)].reshape(-1, 24)
        x = s.x[self.cells]
        self.rest = np.einsum("ci,ci->c", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0])) / 6
        self.start, self.free = (
            s.x,
            np.flatnonzero(np.repeat(~s.held, 3)),
        )  # slides follow the nodes, held nodes have none

    def apply(self) -> None:
        moved = np.zeros(self.start.size)  # `flexvert_xpos` still holds the places before the last step
        moved[self.free] = self.d.qpos[: len(self.free)]
        x = (self.start + moved.reshape(-1, 3))[self.cells]
        a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
        grow = np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], 1)
        ratio = np.einsum("ci,ci->c", a, grow[:, 0]) / (6 * self.rest)
        at = np.maximum(ratio, self.FLOOR)
        slope = (self.mu + self.lam * (1 - np.log(at))) / at**2
        pressure = (-self.mu + self.lam * np.log(at)) / at + slope * (ratio - at)
        half = (slope + self.mu) / 2
        self.slot[:, 22] = np.abs(self.rest) * half
        rest = pressure - (-self.mu * ratio + 2 * half * (ratio - 1))
        pull = -np.sign(self.rest)[:, None, None] * rest[:, None, None] * grow / 6
        out = np.zeros_like(self.start)
        for k in range(3):
            out[:, k] = np.bincount(self.cells[:, 1:].ravel(), pull[:, :, k].ravel(), len(out))
            out[:, k] -= np.bincount(self.cells[:, 0], pull[:, :, k].sum(1), len(out))
        self.d.qfrc_applied[: len(self.free)] = out.ravel()[self.free]
