"""The scene file and the true motion.

`write_scene` makes the `Scene` artifact, whose `scene.xml` is geometry only. `simulate` adds what `Params` says and
steps MuJoCo. It is the bench's own small engine adapter and differs from the one it tests on purpose: half the time
step, a third of the contact time, and rounded boxes as hulls. A fit that only works with the truth's own settings
would promise an accuracy that no real clip gives.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import brentq

from ..contract import Params, Rollout, Scene, geom
from ..contract.mesh import box, write_obj
from .stage import Body, Stage

DENSITY = 1000.0  # what the inertia in scene.xml stands for
RECORD_HZ = 480.0
MARGIN_S = 0.5  # a driver's series goes on this long before and after the clip: room for a delay
STEPS = 8  # physics steps of 0.26 ms per recorded sample
CONTACT = (0.0015, 1.0)  # time constant in s and damping ratio of contacts that do not bounce
SPRING = 1000.0  # rad/s, of contacts that bounce: they last about 3 ms
IMPEDANCE = (0.95, 0.95, 0.001, 0.5, 2)  # constant, so that the two numbers above mean what they say


def write_scene(stage: Stage, folder: Path, seconds: float) -> Scene:
    mjcf = folder / "mjcf"
    (mjcf / "meshes").mkdir(parents=True)
    meshes = {name: mesh for b in stage.bodies for name, mesh in b.hulls.items()}
    for name, mesh in meshes.items():
        write_obj(mjcf / "meshes" / name, mesh)
    lines = [
        f'<mujoco model="{stage.name}">',
        '  <compiler angle="radian" meshdir="meshes"/>',
        '  <size nuser_geom="1"/>',
        "  <asset>",
        *(f'    <mesh name="{Path(name).stem}" file="{name}"/>' for name in meshes),
        "  </asset>",
        "  <worldbody>",
        '    <geom name="support" type="plane" size="0 0 1"/>',
        *(line for b in stage.bodies for line in _body_xml(b)),
        "  </worldbody>",
        "</mujoco>",
    ]
    (mjcf / "scene.xml").write_text("\n".join(lines) + "\n")
    dynamic = [b for b in stage.bodies if b.role == "dynamic"]
    t = np.arange(round((seconds + 2 * MARGIN_S) * RECORD_HZ) + 1) / RECORD_HZ - MARGIN_S
    driven = {b.id: b.motion(t) for b in stage.bodies if b.motion}
    made = Scene(
        mjcf,
        roles={b.id: b.role for b in stage.bodies},
        surfaces={b.id: b.surface for b in stage.bodies},
        metric=True,
        duration=seconds,
        record_hz=RECORD_HZ,
        pos0={b.id: b.pos for b in dynamic},
        quat0={b.id: b.quat for b in dynamic},
        linvel0={b.id: b.linvel for b in dynamic},
        angvel0={b.id: b.angvel for b in dynamic},
        driver_t={i: t for i in driven},
        driver_pos={i: pos for i, (pos, _) in driven.items()},
        driver_quat={i: quat for i, (_, quat) in driven.items()},
    )
    return Scene.load(made.save(folder))


def _body_xml(b: Body) -> list[str]:
    mass = DENSITY * b.volume
    head = f'    <body name="{b.id}" pos="{_n(b.pos)}" quat="{_n(b.quat)}"'
    lines = [head + ' mocap="true">'] if b.role == "driver" else [head + ">", f'      <freejoint name="{b.id}"/>']
    lines.append(f'      <inertial pos="0 0 0" quat="{_n(b.inertia_quat)}" mass="{mass:.12g}" '
                 f'diaginertia="{_n(b.inertia * mass)}"/>')  # fmt: skip
    for i, s in enumerate(b.shapes):
        if s.kind == "convex":
            what = f'type="mesh" mesh="{Path(s.mesh).stem}"'
        else:  # MuJoCo takes half sizes
            size = {"box": [x / 2 for x in s.size], "sphere": s.size}.get(s.kind) or [s.size[0], s.size[1] / 2]
            what = f'type="{s.kind}" size="{_n(size)}" user="{_n([s.rounding])}"'
        lines.append(f'      <geom name="{b.id}_{i}" {what} pos="{_n(s.pos)}" quat="{_n(s.quat)}"/>')
    return [*lines, "    </body>"]


def _n(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.12g}" for v in values)


def simulate(scene: Scene, params: Params) -> Rollout:
    model = _model(scene, params)
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    count = round(scene.duration * scene.record_hz) * STEPS + 1
    clock = scene.t0 + np.arange(count) * dt
    where = {i: (model.joint(i).qposadr[0], model.joint(i).dofadr[0]) for i in scene.roles}
    for i, (q, v) in where.items():
        if scene.roles[i] == "dynamic":
            data.qpos[q : q + 7] = np.concatenate([scene.pos0[i], scene.quat0[i]])
            data.qvel[v : v + 6] = _velocity(scene.linvel0[i], scene.angvel0[i], scene.quat0[i])
    drivers = {i: _schedule(scene, i, clock) for i in scene.driver_t}
    names = ["support", *(model.body(i).name for i in range(1, model.nbody))]
    owner = model.geom_bodyid
    states, overlap, touches = np.empty((count, model.nq)), np.zeros(count), {}
    for n in range(count):
        for i, (pose, velocity) in drivers.items():
            q, v = where[i]
            data.qpos[q : q + 7], data.qvel[v : v + 6] = pose[n], velocity[n]
        states[n] = data.qpos
        mujoco.mj_step(model, data)  # finds the contacts of the state above, then moves on
        overlap[n] = max(0.0, -data.contact.dist.min(initial=0.0))
        for pair in {tuple(p) for p in np.sort(owner[data.contact.geom], axis=1).tolist()} - touches.keys():
            touches[pair] = clock[n]
    contacts = [dict(t=float(t), **dict(zip("ab", sorted(names[i] for i in pair)))) for pair, t in touches.items()]
    settings = {
        "dt": dt, "integrator": "implicitfast", "solver": "Newton", "cone": "elliptic", "impratio": model.opt.impratio,
        "tolerance": model.opt.tolerance, "solref": list(CONTACT), "solimp": list(IMPEDANCE), "bounce_rad_s": SPRING,
        "rounded_box": "convex hull",
    }  # fmt: skip
    pick = slice(None, None, STEPS)
    pos = {i: states[pick, q : q + 3] for i, (q, _) in where.items()}
    quat = {i: states[pick, q + 3 : q + 7] for i, (q, _) in where.items()}
    engine = f"mujoco@{mujoco.__version__}"
    return Rollout(clock[pick], pos, quat, overlap[pick], contacts, engine, settings)


def _model(scene: Scene, params: Params) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(scene.xml))
    spec.option.timestep = 1 / scene.record_hz / STEPS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.tolerance = 1e-10
    for i, role in scene.roles.items():
        b = spec.body(i)
        if role == "driver":
            # A mocap body counts as standing still in contacts: it would push, but drag nothing along. A body that
            # is too heavy for anything to move, with its state set at every step, has its real velocity.
            b.mocap = False
            b.add_freejoint(name=i)
            b.explicitinertial, b.mass, b.inertia, b.gravcomp = True, 1e6, [1e6] * 3, 1
        elif role == "dynamic":
            density = params.values.get(f"/objects/{i}:density")
            share = density.value / DENSITY if density else 1.0
            b.mass, b.inertia = b.mass * share, np.asarray(b.inertia) * share
    geoms = [(g.name, "support" if g.name == "support" else g.parent.name) for g in spec.geoms]
    surface = scene.surfaces | {"support": "support"}
    for k, (name, a) in enumerate(geoms):
        for other, b in geoms[:k]:
            if a != b and "dynamic" in (scene.roles.get(a), scene.roles.get(b)):
                pair = "/pairs/" + "__".join(sorted((surface[a], surface[b])))
                bounce = params.values.get(f"{pair}:restitution")
                mu = params.get(f"{pair}:friction")
                spec.add_pair(geomname1=name, geomname2=other, condim=3, friction=[mu, mu, 0, 0, 0],
                              solref=_solref(bounce.value if bounce else 0.0), solimp=IMPEDANCE)  # fmt: skip
    for g in spec.geoms:
        g.contype = g.conaffinity = 0  # only the pairs above
        radius = g.userdata[0] if len(g.userdata) else 0.0
        if g.type == mujoco.mjtGeom.mjGEOM_BOX and radius > 0:
            mesh = box(2 * np.array(g.size), radius)
            spec.add_mesh(name=f"{g.name}_rounded", uservert=mesh.vertices.ravel(), userface=mesh.faces.ravel())
            g.type, g.meshname = mujoco.mjtGeom.mjGEOM_MESH, f"{g.name}_rounded"
    model = spec.compile()
    # The solver stops at a tolerance relative to this mean, which must not see the drivers' weight.
    light = [model.body(i).mass[0] for i, role in scene.roles.items() if role == "dynamic"]
    model.stat.meaninertia = np.mean(light)
    return model


def _solref(restitution: float) -> tuple[float, float]:
    """Spring and damper that send a body back with `restitution` times its speed (Schwager and Poeschel 2007)."""
    if restitution <= 0:
        return CONTACT

    def rebound(zeta: float) -> float:
        root = np.sqrt(1 - zeta**2)
        return np.exp(-2 * zeta / root * np.arctan2(root, zeta)) - restitution

    zeta = brentq(rebound, 1e-9, 1 - 1e-9)
    return -(SPRING**2), -2 * zeta * SPRING


def _velocity(linear: np.ndarray, angular: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """A free joint wants the linear velocity in world axes and the angular one in body axes."""
    turned = np.einsum("...ji,...j->...i", geom.quat_to_mat(quat), angular)
    return np.concatenate([np.broadcast_to(linear, turned.shape), turned], -1)


def _schedule(scene: Scene, driver: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 7) pose and (N, 6) velocity of a driver: its series read linearly, orientations along the shortest arc."""
    series = Rollout(scene.driver_t[driver], {driver: scene.driver_pos[driver]}, {driver: scene.driver_quat[driver]})
    step = t[1] - t[0]
    pos, quat = series.at(driver, np.append(t, t[-1] + step))
    linear = np.diff(pos, axis=0) / step
    angular = geom.quat_to_rotvec(geom.quat_mul(quat[1:], geom.quat_conj(quat[:-1]))) / step
    return np.concatenate([pos, quat], -1)[:-1], _velocity(linear, angular, quat[:-1])
