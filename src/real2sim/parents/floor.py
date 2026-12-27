"""MuJoCo as it comes: the scene's shapes, first state and driver, and not one number about contact.

What everybody gets who puts the boxes into MuJoCo 4.2.0 (Apache-2.0) and presses play: friction 1 everywhere, contacts that give way like
a spring of 20 ms, the pyramidal cone, steps of 2 ms, sharp edges, 1000 kg/m^3. The driver is a mocap body that follows its series.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..contract import Rollout, Scene


def run(scene: Scene) -> Rollout | None:
    """None: it blew up."""
    model = mujoco.MjModel.from_xml_path(str(scene.xml))
    data = mujoco.MjData(model)
    count = round(scene.duration / model.opt.timestep) + 1
    clock = scene.t0 + np.arange(count) * model.opt.timestep
    drivers = []
    for i, t in scene.driver_t.items():
        series = Rollout(t, {i: scene.driver_pos[i]}, {i: scene.driver_quat[i]})
        drivers.append((model.body(i).mocapid[0], *series.at(i, clock)))
    for i in scene.pos0:
        joint = model.joint(i)
        data.qpos[joint.qposadr[0] :][:7] = np.concatenate([scene.pos0[i], scene.quat0[i]])
        turned = np.empty(3)  # a free joint wants the angular velocity in body axes
        mujoco.mju_rotVecQuat(turned, scene.angvel0[i], scene.quat0[i] * [1, -1, -1, -1])
        data.qvel[joint.dofadr[0] :][:6] = np.concatenate([scene.linvel0[i], turned])

    names = ["support", *(model.body(b).name for b in range(1, model.nbody))]
    pos, quat, overlap = np.empty((count, model.nbody, 3)), np.empty((count, model.nbody, 4)), np.zeros(count)
    first: dict[tuple[str, str], float] = {}
    for k in range(count):
        for body, at, turn in drivers:
            data.mocap_pos[body], data.mocap_quat[body] = at[k], turn[k]
        mujoco.mj_step(model, data)  # places and contacts are those before the step
        pos[k], quat[k] = data.xpos, data.xquat
        touching = data.contact.dist <= 0
        if touching.any():
            overlap[k] = -data.contact.dist.min()
            for pair in model.geom_bodyid[data.contact.geom[touching]]:
                first.setdefault(tuple(sorted(names[b] for b in pair)), float(clock[k]))
    if not np.isfinite(pos).all() or data.warning.number.any():
        return None
    option, geom = model.opt, int(np.flatnonzero(model.geom_bodyid)[0])
    settings = {
        "dt": option.timestep,
        "integrator": mujoco.mjtIntegrator(option.integrator).name,
        "cone": mujoco.mjtCone(option.cone).name,
        "solver": mujoco.mjtSolver(option.solver).name,
        "iterations": option.iterations,
        "friction": model.geom_friction[geom].tolist(),
        "solref": model.geom_solref[geom].tolist(),
        "solimp": model.geom_solimp[geom].tolist(),
    }
    contacts = [{"t": t, "a": a, "b": b} for (a, b), t in sorted(first.items(), key=lambda it: it[1])]
    bodies = {i: names.index(i) for i in scene.roles}
    return Rollout(
        clock,
        {i: pos[:, b] for i, b in bodies.items()},
        {i: quat[:, b] for i, b in bodies.items()},
        overlap,
        contacts,
        f"mujoco-defaults@{mujoco.__version__}",
        settings,
    )
