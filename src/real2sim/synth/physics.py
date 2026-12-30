"""The scene file and the true motion.

`write_scene` makes the `Scene` artifact, whose `scene.xml` is geometry only. `simulate` adds what `Params` says and runs
our MuJoCo adapter, whose friction and restitution are exact, with a quarter of its usual step. So a fit that finds other
numbers than the true ones has itself to blame, or the step. Whether the adapter is right is asked elsewhere: in
`tests/engines`, by closed-form answers and by a solver of another kind.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..contract import Params, Rollout, Scene, load_engine
from ..contract.mesh import write_obj
from .stage import Body, Stage

DENSITY = 1000.0  # what the inertia in scene.xml stands for
RECORD_HZ = 480.0
MARGIN_S = 0.5  # a driver's series goes on this long before and after the clip: room for a delay
STEP = 1 / 3840  # s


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
    lines = [head + (' mocap="true">' if b.role == "driver" else ">")]
    lines += [f'      <freejoint name="{b.id}"/>'] if b.role == "dynamic" else []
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
    made = load_engine("mujoco", scene, params, threads=1, dt=STEP).run([{}])[0]
    if made is None:
        raise RuntimeError("the true motion blew up")
    return made
