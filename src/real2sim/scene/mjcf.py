"""`scene.xml`: the rigid things' geometry only, as docs/contract.md says. What the contacts are like is the engine's business."""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np

from ..contract import Asset, Assets, Shape

DENSITY = 1000.0  # kg/m^3 of every mass in the file; an engine scales it by the density in the parameters
Pose = tuple[np.ndarray, np.ndarray]


def write(folder: Path, assets: Assets, start: Mapping[str, Pose]) -> Path:
    """`scene.xml` and the meshes it needs in `folder`, every body where `start` puts it."""
    items = [a for a in assets.items if a.role not in ("background", "drawn") and not a.soft]
    meshes = sorted({s.mesh for a in items for s in a.collision if s.mesh})
    folder.mkdir(parents=True, exist_ok=True)
    for name in meshes:
        shutil.copyfile(Path(assets.meshes) / name, folder / name)
    lines = [
        '<mujoco model="scene">',
        "  <asset>",
        *(f'    <mesh name="{Path(name).stem}" file="{name}"/>' for name in meshes),
        "  </asset>",
        "  <worldbody>",
        '    <geom name="support" type="plane" size="0 0 1"/>',
        *(line for a in items for line in _body(a, start[a.id])),
        "  </worldbody>",
        "</mujoco>",
    ]
    file = folder / "scene.xml"
    file.write_text("\n".join(lines) + "\n")
    return file


def _body(asset: Asset, pose: Pose) -> list[str]:
    mark = ' mocap="true"' if asset.role == "driver" else ""
    lines = [f'    <body name="{asset.id}" pos="{_n(pose[0])}" quat="{_n(pose[1])}"{mark}>']
    if asset.role == "dynamic":
        lines.append(f'      <freejoint name="{asset.id}"/>')
    if asset.volume > 0:
        mass = DENSITY * asset.volume
        moments = _n(mass * x for x in asset.inertia)
        lines.append(
            f'      <inertial pos="0 0 0" quat="{_n(asset.inertia_quat)}" mass="{mass:.9g}" diaginertia="{moments}"/>'
        )
    lines += [f'      <geom name="{asset.id}_{k}" {_geom(s)}/>' for k, s in enumerate(asset.collision)]
    return [*lines, "    </body>"]


def _geom(shape: Shape) -> str:
    place = f'pos="{_n(shape.pos)}" quat="{_n(shape.quat)}"'
    if shape.kind == "convex":
        return f'type="mesh" mesh="{Path(shape.mesh).stem}" {place}'
    # MJCF takes half lengths, but the full radius.
    size = [s / 2 for s in shape.size] if shape.kind == "box" else [shape.size[0], *(s / 2 for s in shape.size[1:])]
    rounding = f' user="{shape.rounding:.9g}"' if shape.kind == "box" else ""
    return f'type="{shape.kind}" size="{_n(size)}" {place}{rounding}'


def _n(values: Iterable[float]) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)
