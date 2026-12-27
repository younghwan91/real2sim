"""Puts the scene together from the camera's clock, the shapes and the measured poses.

Read from the poses: where each body is at `t0`, measured over the frames in which it has not moved yet; the driver's place
and speed in `driver_frames`, first and last; and how a hand lets a thing down on a strap in `rope_frames`. No pose after the
last of them is looked at, so what happens in the clip cannot reach the simulation.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ..contract import Asset, Assets, Camera, Poses, Refused, Rope, Scene, geom
from . import driver, hang, mjcf, start

DRIVER_HZ = 240.0
MARGIN_S = 0.5  # a driver's series goes on this long before and after the clip, so that a delay does not stop it


def scene(
    camera: Camera,
    assets: Assets,
    poses: Poses,
    folder: Path,
    t0: float,
    record_hz: float,
    soft_hz: float,
    driver_frames: list[int] | None,
    rope_frames: list[int] | None,
    rope_m: float,
    rope_stretch: float,
    rope_width: float | Literal["bar", "seen"] | None = None,
) -> tuple[Scene, dict[str, Any]]:
    if not camera.metric == assets.metric == poses.metric:
        raise Refused("mixed_scale", "camera, assets and poses must agree on whether lengths are metres")
    items = {a.id: a for a in assets.items if a.role not in ("background", "drawn")}
    if unknown := sorted(set(items) - set(poses.pos)):
        raise Refused("no_pose", f"nobody measured where {', '.join(unknown)} is")
    if driver_frames is None and "driver" in {a.role for a in items.values()}:
        raise Refused("no_driver_frames", "name the first and the last frame in which the driver touches nothing")
    first = driver_frames[0] if driver_frames else 0
    last = min((frames[1] for frames in (driver_frames, rope_frames) if frames), default=poses.frames[-1])
    seen = {i: np.isfinite(poses.pos[i]).all(1) & (poses.frames <= last) for i in items}
    series = {
        i: tuple(x[rows] for x in (poses.t, poses.pos[i], poses.quat[i], poses.info[i])) for i, rows in seen.items()
    }
    states: dict[str, start.State] = {}
    moves: dict[str, driver.Motion] = {}
    ropes: list[Rope] = []
    notes: dict[str, dict[str, Any]] = {}
    if rope_frames:
        free = [i for i, a in items.items() if a.role == "dynamic" and not a.soft and len(series[i][0])]
        rope, thing = hang.body(assets, {i: series[i][1][0, 2] - series[i][1][-1, 2] for i in free})
        begin = float(poses.t[poses.frames >= rope_frames[0]][0])
        states[thing], made, notes[thing] = hang.hang(
            rope, items[thing], assets, t0, rope_m, rope_stretch, rope_width or 0.0, begin, series[thing]
        )
        ropes.append(made)
    for i, asset in items.items():
        if asset.role == "driver":
            moves[i], off = driver.fit(i, *(x[poses.frames[seen[i]] >= first] for x in series[i]))
            notes[i] = {"deg_per_s": np.degrees(np.linalg.norm(moves[i].turning)), "off_mm": 1e3 * off}
        elif i not in states:
            states[i], notes[i] = _start(camera, assets, asset, t0, [x[series[i][0] >= t0 - 1e-9] for x in series[i]])

    end = float(camera.t[-1] + np.diff(camera.t).mean())  # the last exposure and its readout end after camera.t
    count = int(np.ceil((end - t0 + 2 * MARGIN_S) * DRIVER_HZ)) + 1
    clock = t0 - MARGIN_S + np.arange(count) / DRIVER_HZ
    driven = {i: m.at(clock) for i, m in moves.items()}
    now = {i: tuple(x[0] for x in m.at(np.array([t0]))) for i, m in moves.items()}
    mjcf.write(folder / "mjcf", assets, {i: (s.pos, s.quat) for i, s in states.items()} | now)
    free = {i: s for i, s in states.items() if items[i].role == "dynamic" and not items[i].soft}
    soft = {i: a for i, a in items.items() if a.soft}
    made = Scene(
        folder / "mjcf",
        roles={i: a.role for i, a in items.items()},
        surfaces={i: a.surface or i for i, a in items.items()},
        metric=camera.metric,
        t0=t0,
        duration=end - t0,
        record_hz=record_hz,
        pos0={i: s.pos for i, s in free.items()},
        quat0={i: s.quat for i, s in free.items()},
        linvel0={i: s.linvel for i, s in free.items()},
        angvel0={i: s.angvel for i, s in free.items()},
        driver_t={i: clock for i in moves},
        driver_pos={i: pos for i, (pos, _) in driven.items()},
        driver_quat={i: quat for i, (_, quat) in driven.items()},
        soft={i: dataclasses.replace(a.soft, material=a.soft.material or i) for i, a in soft.items()},
        soft0={i: _in_world(assets.nodes[i], states[i]) for i in soft},
        cells={i: assets.cells[i] for i in soft},
        cover0={i: _in_world(x, states[i]) for i, x in assets.cover_nodes.items()},
        cover_faces=dict(assets.cover_faces),
        cover_flat=dict(assets.cover_flat),
        ropes=ropes,
        soft_hz=soft_hz,
        support=assets.support,
    )
    return made, {
        i: {k: round(float(v), 4) if isinstance(v, float) else v for k, v in n.items()} for i, n in notes.items()
    }


def _start(
    camera: Camera, assets: Assets, asset: Asset, t0: float, series: tuple[np.ndarray, ...]
) -> tuple[start.State, dict[str, Any]]:
    """The body at `t0`, on the table when it lies there, and how far that moved it from where it was measured."""
    state = start.state(asset, t0, *series)
    notes = {"frames": state.frames, "speed": np.linalg.norm(state.linvel), "on_table": False}
    if asset.soft:
        return _soft_start(camera, assets, asset.id, state, 3 * np.sqrt(np.linalg.inv(series[3][0])[2, 2]), notes)
    if state.info is None or not (table := start.on_table(asset, assets.meshes, state.pos, state.quat, state.info)):
        return state, notes
    points, _ = start.corners(asset, assets.meshes)
    seen = [camera.project(points @ geom.quat_to_mat(q).T + p)[0] for p, q in ((state.pos, state.quat), table)]
    notes |= {
        "on_table": True,
        "lift_mm": 1e3 * (table[0][2] - state.pos[2]),
        "lean_deg": np.degrees(geom.quat_angle(table[1], state.quat)),
        "moved_px": np.linalg.norm(seen[1] - seen[0], axis=1).max(),
    }
    return dataclasses.replace(state, pos=table[0], quat=table[1]), notes


def _soft_start(
    camera: Camera, assets: Assets, i: str, state: start.State, unsure: float, notes: dict[str, Any]
) -> tuple[start.State, dict[str, Any]]:
    """The place of a soft thing before anything moves. Its lowest node over the table lies on the table, that of its cloth when
    the cover is loose: `unsure` is how far off its height may be measured."""
    if state.info is None:
        raise Refused("soft_thing_moves", f"{i} moves at the start; its nodes are its shape at rest")
    nodes = _in_world(assets.outside(i)[0], state)
    low = nodes[start.over(assets.support, nodes), 2].min(initial=np.inf)
    if abs(low) > max(start.NEAR, unsure):
        return state, notes
    laid = dataclasses.replace(state, pos=state.pos - [0, 0, low])
    seen = [camera.project(x)[0] for x in (nodes, nodes - [0, 0, low])]
    moved = float(np.linalg.norm(seen[1] - seen[0], axis=1).max())
    return laid, notes | {"on_table": True, "lift_mm": -1e3 * low, "moved_px": moved}


def _in_world(points: np.ndarray, state: start.State) -> np.ndarray:
    return points @ geom.quat_to_mat(state.quat).T + state.pos
