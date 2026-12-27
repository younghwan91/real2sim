"""Puts the scene together from the camera's clock, the shapes and the measured poses.

Read from the poses: where each body is at `t0`, measured over the frames in which it has not moved yet, and the driver's
place and speed in `driver_frames`, first and last. No pose after the last of them is looked at, so what happens in the
clip cannot reach the simulation.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Asset, Assets, Camera, Poses, Refused, Scene, geom
from . import driver, mjcf, start

DRIVER_HZ = 240.0
MARGIN_S = 0.5  # a driver's series goes on this long before and after the clip, so that a delay does not stop it


def scene(
    camera: Camera,
    assets: Assets,
    poses: Poses,
    folder: Path,
    t0: float,
    record_hz: float,
    driver_frames: list[int] | None,
) -> tuple[Scene, dict[str, Any]]:
    if not camera.metric == assets.metric == poses.metric:
        raise Refused("mixed_scale", "camera, assets and poses must agree on whether lengths are metres")
    items = {a.id: a for a in assets.items if a.role != "background"}
    if unknown := sorted(set(items) - set(poses.pos)):
        raise Refused("no_pose", f"nobody measured where {', '.join(unknown)} is")
    if driver_frames is None and "driver" in {a.role for a in items.values()}:
        raise Refused("no_driver_frames", "name the first and the last frame in which the driver touches nothing")
    first, last = driver_frames or (0, poses.frames[-1])
    states: dict[str, start.State] = {}
    moves: dict[str, driver.Motion] = {}
    notes: dict[str, dict[str, Any]] = {}
    for i, asset in items.items():
        rows = np.isfinite(poses.pos[i]).all(1) & (poses.frames <= last)
        rows &= poses.frames >= first if asset.role == "driver" else poses.t >= t0 - 1e-9
        series = poses.t[rows], poses.pos[i][rows], poses.quat[i][rows], poses.info[i][rows]
        if asset.role == "driver":
            moves[i], off = driver.fit(i, *series)
            notes[i] = {"deg_per_s": np.degrees(np.linalg.norm(moves[i].turning)), "off_mm": 1e3 * off}
        else:
            states[i], notes[i] = _start(camera, assets, asset, t0, series)

    end = float(camera.t[-1] + np.diff(camera.t).mean())  # the last exposure and its readout end after camera.t
    count = int(np.ceil((end - t0 + 2 * MARGIN_S) * DRIVER_HZ)) + 1
    clock = t0 - MARGIN_S + np.arange(count) / DRIVER_HZ
    driven = {i: m.at(clock) for i, m in moves.items()}
    now = {i: tuple(x[0] for x in m.at(np.array([t0]))) for i, m in moves.items()}
    mjcf.write(folder / "mjcf", assets, {i: (s.pos, s.quat) for i, s in states.items()} | now)
    free = {i: s for i, s in states.items() if items[i].role == "dynamic"}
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
