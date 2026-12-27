"""The scene of a sheet: the hand that lets it down, and what stands still below. And the way back into one rollout with everything else.

The hand's way is read from the poses, which end before the sheet touches anything. From the last pose on the hand keeps the mean velocity
that it had while nothing was touched and does not turn any more. How it yields and where it stops belongs to the engine, see `shell.py`.

What stands still is a height field here, the upper side of its drawn mesh. The convex pieces of a pillow meet in steps of up to a
millimetre, and the edge of a sheet of 0.3 mm catches on every one of them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np

from ..contract import Asset, Assets, Camera, Poses, Refused, Rollout, Scene, geom, mesh
from ..scene import mjcf
from .holder import height

HZ = 240.0
MARGIN = 0.5  # s, how long the hand's way is known before and after the clip
GRID = 0.008  # m, of the height field
UNEVEN = 0.003  # m rms; a hand that is this far off an even motion has no velocity to go on with


def scene(
    camera: Camera,
    assets: Assets,
    poses: Poses,
    folder: Path,
    t0: float,
    even: list[int] | None,
    seconds: float | None,
    record_hz: float,
    soft_hz: float,
) -> tuple[Scene, dict[str, Any]]:
    if not camera.metric == assets.metric == poses.metric:
        raise Refused("mixed_scale", "camera, assets and poses must agree on whether lengths are metres")
    sheets = [a for a in assets.items if a.soft and a.soft.kind == "sheet"]
    drivers = {a.id: a for a in assets.items if a.role == "driver"}
    hands = {name for a in sheets for name in a.soft.patches if name in drivers}
    if not hands or even is None:
        raise Refused("nobody_holds_it", "a sheet with a patch that bears the name of a driver is needed, and `even`")
    items = [a for a in assets.items if a.role == "static" or a in sheets or a.id in hands]
    if unknown := sorted({a.id for a in items} - set(poses.pos)):
        raise Refused("no_pose", f"nobody measured where {', '.join(unknown)} is")

    end = float(camera.t[-1] + np.diff(camera.t).mean()) if seconds is None else t0 + seconds
    clock = t0 - MARGIN + np.arange(int(np.ceil((end - t0 + 2 * MARGIN) * HZ)) + 1) / HZ
    ways, notes = {}, {}
    for name in sorted(hands):
        ways[name], notes[name] = _way(drivers[name], poses, clock, even)
    now = {name: tuple(np.array(x) for x in _at(clock, *way, t0)) for name, way in ways.items()}
    now |= {a.id: (poses.pos[a.id][0], poses.quat[a.id][0]) for a in items if a.role == "static"}
    soft0 = {}
    for a in sheets:
        pos, quat = poses.at(a.id, t0)
        soft0[a.id] = assets.nodes[a.id] @ geom.quat_to_mat(quat).T + pos
    file = mjcf.write(folder / "mjcf", dataclasses.replace(assets, items=items), now)
    nodes = np.concatenate(list(soft0.values()))
    reach = np.ptp(nodes[:, 2])  # when it is laid down no part of it gets further than this from where it hangs
    area = nodes[:, :2].min(0) - reach, nodes[:, :2].max(0) + reach
    _smooth(file, {a.id: mesh.read_obj(assets.visual_path(a.id)) for a in items if a.role == "static"}, now, area)
    return Scene(
        folder / "mjcf",
        roles={a.id: a.role for a in items},
        surfaces={a.id: a.surface or a.id for a in items},
        metric=camera.metric, t0=t0, duration=end - t0, record_hz=record_hz,
        driver_t=dict.fromkeys(ways, clock),
        driver_pos={name: pos for name, (pos, _) in ways.items()},
        driver_quat={name: quat for name, (_, quat) in ways.items()},
        soft={a.id: dataclasses.replace(a.soft, material=a.soft.material or a.id) for a in sheets},
        soft0=soft0, cells={a.id: assets.cells[a.id] for a in sheets}, soft_hz=soft_hz, support=assets.support,
    ), notes  # fmt: skip


def _way(
    hand: Asset, poses: Poses, clock: np.ndarray, even: list[int]
) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """((T, 3), (T, 4)) its poses at `clock`, and how it goes on after the last measured one."""
    seen = np.isfinite(poses.pos[hand.id]).all(1)
    t, pos, last = poses.t[seen], poses.pos[hand.id][seen], int(np.flatnonzero(seen)[-1])
    known = seen & (poses.frames >= even[0]) & (poses.frames <= even[1])
    if known.sum() < 5:
        raise Refused(
            "too_short", f"{hand.id} is seen in {known.sum()} of the frames {even}; an even motion needs five"
        )
    speed, start = np.polyfit(poses.t[known], poses.pos[hand.id][known], 1)
    off = float(np.sqrt(((poses.pos[hand.id][known] - poses.t[known][:, None] * speed - start) ** 2).sum(1).mean()))
    if off > UNEVEN or not speed[2] < 0:
        raise Refused(
            "not_let_down_evenly", f"{hand.id} is {1e3 * off:.1f} mm off an even motion, {1e3 * speed[2]:.0f} mm/s up"
        )
    before = clock <= t[-1]
    places, turns = np.empty((len(clock), 3)), np.empty((len(clock), 4))
    places[before], turns[before] = poses.at(hand.id, np.clip(clock[before], t[0], None))
    places[~before] = pos[-1] + (clock[~before] - t[-1])[:, None] * speed
    turns[~before] = poses.quat[hand.id][last]
    # It never goes into the table, whatever the engine makes of its way.
    low = max((s.size[-1] / 2 - s.pos[2] for s in hand.collision), default=0.0)
    places[:, 2] = np.maximum(places[:, 2], low)
    notes = {
        "speed_mm_s": (1e3 * speed).round(1).tolist(),
        "uneven_mm": round(1e3 * off, 2),
        "measured_until_frame": int(poses.frames[last]),
    }
    return (places, turns), notes


def _smooth(
    file: Path, things: dict[str, mesh.Mesh], places: dict[str, tuple], area: tuple[np.ndarray, np.ndarray]
) -> None:
    """Puts a height field in the place of the pieces of every thing that lies in the `area`."""
    tree = ElementTree.parse(file)
    root = tree.getroot()
    for body in root.iter("body"):
        name = body.get("name", "")
        if name not in things:
            continue
        shape = things[name].moved(*places[name])
        low, high = np.maximum(area[0], shape.vertices[:, :2].min(0)), np.minimum(area[1], shape.vertices[:, :2].max(0))
        if (high - low).min() < 2 * GRID:
            continue
        count = np.ceil((high - low) / GRID).astype(int) + 1
        x, y = np.meshgrid(*(np.linspace(a, b, n) for a, b, n in zip(low, high, count)))
        top = np.maximum(height(shape, np.stack([x.ravel(), y.ravel()], 1)), 0.0)
        ElementTree.SubElement(
            root.find("asset"), "hfield", name=f"{name}_top", ncol=str(count[0]), nrow=str(count[1]),
            size=_text([*(high - low) / 2, top.max(), 0.01]),
            elevation=_text(top.reshape(x.shape)[::-1] / top.max()),  # like a map, the row with the highest y first
        )  # fmt: skip
        for piece in body.findall("geom"):
            body.remove(piece)
        pos, quat = places[name]
        middle = geom.quat_to_mat(quat).T @ (np.append((low + high) / 2, 0) - pos)
        ElementTree.SubElement(
            body, "geom", name=f"{name}_0", type="hfield", hfield=f"{name}_top", pos=_text(middle),
            quat=_text(geom.quat_conj(quat)),
        )  # fmt: skip
    tree.write(file)


def _text(numbers: np.ndarray | list[float]) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.ravel(numbers))


def _at(clock: np.ndarray, pos: np.ndarray, quat: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
    return Rollout(clock, {"hand": pos}, {"hand": quat}).at("hand", t)


def joined(one: Rollout, other: Rollout) -> Rollout:
    """Everything of both on the same clock."""
    same = len(one.t) == len(other.t) and np.allclose(one.t, other.t, atol=1e-6)
    if not same or not np.allclose(one.soft_t, other.soft_t, atol=1e-6):
        raise Refused("other_clock", "both runs must start together, last as long and be sampled alike")
    for i in set(one.pos) & set(other.pos):
        still = np.ptp(one.pos[i], axis=0).max() + np.ptp(other.pos[i], axis=0).max()
        if still > 1e-6 or np.linalg.norm(one.pos[i][0] - other.pos[i][0]) > 1e-3:
            raise Refused("in_both", f"{i} is in both runs and does not stand still in the same place")
    if both := sorted((set(one.soft) | set(one.rope_top)) & (set(other.soft) | set(other.rope_top))):
        raise Refused("in_both", f"{', '.join(both)} moves in both runs")
    tables = ("pos", "quat", "soft", "drawn", "unloaded", "rope_top", "rope_low", "rope_pull", "driver_force")
    return dataclasses.replace(
        one,
        **{name: getattr(other, name) | getattr(one, name) for name in tables},
        overlap=np.maximum(one.overlap, other.overlap),
        squeeze=np.minimum(one.squeeze, other.squeeze),
        contacts=sorted([*one.contacts, *other.contacts], key=lambda c: c["t"]),
        settings=one.settings | {"apart": {", ".join(sorted(other.soft)): {"engine": other.engine} | other.settings}},
    )
