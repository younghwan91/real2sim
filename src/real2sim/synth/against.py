"""`synth.against`: what the steps of a recipe made of a synthetic clip, beside what is true about it.

Every input is one of a pair, `true_<type>` and `made_<type>`; a pair that a recipe does not name is left out. Shapes are
compared as surfaces in the world, because a module may put the frame of a thing where it likes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..contract import (
    TYPES,
    Appearance,
    Assets,
    Camera,
    Course,
    Impact,
    Job,
    Report,
    Rollout,
    Runtime,
    Scene,
    geom,
    mesh,
    module,
)  # fmt: skip
from .bending import in_their_rows, rows_of

KINDS = (
    "masks", "camera", "assets", "poses", "tracks", "scene", "params", "rollout", "appearance", "frames", "impact", "course"
)  # fmt: skip
TIMES = 5  # moments of the rollout, from first to last, at which whole surfaces are compared
Metrics = dict[str, float]


@module(
    "synth.against",
    inputs={f"{side}_{kind}": TYPES[kind] for kind in KINDS for side in ("true", "made")},
    optional=tuple(f"{side}_{kind}" for kind in KINDS for side in ("true", "made")),
    outputs={"report": Report},
    params={"readout_s": 0.0},  # of the clip: a followed place is seen when its row is read
    runtime=Runtime(cpu=2),
)
def against(job: Job) -> None:
    pairs = {kind: (job.load(f"true_{kind}"), job.load(f"made_{kind}")) for kind in KINDS}
    whole = {kind: pair for kind, pair in pairs.items() if None not in pair}
    metrics: Metrics = {}
    for kind, pair in whole.items():
        if kind in MEASURES:
            found = MEASURES[kind](*pair, whole, job.params["readout_s"])
            metrics |= {f"{kind}/{name}": float(value) for name, value in found.items()}
    missing = [kind for kind in KINDS if kind not in whole]
    job.save("report", Report(metrics, notes=[f"not compared: {', '.join(missing)}"] if missing else []))


def _masks(true: Any, made: Any, *_: Any) -> Metrics:
    """Shared area over joined area, frame by frame."""
    out = {}
    both, mine, its = np.intersect1d(true.frames, made.frames, return_indices=True)
    for i in sorted(set(true.ids()) & set(made.ids())):
        a, b = true.mask(i)[mine], made.mask(i)[its]
        joined = (a | b).sum((1, 2))
        share = (a & b).sum((1, 2))[joined > 0] / joined[joined > 0]
        if len(share):
            out |= {f"{i}/overlap_median": np.median(share), f"{i}/overlap_worst_5th": np.quantile(share, 0.05)}
    return out | {"frames": len(both)}


def _camera(true: Camera, made: Camera, *_: Any) -> Metrics:
    a, b = true.T(), made.T()
    turn = geom.quat_angle(geom.mat_to_quat(a[:3, :3]), geom.mat_to_quat(b[:3, :3]))
    return {
        "focal_off_percent": 100 * (made.K[0, 0] / true.K[0, 0] - 1),
        "turned_deg": np.degrees(turn),
        "height_off_percent": 100 * (b[2, 3] / a[2, 3] - 1),
    }


def _poses(true: Any, made: Any, whole: dict, _: float) -> Metrics:
    """The rigid things: how far their surfaces are from the true ones."""
    out = {}
    if "assets" not in whole:
        return out
    for i in sorted(set(true.pos) & set(made.pos)):
        if whole["assets"][0].get(i).soft:
            continue
        rows = [k for k, f in enumerate(true.frames) if f in made.frames]
        its = np.searchsorted(made.frames, true.frames[rows])
        seen = np.isfinite(true.pos[i][rows]).all(1) & np.isfinite(made.pos[i][its]).all(1)
        picks = np.flatnonzero(seen)[np.unique(np.linspace(0, seen.sum() - 1, 12).astype(int))] if seen.any() else []
        off = [
            _apart(
                *(
                    _posed(a, i, p.pos[i][r], p.quat[i][r])
                    for a, p, r in zip(whole["assets"], (true, made), (rows[k], its[k]))
                )
            )
            for k in picks
        ]
        if off:
            out |= {f"{i}/surface_off_mm_median": np.median(off), f"{i}/surface_off_mm_worst": np.max(off)}
        out[f"{i}/frames"] = seen.sum()
    return out


def _scene(true: Scene, made: Scene, whole: dict, _: float) -> Metrics:
    """The first state, and how the hand goes on."""
    out = {}
    for i in sorted(set(true.soft0) & set(made.soft0)) if "assets" in whole else []:
        out[f"{i}/surface_off_mm"] = _apart(
            *(a.drawn(i, s.cover0.get(i, s.soft0[i])) for a, s in zip(whole["assets"], (true, made)))
        )
        volume = [s.soft[i].volumes(s.soft0[i], s.cells[i]).sum() for s in (true, made)]
        out[f"{i}/volume_off_percent"] = 100 * (volume[1] / volume[0] - 1)
    for i in sorted(set(true.pos0) & set(made.pos0)) if "assets" in whole else []:
        its = whole["rollout"][0].at(i, made.t0) if "rollout" in whole else (true.pos0[i], true.quat0[i])
        states = its, (made.pos0[i], made.quat0[i])
        out[f"{i}/surface_off_mm"] = _apart(*(_posed(a, i, *state) for a, state in zip(whole["assets"], states)))
        out[f"{i}/leans_off_deg"] = np.degrees(_lean(states[1][1]) - _lean(states[0][1]))
    ropes = {r.id: r for r in true.ropes}
    for hand in made.ropes:
        if hand.id in ropes:
            its = ropes[hand.id]
            out[f"{hand.id}/speed_off_percent"] = 100 * (hand.speed / its.speed - 1)
            t = np.linspace(made.t0, max(its.start, hand.start), 20)
            off = [np.linalg.norm(hand.upper(x) - its.upper(x)) for x in t]
            out[f"{hand.id}/hand_off_mm_worst"] = 1e3 * np.max(off)
    return out


def _params(true: Any, made: Any, *_: Any) -> Metrics:
    """How far each number is from the true one: in its own unit, and in its own sigmas."""
    out = {}
    for name in sorted(set(true.values) & set(made.values)):
        its, q = true.values[name].value, made.values[name]
        off = np.log(q.value / its) if q.log and its > 0 else q.value - its
        out |= {f"{name}/made": q.value, f"{name}/true": its}
        if q.sigma > 0:
            out[f"{name}/off_sigmas"] = off / q.sigma
    return out


def _rollout(true: Rollout, made: Rollout, whole: dict, _: float) -> Metrics:
    out = {}
    if "assets" not in whole:
        return out
    t = np.linspace(max(true.t[0], made.t[0]), min(true.t[-1], made.t[-1]), 200)
    for i in sorted(set(true.pos) & set(made.pos)):
        sinks = []
        for a, r in zip(whole["assets"], (true, made)):
            corners = mesh.read_obj(a.visual_path(i)).vertices[::7]
            pos, quat = r.at(i, t)
            height = (corners @ geom.quat_to_mat(quat)[:, 2].T).min(0) + pos[:, 2]
            sinks.append(height[0] - height)
        off = 1e3 * (sinks[1] - sinks[0])
        out |= {
            f"{i}/sinks_mm_true": 1e3 * sinks[0][-1],
            f"{i}/sinks_off_mm_end": off[-1],
            f"{i}/sinks_off_mm_worst": off[np.abs(off).argmax()],
        }
        out[f"{i}/leans_off_deg_end"] = np.degrees(np.subtract(*(_lean(r.at(i, t[-1])[1]) for r in (made, true))))
        placed = [[_posed(a, i, *r.at(i, x)) for a, r in zip(whole["assets"], (true, made))] for x in t[::-20]]
        off = [_apart(*surfaces) for surfaces in placed]
        out |= {f"{i}/surface_off_mm_end": off[0], f"{i}/surface_off_mm_worst": max(off)}
        if "camera" in whole:  # each through its own: how far beside the film a thing is seen
            seen = np.array(
                [[c.project(s.mean(0)[None])[0][0] for c, s in zip(whole["camera"], two)] for two in placed]
            )
            off = np.linalg.norm(seen[:, 1] - seen[:, 0], axis=1)
            out |= {f"{i}/off_px_end": off[0], f"{i}/off_px_worst": max(off)}
    for i in sorted(set(true.soft) & set(made.soft)):
        off = [
            _apart(*(r.surface(a, i, x) for a, r in zip(whole["assets"], (true, made)))) for x in t[:: len(t) // TIMES]
        ]
        out |= {f"{i}/surface_off_mm_median": np.median(off), f"{i}/surface_off_mm_worst": np.max(off)}
    if made.squeeze is not None:
        out["smallest_cell"] = made.squeeze.min()
    return out | {"overlap_mm": 1e3 * made.overlap.max()}


def _tracks(true: Any, made: Any, whole: dict, readout_s: float) -> Metrics:
    """Each followed place against the way of the very place of the true surface that lies under it where it was chosen."""
    out = {}
    if not {"assets", "rollout", "camera"} <= set(whole):
        return out
    assets, rollout, camera = (whole[kind][0] for kind in ("assets", "rollout", "camera"))
    for k, i in enumerate(made.objects):
        columns = np.flatnonzero(made.object == k)
        if not len(columns) or i not in (*rollout.soft, *rollout.pos):
            continue
        shape = mesh.read_obj(assets.visual_path(i))

        def pictured(f: int, i: str = i, vertices: np.ndarray = shape.vertices) -> tuple[np.ndarray, np.ndarray]:
            t = made.t[f] + rows_of(readout_s) * readout_s
            if i in rollout.soft:
                x = rollout.surface(assets, i, t)
            else:
                pos, quat = rollout.at(i, t)
                x = np.einsum("nij,vj->nvi", geom.quat_to_mat(quat), vertices) + pos[:, None]
            pixels, depth = camera.project(x)
            return in_their_rows(pixels, camera.size[1]), depth[len(depth) // 2]

        way = np.full((len(made.t), len(columns), 2), np.nan)
        corner, share = np.zeros((len(columns), 3), int), np.full((len(columns), 3), np.nan)
        for f in np.unique(made.start[columns]):
            mine = np.flatnonzero(made.start[columns] == f)
            corner[mine], share[mine] = _under(made.uv[f, columns[mine]], *pictured(f), shape.faces)
        for f in range(len(made.t)):
            way[f] = np.einsum("nk,nkj->nj", share, pictured(f)[0][corner])
        off = np.linalg.norm(made.uv[:, columns] - way, axis=-1)
        ok = made.visible[:, columns] & np.isfinite(off)
        if ok.any():
            wide = np.median(
                off[ok] / made.sigma[:, columns][ok]
            )  # 1.18 when sigma is right, for two directions together
            out |= {f"{i}/off_px_median": np.median(off[ok]), f"{i}/off_px_95th": np.quantile(off[ok], 0.95)}
            out |= {
                f"{i}/off_in_sigmas_median": wide,
                f"{i}/places": len(columns),
                f"{i}/seen_at_the_end": ok[-1].mean(),
            }
    return out


def _appearance(true: Appearance, made: Appearance, *_: Any) -> Metrics:
    """The empty scene, as a player would show it: what is left in it of the things and their shadows, and what was filled in
    wrongly."""
    if true.plate is None or made.plate is None or true.plate.shape != made.plate.shape:
        return {}
    a, b = (255 * look.camera.to_display(look.plate) for look in (true, made))
    off = np.abs(a - b).mean(-1)
    return {
        "plate_off_levels_median": np.median(off),
        "plate_off_levels_99th": np.quantile(off, 0.99),
        "plate_wrong_percent": 100 * (off > 10).mean(),
        "blur_off_px": made.camera.psf_px - true.camera.psf_px,
    }


def _frames(true: Any, made: Any, whole: dict, _: float) -> Metrics:
    """Display levels between the drawn pictures and the true ones without noise."""
    same = [(a, int(np.abs(made.t - x).argmin())) for a, x in enumerate(true.t) if np.abs(made.t - x).min() < 1e-4]
    off = [
        np.abs(true.read(a, a + 1)[0].astype(int) - made.read(b, b + 1)[0]).mean()
        for a, b in same[:: max(1, len(same) // 12)]
    ]
    return (
        {"off_levels_mean": np.mean(off), "off_levels_worst": np.max(off), "frames": len(same)}
        if off
        else {"frames": 0}
    )


def _impact(true: Impact, made: Impact, *_: Any) -> Metrics:
    """Where the car is at the first touch, how it stands and how fast it comes, against the truth."""
    a, b = true.T_world_car, made.T_world_car
    turn = geom.quat_to_rotvec(geom.mat_to_quat(b[:3, :3] @ a[:3, :3].T))
    out = {f"car_off_mm_{axis}": 1e3 * (b[k, 3] - a[k, 3]) for k, axis in enumerate("xyz")}
    out |= {f"car_turned_deg_{axis}": np.degrees(turn[k]) for k, axis in enumerate("xyz")}
    out["wall_off_mm"] = 1e3 * (made.obstacle.T_world[0][3] - true.obstacle.T_world[0][3])
    pairs = {"speed_off_percent": (100 / true.speed.value, true.speed, made.speed)}
    if true.touch_s and made.touch_s:
        pairs["touch_off_ms"] = 1e3, true.touch_s, made.touch_s
    if true.stance and made.stance:
        for name in ("sink", "flat"):
            both = zip(getattr(true.stance, name), getattr(made.stance, name))
            pairs |= {f"{name}_off_mm_{end}": (1e3, *pair) for end, pair in zip(("front", "rear"), both)}
    for name, (unit, its, found) in pairs.items():
        out[name] = unit * (found.value - its.value)
        if found.sigma > 0:
            out[f"{name}_in_sigmas"] = (found.value - its.value) / found.sigma
    return out


def _course(true: Course, made: Course, *_: Any) -> Metrics:
    """How far the nodes are from where they are in truth, at some moments between the touch and the end."""
    ends = min(true.t[-1], made.t[-1])
    off = [np.linalg.norm(made.nodes(t) - true.nodes(t), axis=1) for t in np.linspace(0, ends, TIMES)]
    return {
        "nodes_off_mm_median": 1e3 * max(np.median(x) for x in off),
        "nodes_off_mm_95th": 1e3 * max(np.quantile(x, 0.95) for x in off),
        "seconds": ends,
    }


MEASURES: dict[str, Callable[..., Metrics]] = {
    "masks": _masks, "camera": _camera, "poses": _poses, "tracks": _tracks, "scene": _scene, "params": _params,
    "rollout": _rollout, "appearance": _appearance, "frames": _frames, "impact": _impact, "course": _course,
}  # fmt: skip


def _posed(assets: Assets, i: str, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    return mesh.read_obj(assets.visual_path(i)).vertices @ geom.quat_to_mat(quat).T + pos


def _apart(a: np.ndarray, b: np.ndarray) -> float:
    """mm between two surfaces given by their vertices: the 95th percentile of the way to the nearest one, the longer of both
    directions."""
    from scipy.spatial import cKDTree

    return 1e3 * max(np.quantile(cKDTree(x).query(y)[0], 0.95) for x, y in ((a, b), (b, a)))


def _lean(quat: np.ndarray) -> float:
    return float(np.arccos(np.clip(geom.quat_to_mat(quat)[2, 2], -1, 1)))


def _under(uv: np.ndarray, pixels: np.ndarray, depth: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) corners and (N, 3) shares of the foremost triangle under each pixel; shares are NaN where there is none."""
    corners = pixels[faces]
    low, high = corners.min(1), corners.max(1)
    out, shares = np.zeros((len(uv), 3), int), np.full((len(uv), 3), np.nan)
    for n, p in enumerate(uv):
        near = np.flatnonzero(((low <= p) & (p <= high)).all(1))
        ways = corners[near] - p
        parts = np.stack(
            [
                np.cross(
                    np.append(ways[:, a], np.zeros((len(near), 1)), 1),
                    np.append(ways[:, b], np.zeros((len(near), 1)), 1),
                )[:, 2]
                for a, b in ((1, 2), (2, 0), (0, 1))
            ],
            -1,
        )
        total = parts.sum(1)
        inside = (np.abs(total) > 1e-12) & ((parts >= 0).all(1) | (parts <= 0).all(1))
        if inside.any():
            parts = parts[inside] / total[inside, None]
            first = (1 / (parts / depth[faces[near[inside]]]).sum(1)).argmin()
            out[n], shares[n] = faces[near[inside][first]], parts[first]
    return out, shares
