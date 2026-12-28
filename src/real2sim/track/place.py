"""From a clip to the poses of what hangs in it and of what lies there."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from ..contract import Assets, Camera, Clip, Masks, Poses, Refused, geom, mesh
from .hanging import common_turn, first_pose
from .outline import Film, Paint, Pose, Seen, approach, between, fit, known, learn, moved, refine
from .rim import Form, form_of
from .shot import Shutter

TURNS = tuple(range(-75, 90, 15))  # degrees about the vertical from which the first pose is looked for
ENOUGH = np.radians(0.05)  # a common turn smaller than this changes nothing
FLAT = np.eye(6)[:, [0, 1, 5]]  # what a thing that lies there may do: x, y and the turn about the vertical


def found(clip: Clip, masks: Masks, camera: Camera, assets: Assets, other: list, print_at: dict, shutter: Shutter,
          given: Poses, last: int, before: Poses | None) -> tuple[Poses, dict[str, Any]]:  # fmt: skip
    """Poses of all things in the frames up to `last`, and numbers worth keeping. `given`: where the lying things are;
    `before`: the hanging things in the first frames, when they have been found already."""
    film = Film(clip, masks, camera, shutter.readout_s, last)
    here = {a.id for a in assets.items}
    lying = [i for i in given.pos if i in masks.ids() and i in here and not _hangs(assets, i)]
    hanging = [i for i in masks.ids("dynamic") if i in here and _hangs(assets, i)]
    if not hanging:
        raise Refused("nothing_hangs", "no rigid dynamic thing of the assets has a mask")
    frames = np.arange(last + 1)
    out = Poses(
        frames, clip.t[frames], metric=camera.metric, exposure_s=shutter.exposure_s, readout_s=shutter.readout_s
    )
    notes: dict[str, Any] = {}
    for i in hanging:
        form = form_of(mesh.read_obj(assets.visual_path(i)))
        turns = (0.0,) if assets.get(i).symmetry in ("axis_z", "sphere") else TURNS
        seen, turn, about = _follow(film, i, form, camera, other, print_at, shutter, before, turns)
        _write(out, film, i, seen, turn)
        notes |= about
    for i in lying:
        if before is not None:
            _hand_on(out, before, i)
            continue
        form = form_of(mesh.read_obj(assets.visual_path(i)))
        seen = _lie(film, i, form, given)
        _write(out, film, i, dict.fromkeys(range(last + 1), seen))
        k = int(np.flatnonzero(np.isfinite(given.pos[i][:, 0]))[0])
        away = seen.pose[0] - given.pos[i][k]
        turn = geom.quat_to_rotvec(geom.quat_mul(seen.pose[1], geom.quat_conj(given.quat[i][k])))[2]
        notes[f"{i}_moved_mm_deg"] = [round(float(v), 2) for v in (*1e3 * away[:2], np.degrees(turn))]
        notes[f"{i}_outline_px"] = round(seen.rms_px, 2)
    return out, notes


def _hangs(assets: Assets, i: str) -> bool:
    a = assets.get(i)
    return a.role == "dynamic" and a.soft is None


def _follow(film: Film, i: str, form: Form, camera: Camera, other: list, print_at: dict, shutter: Shutter,
            before: Poses | None, turns: Sequence[float]) -> tuple[dict[int, Seen], float, dict[str, Any]]:  # fmt: skip
    """A thing in every frame, the error of its turn that all frames share (rad), and what is worth noting."""
    paint, about = None, {}
    if other[0] is not None and print_at:
        clip, masks, poses = other
        rows = np.flatnonzero(poses.frames <= print_at["frame"])
        paint = _painted(
            Film(clip, masks, camera, shutter.readout_s, int(print_at["frame"])), i, form, poses, rows, print_at
        )
    if before is not None and i in before.pos:
        rows = np.flatnonzero(np.isfinite(before.pos[i][:, 0]))
        if print_at and paint is None:
            paint = _painted(film, i, form, before, rows, print_at)
        first = int(before.frames[rows[-1]])
        poses = {int(before.frames[k]): (before.pos[i][k], before.quat[i][k]) for k in rows}
        poses |= approach(film, i, form, (first, poses[first]), range(first, film.last + 1), paint)
        return refine(film, i, form, poses, paint), paint.turn if paint else 0.0, about
    own = bool(print_at) and paint is None
    first = int(print_at["frame"]) if own else _best_frame(film, i)
    pose = first_pose(film, i, form, first, paint, turns).pose
    if own:
        paint = learn(film, i, form, first, pose, np.zeros(6), tuple(print_at["box"]))
    poses = approach(film, i, form, (first, pose), range(film.last + 1), paint)
    if own:
        paint = _settle(film, i, form, first, poses, tuple(print_at["box"]))
        about[f"{i}_turn_sigma_deg"] = round(float(np.degrees(paint.turn)), 2)
    seen = refine(film, i, form, poses, paint)
    return seen, paint.turn if paint else 0.0, about | _told(film, i, seen, film.last)


def _painted(film: Film, i: str, form: Form, poses: Poses, rows: np.ndarray, at: dict) -> Paint:
    k = np.flatnonzero(poses.frames == at["frame"])
    if i not in poses.pos or not len(k) or not np.isfinite(poses.pos[i][k[0], 0]):
        raise Refused("print_not_seen", f"the pose of {i} in frame {at['frame']}, where its print is, is not known")
    near = rows[np.abs(rows - k[0]) <= 2]
    a, b = near[0], near[-1]
    turn = geom.quat_to_rotvec(geom.quat_mul(poses.quat[i][b], geom.quat_conj(poses.quat[i][a])))
    speed = np.r_[poses.pos[i][b] - poses.pos[i][a], turn] / max(poses.t[b] - poses.t[a], 1e-9)
    pose, row = (poses.pos[i][k[0]], poses.quat[i][k[0]]), poses.info[i][k[0]]
    axis = geom.quat_to_mat(pose[1])[:, 2]
    spread = np.linalg.inv(row + np.diag([1e-6] * 3 + [1e-4] * 3))[3:, 3:]
    paint = learn(film, i, form, int(at["frame"]), pose, speed, tuple(at["box"]))
    return replace(paint, turn=float(np.sqrt(axis @ spread @ axis)))


def _best_frame(film: Film, i: str) -> int:
    """Where most of the thing is seen."""
    size = {f: int(np.bitwise_count(film.masks.bits[i][k]).sum()) for f, k in film.row.items()}
    return max(size, key=lambda f: (size[f], f))


def _settle(film: Film, i: str, form: Form, first: int, poses: dict[int, Pose], box: tuple) -> Paint:
    """Turn all `poses` together until the outlines of frames spread over the way are met best, and learn the paint of frame
    `first` as it is then."""
    spread = [int(f) for f in np.unique(np.linspace(0, film.last, 9).round())]
    pick = [f for k, f in enumerate(spread) if not k or not film.same(f, spread[k - 1])]
    for _ in range(4):
        speed = between(film, poses, first)
        paint = learn(film, i, form, first, poses[first], speed, box)
        some = {
            f: fit(film, i, form, f, poses[f], between(film, poses, f), paint=paint, reach=(2.5,)).pose for f in pick
        }
        turn, sigma = common_turn(film, i, form, some)
        if abs(turn) < ENOUGH:
            break
        for f, (pos, quat) in poses.items():
            poses[f] = moved(pos, quat, np.r_[np.zeros(3), turn * geom.quat_to_mat(quat)[:, 2]])
        axis = np.r_[np.zeros(3), geom.quat_to_mat(poses[first][1])[:, 2]]
        others = np.linalg.svd(axis[None])[2][1:].T
        poses[first] = fit(film, i, form, first, poses[first], speed, free=others, reach=(2.5,)).pose
    return replace(paint, turn=sigma)


def _lie(film: Film, i: str, form: Form, given: Poses) -> Seen:
    """x, y and turn of a thing that lies there, by the outline of its mask in the first frame."""
    ok = np.flatnonzero(np.isfinite(given.pos[i][:, 0]))
    if not len(ok):
        raise Refused("no_place", f"nobody says where {i} lay when its shape was made")
    pose = given.pos[i][ok[0]], given.quat[i][ok[0]]
    seen = fit(film, i, form, 0, pose, np.zeros(6), reach=(20.0, 10.0, 6.0, 4.0), free=FLAT, by="mask")
    if seen.coverage < 0.5 or seen.count < 50:
        raise Refused("object_not_seen", f"{i}: only {seen.coverage:.0%} of its outline is found in frame 0")
    return seen


def _write(out: Poses, film: Film, i: str, seen: dict[int, Seen], turn: float = 0.0) -> None:
    n = len(out.frames)
    out.pos[i], out.quat[i] = np.full((n, 3), np.nan), np.full((n, 4), np.nan)
    out.info[i], out.state[i] = np.zeros((n, 6, 6)), np.full(n, 3)
    last = None
    for f, one in sorted(seen.items()):
        if one.count < 50 or one.coverage < 0.5:
            continue
        quat = one.pose[1] if last is None or one.pose[1] @ last >= 0 else -one.pose[1]
        out.pos[i][f], out.quat[i][f], out.info[i][f], out.state[i][f] = (
            one.pose[0],
            quat,
            known(film, one.pose, one.info, turn),
            0,
        )
        last = quat


def _hand_on(out: Poses, before: Poses, i: str) -> None:
    n, k = len(out.frames), len(before.frames)
    for name, empty in (("pos", np.nan), ("quat", np.nan), ("info", 0.0), ("state", 3)):
        table = np.full((n, *getattr(before, name)[i].shape[1:]), empty)
        table[:k] = getattr(before, name)[i]
        getattr(out, name)[i] = table.astype(getattr(before, name)[i].dtype)


def _told(film: Film, i: str, seen: dict[int, Seen], last: int) -> dict[str, Any]:
    """How the thing hangs and moves in the 25 frames up to `last`."""
    rows = np.array([f for f in range(max(0, last - 24), last + 1) if f in seen])
    t, pos = film.clip.t[rows], np.array([seen[f].pose[0] for f in rows])
    R = geom.quat_to_mat(np.array([seen[f].pose[1] for f in rows]))
    turn = np.degrees(np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0])))
    lean = np.degrees(np.arctan2(R[:, :2, 2], R[:, 2, 2:]))
    line = np.polyfit(t, np.c_[1e3 * pos, turn], 1)
    off = 1e3 * pos - np.c_[t, np.ones(len(t))] @ line[:, :3]
    return {
        f"{i}_frames": len(seen),
        f"{i}_outline_px": round(float(np.median([one.rms_px for one in seen.values()])), 3),
        f"{i}_speed_mm_s": np.round(line[0, :3], 1).tolist(),
        f"{i}_uneven_mm": np.round(off.std(0), 2).tolist(),
        f"{i}_turns_deg_s": round(float(line[0, 3]), 1),
        f"{i}_leans_deg": np.round(np.median(lean, 0), 2).tolist(),
        f"{i}_from_frames": [int(rows[0]), int(rows[-1])],
    }
