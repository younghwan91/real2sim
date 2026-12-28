"""A thing that hangs, sinks or is carried, where nobody has said how it is turned: its first pose, from its mask and a print."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ..contract import Refused, geom
from ..register.fit import moved
from .outline import Film, Paint, Pose, Seen, between, fit, look, painted
from .rim import Form, rim

APART, RIVAL = 10.0, 1.15  # degrees; how much worse another turn has to fit before the better one is believed
ALIKE = 0.7  # what is left over of a print, in units of its contrast, when it is the same one


def first_pose(film: Film, i: str, form: Form, f: int, paint: Paint | None, turns: Iterable[float]) -> Seen:
    """The pose in frame f from its mask alone: the asset stands upright, more or less, and is turned by one of `turns`
    (degrees about the vertical)."""
    mask = film.mask(i, f)
    if mask.sum() < 400:
        raise Refused("object_not_seen", f"{i} has no mask to speak of in frame {f}")
    best: list[tuple[float, Seen]] = []
    for turn in turns:
        pose = _laid_on(film, form, mask, geom.rotvec_to_quat(np.radians([0, 0, turn])))
        if pose is None:
            continue
        pose = fit(film, i, form, f, pose, np.zeros(6), reach=(12.0, 8.0, 5.0), by="mask").pose
        seen = fit(film, i, form, f, pose, np.zeros(6), reach=(5.0, 3.0))
        best.append((_misfit(seen), seen))
    least, first = min(best, key=lambda one: one[0], default=(1.0, None))
    if least > 0.5:
        raise Refused("pose_not_found", f"no pose of {i} meets its outline in frame {f}")
    if paint:
        return turned_to(film, i, form, f, first, paint)
    for misfit, other in best:
        away = float(np.degrees(geom.quat_angle(other.pose[1], first.pose[1])))
        if away > APART and misfit < RIVAL * least:
            raise Refused(
                "turn_unknown", f"{i} in frame {f} might as well be turned by {away:.0f} degrees; say where a print is"
            )
    return first


def _misfit(seen: Seen) -> float:
    """Mean square of the outline's error in px^2, no sample worth more than 1, and what was not found is worth 1."""
    return (
        float(np.mean(np.where(seen.found.ok, np.minimum(np.nan_to_num(seen.found.offset) ** 2, 1), 1)))
        if len(seen.lines)
        else 1.0
    )


def _laid_on(film: Film, form: Form, mask: np.ndarray, quat: np.ndarray) -> Pose | None:
    """The place at which a form turned like this covers as many pixels as the mask, around the same middle."""
    camera, (h, w) = film.camera, mask.shape
    y, x = np.nonzero(mask)
    want, middle = len(x), np.array([x.mean(), y.mean()]) + 0.5
    T, focal = camera.T(0), camera.K[0, 0]
    size = np.ptp(form.vertices, 0)
    depth = focal * np.sqrt(size[0] * size[2] / want)
    ray = lambda p: np.array([(p[0] - camera.K[0, 2]) / focal, (p[1] - camera.K[1, 2]) / camera.K[1, 1], 1.0])
    aim = middle.copy()
    for _ in range(12):
        pos = T[:3, 3] + T[:3, :3] @ (ray(aim) * depth)
        cover = rim(form, camera, pos, quat).covers((w, h))
        if cover.sum() < 50:
            return None
        yy, xx = np.nonzero(cover)
        aim += middle - [xx.mean() + 0.5, yy.mean() + 0.5]
        depth *= np.clip(np.sqrt(len(xx) / want), 0.7, 1.4)
    return pos, quat


def turned_to(film: Film, i: str, form: Form, f: int, seen: Seen, paint: Paint) -> Seen:
    """The same with the turn that shows the paint where it is. The outline of a round thing leaves the turn open, and one
    that has a bow on top looks almost the same turned to the left and to the right, so all turns are tried that could show
    the paint."""
    axis = geom.quat_to_mat(seen.pose[1])[:, 2]
    tried = []
    for turn in np.radians(np.arange(-90, 91, 1.0)):
        pose = moved(*seen.pose, np.r_[np.zeros(3), turn * axis])
        if known := painted(film, i, f, pose, np.zeros(6), paint):
            tried.append((known[3], pose))
    for _, pose in sorted(tried, key=lambda one: one[0])[:3]:
        best = fit(film, i, form, f, pose, np.zeros(6), paint=paint, reach=(4.0, 3.0, 2.5))
        if best.print_rms < ALIKE:
            return best
    raise Refused("print_not_seen", f"the print of {i} is not found in frame {f}")


def common_turn(film: Film, i: str, form: Form, poses: dict[int, Pose]) -> tuple[float, float]:
    """rad and its sigma: by how much all of these poses together should turn about the thing's own upright axis to meet the
    outlines best. Paint ties the frames to each other, but where it sits on the thing is only as well known as the turn in
    the frame it was learned from."""
    pull = info = 0.0
    for f, pose in poses.items():
        seen = look(film, i, form, f, pose, between(film, poses, f), 2.5)
        if seen.system is None:
            continue
        rows, residual, weight = seen.system
        H, g = rows.T @ (rows * weight[:, None]), -rows.T @ (weight * np.nan_to_num(residual))
        axis = np.r_[np.zeros(3), geom.quat_to_mat(pose[1])[:, 2]]
        others = np.linalg.svd(axis[None])[2][1:].T  # the other five directions follow by themselves
        solved = np.linalg.solve(others.T @ H @ others, np.c_[others.T @ H @ axis, others.T @ g])
        info += axis @ H @ axis - (axis @ H @ others) @ solved[:, 0]
        pull += axis @ g - (axis @ H @ others) @ solved[:, 1]
    return float(pull / max(info, 1e-9)), float(1 / np.sqrt(max(info, 1e-9)))
