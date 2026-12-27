"""The driver: a body that turns about a fixed upright axis. Its angle is measured in every frame.

The simulation gets the constant motion of the frames before the first contact. Whether the later frames follow that
motion tells if the contact holds the driver up, and how good the motion is."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contract import Assets, Camera, Clip, Poses, geom
from ..register.fit import Picture, Solid, fit_pose, solid_of
from .series import Crew, Scene

UP = np.array([0, 0, 1.0])
LEAST = 0.25  # share of the driver's lines that must be found: tape or a hand may cover much of it
JUMP = 0.01  # rad; a frame that is farther from the middle of its neighbours was misread


@dataclass
class Turned:
    pos: np.ndarray  # (F, 3)
    quat: np.ndarray  # (F, 4)
    info: np.ndarray  # (F, 6, 6)
    state: np.ndarray  # (F,)
    angle: np.ndarray  # (F,) rad about the axis, NaN where it was not found
    constant: tuple[float, float]  # rad at t = 0 and rad/s, of the frames before the contact
    sigma: tuple[float, float]

    def late(self, t: np.ndarray) -> np.ndarray:
        """(F,) rad: how far each frame is ahead of the constant motion."""
        return self.angle - self.constant[0] - self.constant[1] * t


def axis(start: Poses, i: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Where the upright axis stands (3,), the arm (3,) from it to the body's origin at angle 0, and the angle (F,);
    None when the body does not turn about one."""
    quat, pos = start.quat[i], start.pos[i]
    ok = np.isfinite(quat).all(1)
    if ok.sum() < 2 or np.abs(quat[ok, 1:3]).max() > 1e-6:
        return None
    angle = np.full(len(quat), np.nan)
    angle[ok] = np.unwrap(2 * np.arctan2(quat[ok, 3], quat[ok, 0]))
    if np.ptp(angle[ok]) < 0.05:
        return None
    c, s, one, zero = np.cos(angle[ok]), np.sin(angle[ok]), np.ones(ok.sum()), np.zeros(ok.sum())
    rows = np.concatenate([np.stack([one, zero, c, -s], 1), np.stack([zero, one, s, c], 1)])
    x, y, a, b = np.linalg.lstsq(rows, pos[ok, :2].T.ravel(), rcond=None)[0]
    return np.array([x, y, 0]), np.array([a, b, pos[ok, 2].mean()]), angle


def turned(crew: Crew, clip: Clip, assets: Assets, start: Poses, i: str, bodies: Poses, before: tuple[int, int],
           readout_s: float) -> Turned | None:  # fmt: skip
    """The driver `i` in every frame, near where `start` has it. `bodies`: what may stand in front of it. `before`: the
    first and last frame of the constant motion. None when it does not turn about an upright axis."""
    found = axis(start, i)
    if found is None:
        return None
    centre, arm, first = found
    count, t = len(clip), np.asarray(clip.t)
    known = np.isfinite(first)
    rate, zero = np.polyfit(start.t[known], first[known], 1)
    solid, solids = solid_of(assets, i), {b: solid_of(assets, b) for b in bodies.pos}
    seen, state, ahead = {}, np.full(count, 3), np.zeros(count)
    for _ in range(4):  # frames that do not find it from the start's motion try again from what their neighbours say
        left = [f for f in range(count) if state[f] == 3]
        jobs = [(f, solid, centre, arm, zero + rate * t[f] + ahead[f],
                 [(solids[b], *pose) for b, pose in at(bodies, f).items()]) for f in left]  # fmt: skip
        for f, (what, one) in zip(left, crew.map(look, jobs)):
            state[f] = what
            if one is not None:
                seen[f] = one
        ok = np.array(sorted(seen), int)
        if len(ok) in (0, count - np.count_nonzero((state == 1) | (state == 2))):
            break
        ahead = np.interp(t, t[ok], [seen[f][0] - zero - rate * t[f] for f in ok])
    pos, quat = np.full((count, 3), np.nan), np.full((count, 4), np.nan)
    info, angle, sigma = np.zeros((count, 6, 6)), np.full(count, np.nan), np.ones(count)
    for f, (value, spread, row, own) in seen.items():
        angle[f] = value - rate * geom.row_time(0.0, row, clip.size[1], readout_s)
        pos[f], quat[f] = _pose(centre, arm, angle[f])
        info[f], sigma[f] = own, spread
    smooth = angle - rate * t
    for f in seen:
        if abs(smooth[f] - np.nanmedian(smooth[max(f - 2, 0) : f + 3])) > JUMP:
            pos[f], quat[f], info[f], angle[f], state[f] = np.nan, np.nan, 0, np.nan, 3
    use = np.isfinite(angle) & (np.arange(count) >= before[0]) & (np.arange(count) <= before[1])
    if use.sum() < 5:
        return None
    (speed, begin), spread = np.polyfit(t[use], angle[use], 1, w=1 / sigma[use], cov="unscaled")
    return Turned(pos, quat, info, state, angle, (float(begin), float(speed)), tuple(np.sqrt(np.diag(spread))[::-1]))


def at(poses: Poses, f: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {i: (poses.pos[i][f], poses.quat[i][f]) for i in poses.pos if np.isfinite(poses.pos[i][f, 0])}


def look(scene: Scene, f: int, solid: Solid, centre: np.ndarray, arm: np.ndarray, guess: float, others: list) -> tuple:
    """(state, (angle and its sigma, the picture row it was seen in, information of the pose)) of one frame."""
    camera, place = scene.camera, _pose(centre, arm, guess)
    window, corner = _window(camera, solid.corners, place)
    if window is None:
        return 2, None
    picture = Picture(scene.whole[f][window], camera.size, corner, 1.0)
    turn = np.r_[np.cross(UP, place[0] - centre), UP][:, None]
    one = fit_pose(picture, camera, solid, *place, others=others, free=turn)
    if len(one.lines) < 8:
        return 1, None
    if one.coverage < LEAST:
        return 3, None
    angle = guess + geom.quat_to_rotvec(geom.quat_mul(one.quat, geom.quat_conj(place[1])))[2]
    sigma = 1 / np.sqrt(max((turn.T @ one.info @ turn).item(), 1e-9))
    return 0, (angle, sigma, float(one.lines.pixel[:, 1].mean()), one.info)


def _pose(centre: np.ndarray, arm: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    quat = geom.rotvec_to_quat(angle * UP)
    return centre + geom.quat_to_mat(quat) @ arm, quat


def _window(camera: Camera, corners: np.ndarray, place: tuple[np.ndarray, np.ndarray]) -> tuple:
    """The part of the picture around a body, as slices and as its top left pixel; None when there is none."""
    pixel, depth = camera.project(corners @ geom.quat_to_mat(place[1]).T + place[0])
    x0, y0 = np.clip(np.floor(pixel.min(0)) - 24, 0, camera.size).astype(int)
    x1, y1 = np.clip(np.ceil(pixel.max(0)) + 24, 0, camera.size).astype(int)
    if depth.min() <= 0 or x1 - x0 < 60 or y1 - y0 < 30:
        return None, None
    return np.s_[y0:y1, x0:x1], (int(x0), int(y0))
