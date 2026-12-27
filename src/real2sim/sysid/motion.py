"""What the video says about the motion, and how far a rollout is from it.

Both are compared as the eight corners of each body's box through the camera, in pixels of a picture 640 wide. A
difference counts as much as it is known: S = J C J' + model, with C the covariance of the measured pose (it knows that
one camera sees depth badly), J the corners' slope against the pose, and `model` what no choice of parameters can explain:
two pixels, a third of a frame along the motion, and how far the engine itself scatters when a body starts a hair's
breadth elsewhere.

Two groups count the same: the frames in which something moves, and the places where things come to rest. Times leave the
friction open, resting places pin it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..contract import Asset, Assets, Camera, Poses, Rollout, Scene, geom
from ..contract.mesh import read_obj

WIDTH = 640  # pixels: the scale of every error here
STILL = 1.5  # px: a body closer than this to a place is at that place
FLOOR = 2.0  # px, of the model everywhere
LATE = 1 / 3  # frames, of the model along the motion
ROBUST = 3.0  # sigmas: beyond this an error counts by its size, not by its square
AFTER = 10  # frames after the last motion that show the resting places
UNSEEN = 1000.0  # px, for a corner behind the camera or a rollout that blew up


@dataclass
class Seen:
    """One body in the compared frames: N of them, those in which it was measured."""

    id: str
    corners: np.ndarray  # (8, 3) in the asset frame
    rows: np.ndarray  # (N,) into `Motion.frames`
    pixels: np.ndarray  # (N, 8, 2)
    cover: np.ndarray  # (N, 16, 16) px^2, S without the engine's own scatter
    white: np.ndarray  # (N, 16, 16), W with W' W = inverse of S


class Motion:
    """The measured motion from its first moment to rest."""

    def __init__(self, scene: Scene, poses: Poses, camera: Camera, assets: Assets) -> None:
        self.camera, self.scale = camera, WIDTH / camera.size[0]
        self.ids = [i for i in scene.pos0 if i in poses.pos]
        self.step = float(np.median(np.diff(poses.t)))
        tracks = {i: _track(poses, i, scene.quat0[i]) for i in self.ids}
        corners = {i: box_corners(assets.get(i), assets) for i in self.ids}
        pictures = {i: self.project(corners[i], *tracks[i], poses.frames) for i in self.ids}
        self.first = {i: _leaves(p) for i, p in pictures.items()}  # row of `poses`, None: never moves
        self.last = {i: _arrives(p) for i, p in pictures.items()}  # None: never seen at rest
        moving = [n for n in self.first.values() if n is not None]
        if not moving:
            raise ValueError("nothing moves in this clip")
        start = max(min(moving) - 1, 0)
        rest = max((n for n in self.last.values() if n is not None), default=len(poses.t) - 1)
        end = min(rest + AFTER, len(poses.t))
        self.frames, self.t = poses.frames[start:end], poses.t[start:end]
        self.rest = rest - start  # row from which on nothing moves
        self.bodies = []
        for i in self.ids:
            rows = np.flatnonzero(np.isfinite(pictures[i][start:end]).all((1, 2)))
            if len(rows):
                cover = self._cover(poses, i, corners[i], tracks[i], pictures[i], start + rows)
                self.bodies.append(Seen(i, corners[i], rows, pictures[i][start + rows], cover, _whiten(cover)))

    def project(self, corners: np.ndarray, pos: np.ndarray, quat: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """(N, 8, 2) pixels."""
        world = np.einsum("nij,kj->nki", geom.quat_to_mat(quat), corners) + pos[:, None]
        if self.camera.T_world_cam.ndim == 2:
            return self.camera.project(world)[0] * self.scale
        return np.stack([self.camera.project(w, f)[0] for w, f in zip(world, frames)]) * self.scale

    def _cover(self, poses: Poses, i: str, corners: np.ndarray, track, picture: np.ndarray, rows: np.ndarray):
        pos, quat = track[0][rows], track[1][rows]
        slope = np.empty((len(rows), 16, 6))
        for k in range(6):  # 3 m along and 3 rad about the world axes, as `Poses.info` counts them
            step = np.zeros((1, 3))
            step[0, k % 3] = 1e-5
            sides = [
                self.project(corners, pos + s * step, quat, poses.frames[rows])
                if k < 3
                else self.project(corners, pos, geom.quat_mul(geom.rotvec_to_quat(s * step), quat), poses.frames[rows])
                for s in (1, -1)
            ]
            slope[:, :, k] = (sides[0] - sides[1]).reshape(len(rows), 16) / 2e-5
        weak = np.diag([1.0] * 3 + [0.1] * 3)  # 1 m and 3 rad: a direction that was not observed at all
        spread = np.linalg.inv(poses.info[i][rows] + weak)
        speed = _speed(picture)[rows].reshape(len(rows), 16)  # px per frame
        return (
            np.einsum("nij,njk,nlk->nil", slope, spread, slope)
            + LATE**2 * np.einsum("ni,nj->nij", speed, speed)
            + FLOOR**2 * np.eye(16)
        )

    # --- a rollout against it ------------------------------------------------------------------------

    def errors(self, rollout: Rollout | None) -> list[np.ndarray]:
        """Per body (N, 8, 2) px, simulated minus measured."""
        found = []
        for b in self.bodies:
            if rollout is None:
                found.append(np.full_like(b.pixels, UNSEEN))
                continue
            pos, quat = rollout.at(b.id, self.t[b.rows])
            error = self.project(b.corners, pos, quat, self.frames[b.rows]) - b.pixels
            found.append(np.clip(np.nan_to_num(error, nan=UNSEEN), -UNSEEN, UNSEEN))
        return found

    def residuals(self, rollout: Rollout | None) -> np.ndarray:
        """One vector whose sum of squares is the loss: 1 when everything is off by one sigma."""
        parts = {False: [], True: []}
        for b, error in zip(self.bodies, self.errors(rollout)):
            r = np.einsum("nij,nj->ni", b.white, error.reshape(len(error), 16))
            size = np.sqrt((r**2).mean(1) / ROBUST**2)
            r = r * np.sqrt(2 / (1 + np.sqrt(1 + size**2)))[:, None]  # its square is Charbonnier's 2c^2(sqrt(1+s^2)-1)
            for resting, part in parts.items():
                rows = (b.rows >= self.rest) == resting
                if rows.any():
                    part.append(r[rows].ravel() / np.sqrt(16 * rows.sum()))  # each body counts the same
        full = [np.concatenate(p) / np.sqrt(len(p)) for p in parts.values() if p]
        return np.concatenate(full) / np.sqrt(len(full))

    def scatter(self, rollouts: Sequence[Rollout | None]) -> None:
        """Count what the engine scatters by itself: `rollouts` differ only by a hair's breadth in the start."""
        good = [self.errors(r) for r in rollouts if r is not None]
        for k, b in enumerate(self.bodies):
            moved = np.stack([g[k].reshape(-1, 16) for g in good])
            moved = moved - np.median(moved, 0)
            moved = np.clip(moved, -50, 50)
            b.white = _whiten(b.cover + np.einsum("rni,rnj->nij", moved, moved) / max(len(good) - 1, 1))

    def table(self, rollout: Rollout | None) -> dict[str, dict[str, float]]:
        """In px at 640 width, per body and for `all`: rms from the first motion to rest, and at rest."""
        rows = {
            b.id: (np.linalg.norm(e, axis=-1), b.rows >= self.rest) for b, e in zip(self.bodies, self.errors(rollout))
        }
        table = {i: {"moving": _rms(d[~rest]), "rest": _rms(d[rest])} for i, (d, rest) in rows.items()}
        table["all"] = {
            "moving": _rms(np.concatenate([d[~rest] for d, rest in rows.values()])),
            "rest": _rms(np.concatenate([d[rest] for d, rest in rows.values()])),
        }
        return table


def box_corners(asset: Asset, assets: Assets) -> np.ndarray:
    """(8, 3) corners, in the asset frame, of the box around the collision shapes."""
    points = []
    for s in asset.collision:
        if s.kind == "convex":
            local = read_obj(assets.meshes / s.mesh).vertices
        else:
            half = {"box": np.array(s.size) / 2, "sphere": np.repeat(s.size[0], 3)}.get(s.kind)
            if half is None:
                caps = s.size[0] if s.kind == "capsule" else 0.0
                half = np.array([s.size[0], s.size[0], s.size[1] / 2 + caps])
            local = SIGNS * half
        points.append(local @ geom.quat_to_mat(s.quat).T + s.pos)
    low, high = np.concatenate(points).min(0), np.concatenate(points).max(0)
    return (low + high) / 2 + SIGNS * (high - low) / 2


SIGNS = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)])


def _track(poses: Poses, i: str, quat0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return poses.pos[i], poses.quat[i]


def _leaves(picture: np.ndarray) -> int | None:
    """Row after the last one in which the corners are still where they were first seen; None: they never leave."""
    seen = np.flatnonzero(np.isfinite(picture).all((1, 2)))
    if not len(seen):
        return None
    away = _apart(picture[seen], np.median(picture[seen[:AFTER]], 0))
    return None if not away[-1] else int(seen[np.flatnonzero(~away)[-1]]) + 1 if (~away).any() else int(seen[0])


def _arrives(picture: np.ndarray) -> int | None:
    """Row from which on the corners stay where they are last seen; None: still moving, or not seen to the end."""
    seen = np.isfinite(picture).all((1, 2))
    if not seen[-AFTER:].all():
        return None
    away = np.ones(len(picture), bool)
    away[seen] = _apart(picture[seen], np.median(picture[-AFTER:], 0))
    return None if away[-AFTER:].any() else int(np.flatnonzero(away)[-1]) + 1 if away.any() else 0


def _apart(picture: np.ndarray, place: np.ndarray) -> np.ndarray:
    return np.linalg.norm(picture - place, axis=-1).mean(-1) > STILL


def _speed(picture: np.ndarray) -> np.ndarray:
    """Pixels per frame at each frame, 0 where no neighbour was measured."""
    before, after = np.full_like(picture, np.nan), np.full_like(picture, np.nan)
    before[1:], after[:-1] = np.diff(picture, axis=0), np.diff(picture, axis=0)
    both = np.stack([before, after])
    count = np.isfinite(both).sum(0)
    return np.nan_to_num(both).sum(0) / np.maximum(count, 1)


def _whiten(cover: np.ndarray) -> np.ndarray:
    return np.linalg.inv(np.linalg.cholesky(cover))


def _rms(d: np.ndarray) -> float:
    return float(np.sqrt((d**2).mean())) if d.size else float("nan")


Values = Mapping[str, float]
