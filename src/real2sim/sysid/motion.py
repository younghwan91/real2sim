"""What the video says about the motion, and how far a rollout is from it.

Both are compared as the eight corners of each body's box through the camera, in pixels of a picture 640 wide; a round
thing by what does not turn with a spin nobody sees, its centre or the ends of its axis. A
difference counts as much as it is known: S = J C J' + model, with C the covariance of the measured pose (it knows that
one camera sees depth badly), J the corners' slope against the pose, and `model` what no choice of parameters can explain:
two pixels, a third of a frame along the motion, and how far the engine itself scatters when a body starts a hair's
breadth elsewhere.

Two groups count the same: the frames in which something moves, and the places where things come to rest. Times leave the
friction open, resting places pin it. A thing that has left the picture has to be outside of it at the end.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from ..contract import Asset, Assets, Camera, Poses, Refused, Rollout, Scene, geom
from ..contract.mesh import read_obj

WIDTH = 640  # pixels: the scale of every error here
STILL = 1.5  # px: a body closer than this to a place is at that place
FLOOR = 2.0  # px, of the model everywhere
LATE = 1 / 3  # frames, of the model along the motion
SHARED = 0.2  # px that the outlines of a standing thing are off in all frames alike: more frames do not average it out
ROBUST = 3.0  # sigmas: beyond this an error counts by its size, not by its square
AFTER = 10  # frames after the last motion that show the resting places
UNSEEN = 1000.0  # px, for a corner behind the camera or a rollout that blew up
OUT = 2  # of `Poses.state`: out of the picture
WEAK = np.diag([1.0] * 3 + [0.1] * 3)  # information of 1 m and 3 rad: a direction that was not observed at all


@dataclass
class Seen:
    """One body in the compared frames: N of them, those in which it was measured. K points stand for it."""

    id: str
    points: np.ndarray  # (K, 3) in the asset frame
    rows: np.ndarray  # (N,) into `Motion.frames`
    pixels: np.ndarray  # (N, K, 2)
    white: np.ndarray  # (N, 2K, 2K), W with W' W = inverse of S
    gone: np.ndarray  # (N,) bool: at rest outside of the picture, so without pixels


class Motion:
    """The measured motion from its first moment to rest."""

    def __init__(self, scene: Scene, poses: Poses, camera: Camera, assets: Assets) -> None:
        poses = _since(poses, scene.t0)
        self.camera, self.scale = camera, WIDTH / camera.size[0]
        self.ids = [i for i in scene.pos0 if i in poses.pos]
        self.step = float(np.median(np.diff(poses.t)))
        tracks = {i: (poses.pos[i], _followed(poses.quat[i], assets.get(i), scene.quat0[i])) for i in self.ids}
        self.points = {i: points(assets.get(i), assets) for i in self.ids}
        pictures = {i: self.project(self.points[i], *tracks[i], poses.frames) for i in self.ids}
        moves = {i for i in self.ids if scene.linvel0[i].any() or scene.angvel0[i].any()}
        # row of `poses`, 0 for what sets out with a speed, None: never moves
        self.first = {i: 0 if i in moves else _leaves(p) for i, p in pictures.items()}
        self.last = {i: _arrives(p) for i, p in pictures.items()}  # None: never seen at rest
        moving = {i: n for i, n in self.first.items() if n is not None}
        if not moving:
            raise Refused("nothing_moves", f"{', '.join(self.ids) or 'no body'}: no motion, so no friction to read")
        start = max(min(moving.values()) - 1, 0)
        self.places = {
            i: np.nanmedian(p[: self.first[i]][:AFTER], 0) for i, p in pictures.items() if self.first[i] != 0
        }
        lead = min(moving, key=moving.get)
        self.lead = lead if moving[lead] else None  # moves first; None: something moves from the first frame on
        self.leaves = _crossing(poses.t, pictures[lead], self.places[lead]) if self.lead else None  # s
        rest = max((n for n in self.last.values() if n is not None), default=len(poses.t))
        end = min(rest + AFTER, len(poses.t))
        self.frames, self.t = poses.frames[start:end], poses.t[start:end]
        self.rest = rest - start  # row from which on nothing moves; behind the last one when the video ends before that
        self.bodies = []
        for i in self.ids:
            seen = np.isfinite(pictures[i][start:end]).all((1, 2))
            gone = (poses.state[i][start:end] == OUT) & (np.arange(end - start) >= self.rest) & ~seen
            rows = np.flatnonzero(seen | gone)
            if len(rows):
                white = np.tile(np.eye(pictures[i][0].size) / FLOOR, (len(rows), 1, 1))
                cover = self._cover(poses, i, tracks[i], pictures[i], start + rows[~gone[rows]])
                white[~gone[rows]] = np.linalg.inv(np.linalg.cholesky(cover))
                self.bodies.append(Seen(i, self.points[i], rows, pictures[i][start + rows], white, gone[rows]))
        self.start_sigma = {i: self._start_sigma(scene, poses, i, assets, max(start, 1)) for i in self.ids}  # m, m, rad
        self.size = sum(b.pixels.size for b in self.bodies)  # of a row of residuals
        # variance of each residual when its body is off by one sigma all the time
        self.lasting = np.concatenate(
            self._groups(lambda b, rows: np.full(b.pixels[rows].size, 1 / b.pixels[0].size), lambda n: 1 / n)
        )
        at_rest = self._groups(lambda b, rows: np.repeat(b.rows[rows] >= self.rest, b.pixels[0].size), lambda n: 1)
        self.parts = {"moving": np.concatenate(at_rest) == 0}  # which residuals of a row say what
        if any(part.any() for part in at_rest):
            self.parts["rest"] = ~self.parts["moving"]

    def project(self, points: np.ndarray, pos: np.ndarray, quat: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """(N, K, 2) pixels."""
        world = np.einsum("nij,kj->nki", geom.quat_to_mat(quat), points) + pos[:, None]
        if self.camera.T_world_cam.ndim == 2:
            return self.camera.project(world)[0] * self.scale
        return np.stack([self.camera.project(w, f)[0] for w, f in zip(world, frames)]) * self.scale

    def _cover(self, poses: Poses, i: str, track: tuple, picture: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """(N, 2K, 2K) px^2: S of the docstring above."""
        (pos, quat), frames, size = (x[rows] for x in track), poses.frames[rows], picture[0].size
        slope = self._slope(self.points[i], pos, quat, frames)
        spread = np.linalg.inv(poses.info[i][rows] + WEAK)
        speed = _speed(picture)[rows].reshape(len(rows), size)  # px per frame
        return (
            np.einsum("nij,njk,nlk->nil", slope, spread, slope)
            + LATE**2 * np.einsum("ni,nj->nij", speed, speed)
            + FLOOR**2 * np.eye(size)
        )

    def _start_sigma(self, scene: Scene, poses: Poses, i: str, assets: Assets, until: int) -> np.ndarray:
        """(3,) m, m and rad for x, y and yaw of the first state: all frames before the first motion together, and what they share."""
        corners = box_corners(assets.get(i), assets)
        slope = self._slope(corners, scene.pos0[i][None], scene.quat0[i][None], poses.frames[:1])[0]
        shared = np.linalg.inv(slope.T @ slope * 6 / len(slope) / SHARED**2 + WEAK)
        told = np.linalg.inv(poses.info[i][:until].sum(0) + WEAK)
        return np.sqrt(np.diag(told + shared))[[0, 1, 5]]

    def _slope(self, points: np.ndarray, pos: np.ndarray, quat: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """(N, 2K, 6) px per m along and per rad about the world axes, as `Poses.info` counts them."""
        slope = np.empty((len(pos), 2 * len(points), 6))
        for k, step in enumerate(1e-5 * np.eye(6)):
            ends = [
                self.project(points, pos + d[:3], geom.quat_mul(geom.rotvec_to_quat(d[3:]), quat), frames)
                for d in (step, -step)
            ]
            slope[:, :, k] = (ends[0] - ends[1]).reshape(len(pos), -1) / 2e-5
        return slope

    # --- rollouts against it -------------------------------------------------------------------------

    def errors(self, rollouts: Sequence[Rollout | None]) -> list[np.ndarray]:
        """Per body (R, N, K, 2) px, simulated minus measured; for one that should be gone how deep in the picture it is."""
        good = [n for n, r in enumerate(rollouts) if r is not None]
        found = [np.full((len(rollouts), *b.pixels.shape), UNSEEN) for b in self.bodies]
        if good:
            clock = rollouts[good[0]].t
            for b, error in zip(self.bodies, found):
                t = np.clip(self.t[b.rows], clock[0], clock[-1])
                k = np.clip(np.searchsorted(clock, t, side="right") - 1, 0, len(clock) - 2)
                u = ((t - clock[k]) / (clock[k + 1] - clock[k]))[:, None]
                pos, quat = (
                    np.stack([(1 - u) * x[k] + u * x[k + 1] for x in series])
                    for series in ([rollouts[n].pos[b.id] for n in good], [rollouts[n].quat[b.id] for n in good])
                )
                at = self.project(
                    b.points, pos.reshape(-1, 3), quat.reshape(-1, 4), np.tile(self.frames[b.rows], len(good))
                )
                at = at.reshape(len(good), *b.pixels.shape)
                error[good] = np.where(b.gone[:, None, None], self._depth(at), at - b.pixels)
        return [np.clip(np.nan_to_num(e, nan=UNSEEN), -UNSEEN, UNSEEN) for e in found]

    def _depth(self, at: np.ndarray) -> np.ndarray:
        """(..., 2) px from the nearest edge of the picture, for points in it; 0 outside."""
        size = WIDTH * np.array([1, self.camera.size[1] / self.camera.size[0]])
        return np.maximum(np.minimum(at, size - at).min(-1, keepdims=True), 0) * [1, 0]

    def residuals(self, rollouts: Sequence[Rollout | None]) -> np.ndarray:
        """(R, M): the sum of squares of a row is the loss, 1 when everything is off by one sigma."""
        white = {}
        for b, error in zip(self.bodies, self.errors(rollouts)):
            r = np.einsum("nij,rnj->rni", b.white, error.reshape(*error.shape[:2], -1))
            white[b.id] = softened(r, (r**2).mean(-1, keepdims=True))
        parts = self._groups(
            lambda b, rows: white[b.id][:, rows].reshape(len(rollouts), -1) / np.sqrt(b.pixels[rows].size),
            lambda n: n**-0.5,
        )
        return np.concatenate(parts, -1)

    def _groups(self, part, share) -> list[np.ndarray]:
        """`part(body, rows)` of every body in motion, then at rest; each body and each of the two groups counts the same."""
        groups = [[(b, (b.rows >= self.rest) == resting) for b in self.bodies] for resting in (False, True)]
        groups = [[(b, rows) for b, rows in g if rows.any()] for g in groups]
        full = [g for g in groups if g]
        return [part(b, rows) * share(len(g) * len(full)) for g in full for b, rows in g]

    def off_place(self, rollout: Rollout) -> dict[str, float]:
        """How far, in px, each body starts from where it was measured standing."""
        start = {i: self._picture(rollout, i, slice(0, 1))[0] for i in self.places}
        return {i: float(np.linalg.norm(p - self.places[i], axis=-1).mean()) for i, p in start.items()}

    def late(self, rollout: Rollout) -> float:
        """Frames by which the first body starts to move later than in the video; infinite when it never does."""
        picture = self._picture(rollout, self.lead, slice(None))
        return (_crossing(rollout.t, picture, picture[0]) - self.leaves) / self.step

    def _picture(self, rollout: Rollout, i: str, samples: slice) -> np.ndarray:
        frames = np.clip(np.searchsorted(self.camera.t, rollout.t[samples]), 0, len(self.camera.t) - 1)
        return self.project(self.points[i], rollout.pos[i][samples], rollout.quat[i][samples], frames)

    def table(self, rollouts: Sequence[Rollout | None]) -> dict[str, dict[str, float]]:
        """In px at 640 width, per body and for `all`: rms over the runs, from the first motion to rest and at rest. What
        was not measured has no entry."""
        table: dict[str, dict[str, float]] = {}
        every: dict[str, list[np.ndarray]] = {"moving": [], "rest": []}
        for b, error in zip(self.bodies, self.errors(rollouts)):
            far, rest = np.linalg.norm(error, axis=-1), b.rows >= self.rest
            for name, d in (("moving", far[:, ~rest].ravel()), ("rest", far[:, rest & ~b.gone].ravel())):
                if d.size:
                    table.setdefault(b.id, {})[name] = _rms(d)
                    every[name].append(d)
        return table | {"all": {name: _rms(np.concatenate(d)) for name, d in every.items() if d}}

    def misses(self, rollouts: Sequence[Rollout | None], windows: int = 8) -> dict[str, list]:
        """Px at 640 width to the right and down that each body is off by, the mean over its corners, in equal parts of the
        motion and last at rest; None where it was not measured."""
        edges = [*np.linspace(0, self.rest, windows + 1).round().astype(int), len(self.frames)]
        parts = [(a, z) for a, z in itertools.pairwise(edges) if z > a]
        found: dict[str, list] = {"frames": [[int(self.frames[a]), int(self.frames[z - 1])] for a, z in parts]}
        for b, error in zip(self.bodies, self.errors(rollouts)):
            seen = [(b.rows >= a) & (b.rows < z) & ~b.gone for a, z in parts]
            found[b.id] = [error[:, rows].mean((0, 1, 2)).round(1).tolist() if rows.any() else None for rows in seen]
        return found


def _since(poses: Poses, t0: float) -> Poses:
    """Without the frames before the simulation begins: things may still be held then, or not be in the picture."""
    rows = poses.t > t0 - 0.5 * np.median(np.diff(poses.t))
    tables = {k: {i: x[rows] for i, x in getattr(poses, k).items()} for k in ("pos", "quat", "info", "state")}
    return replace(poses, frames=poses.frames[rows], t=poses.t[rows], **tables)


def softened(r: np.ndarray, square: np.ndarray) -> np.ndarray:
    """`r` in sigmas, less where the mean square of its sample is large: its own square is then Charbonnier's
    2 c^2 (sqrt(1 + square / c^2) - 1)."""
    return r * np.sqrt(2 / (1 + np.sqrt(1 + square / ROBUST**2)))


def points(asset: Asset, assets: Assets) -> np.ndarray:
    """(K, 3) in the asset frame: what stands for the body in the picture."""
    corners = box_corners(asset, assets)
    if asset.symmetry == "sphere":
        return corners.mean(0, keepdims=True)
    if asset.symmetry == "axis_z":
        return corners.mean(0) * [1, 1, 0] + [[0, 0, z] for z in (corners[:, 2].min(), corners[:, 2].max())]
    return corners


def box_corners(asset: Asset, assets: Assets) -> np.ndarray:
    """(8, 3) corners of the box around the collision shapes."""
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


def _followed(quat: np.ndarray, asset: Asset, start: np.ndarray) -> np.ndarray:
    """The turns of a box, each written so that it goes on from the one before and the first from the scene's start: a
    tracker may give any of the turns that look the same."""
    if asset.symmetry != "box" or len(asset.collision) != 1:
        return quat
    turns, found, last = geom.box_turns(np.array(asset.collision[0].size)), quat.copy(), start
    for n in np.flatnonzero(np.isfinite(quat).all(1)):
        same = geom.quat_mul(quat[n], turns)
        found[n] = last = same[np.argmin(geom.quat_angle(same, last))]
    return found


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


def _crossing(t: np.ndarray, picture: np.ndarray, place: np.ndarray) -> float:
    """When the corners are for good more than STILL from their place, between two samples."""
    seen = np.isfinite(picture).all((1, 2))
    t, far = t[seen], np.linalg.norm(picture[seen] - place, axis=-1).mean(-1)
    still = np.flatnonzero(far <= STILL)
    if not len(still) or still[-1] == len(far) - 1:
        return float(np.inf if len(still) else t[0])
    k = still[-1]
    return float(t[k] + (STILL - far[k]) / (far[k + 1] - far[k]) * (t[k + 1] - t[k]))


def _apart(picture: np.ndarray, place: np.ndarray) -> np.ndarray:
    return np.linalg.norm(picture - place, axis=-1).mean(-1) > STILL


def _speed(picture: np.ndarray) -> np.ndarray:
    """Pixels per frame at each frame, 0 where no neighbour was measured."""
    before, after = np.full_like(picture, np.nan), np.full_like(picture, np.nan)
    before[1:], after[:-1] = np.diff(picture, axis=0), np.diff(picture, axis=0)
    both = np.stack([before, after])
    count = np.isfinite(both).sum(0)
    return np.nan_to_num(both).sum(0) / np.maximum(count, 1)


def _rms(d: np.ndarray) -> float:
    return round(float(np.sqrt((d**2).mean())), 2)
