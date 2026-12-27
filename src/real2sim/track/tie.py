"""Ties followed places of a soft thing to its body, and refuses those that are no places on it.

A place is chosen while the thing still has the shape of its asset, so the line of sight through it meets the drawn mesh there,
and that point goes where the mesh goes (`Assets.tie`): it hangs on the nodes of the body, or on those of the cloth around it.

What a tracker holds on to may be light and not cloth: the edge of a shadow or the bright side of a fold wanders over the cloth.
It cannot be told from one path, but from those around it: cloth stretches little, so the places beside each other move almost
as one plane piece. A place that leaves the plane of its neighbours for good is refused.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..contract import Assets, Camera, Poses, Tracks, mesh
from .rim import form_of, through

NEIGHBOURS = 12
APART = 1.5  # px: cloth between two folds may differ from a plane by this
STEEP = (
    0.3  # share of the difference between the motions around a place by which it may be off: beside a dent it is large
)
OFTEN = 0.2  # share of its frames in which a place has to be off to be refused


def tie(tracks: Tracks, camera: Camera, assets: Assets, poses: Poses) -> tuple[Tracks, dict[str, dict[str, int]]]:
    """The tracks with `nodes`, `weights` and `bound_to` for every soft thing, and per thing how many places are tied, lie
    beside its mesh, were chosen too late or wander."""
    n, width = len(tracks.object), 1
    ties: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    bound, told = {}, {}
    for k, i in enumerate(tracks.objects):
        mine = np.flatnonzero(tracks.object == k)
        soft = {a.id for a in assets.items if a.soft is not None}
        if i not in soft or i not in poses.pos or not len(mine):
            continue
        rows = np.flatnonzero(np.isfinite(poses.pos[i][:, 0]))
        still = np.isin(tracks.frames[tracks.start[mine]], poses.frames[rows])
        pose = poses.pos[i][rows[0]], poses.quat[i][rows[0]]
        form = form_of(mesh.read_obj(assets.visual_path(i)))
        local = np.full((len(mine), 3), np.nan)
        local[still] = through(form, camera, *pose, tracks.uv[tracks.start[mine[still]], mine[still]])
        on = np.isfinite(local).all(1)
        off = wanders(tracks, mine)
        good = on & ~off
        if good.any():
            ties.append((mine[good], *assets.tie(i, local[good])))
            width = max(width, ties[-1][1].shape[1])
            bound[i] = mesh.digest(assets.outside(i)[1])
        counts = {"tied": good, "beside_the_mesh": still & ~on, "chosen_too_late": ~still, "wander": on & off}
        told[i] = {name: int(which.sum()) for name, which in counts.items()}
    nodes, weights = np.full((n, width), -1), np.zeros((n, width))
    for columns, which, shares in ties:
        nodes[columns, : which.shape[1]], weights[columns, : which.shape[1]] = which, shares
    if not ties:
        return replace(tracks, nodes=None, weights=None, bound_to={}), told
    return replace(tracks, nodes=nodes, weights=weights, bound_to=bound), told


def wanders(tracks: Tracks, mine: np.ndarray) -> np.ndarray:
    """(len(mine),) bool: the place does not move as those around it do, by more than they differ among themselves: around a
    dent the cloth is no plane."""
    if len(mine) < NEIGHBOURS // 2:
        return np.zeros(len(mine), bool)
    at = tracks.uv[tracks.start[mine], mine]
    near = np.argsort(np.linalg.norm(at[:, None] - at[None], axis=-1), 1)[:, 1 : NEIGHBOURS + 1]
    bad, seen = np.zeros(len(mine)), np.zeros(len(mine))
    known = tracks.visible[:, mine] & np.isfinite(tracks.uv[:, mine, 0])
    for f in np.flatnonzero(known.any(1)):
        moved = np.nan_to_num(tracks.uv[f, mine] - at)
        for n in np.flatnonzero(known[f]):
            some = near[n][known[f, near[n]]]
            if len(some) < NEIGHBOURS // 2:
                continue
            seen[n] += 1
            middle, uneven = _plane(at[some] - at[n], moved[some])
            off = np.linalg.norm(moved[n] - middle)
            differ = np.ptp(moved[some], axis=0).max()
            bad[n] += off > max(APART, 4 * tracks.sigma[f, mine[n]]) + 3 * uneven + STEEP * differ
    return bad > OFTEN * np.maximum(seen, 1)


def _plane(away: np.ndarray, moved: np.ndarray) -> tuple[np.ndarray, float]:
    """(2,) the motion at the origin of the plane through motions (N, 2) at `away` (N, 2), and how far these lie off it in
    the middle. Single wrong ones count little."""
    rows = np.c_[np.ones(len(away)), away / max(np.abs(away).max(), 1e-9)]
    weight = np.ones(len(away))
    for _ in range(5):
        H = rows.T @ (rows * weight[:, None]) + np.diag([1e-6, 0.3, 0.3])
        plane = np.linalg.solve(H, rows.T @ (moved * weight[:, None]))
        left = np.linalg.norm(moved - rows @ plane, axis=1)
        weight = 1 / (1 + (left / max(1.5 * float(np.median(left)), 0.1)) ** 2)
    return plane[0], float(np.median(left))
