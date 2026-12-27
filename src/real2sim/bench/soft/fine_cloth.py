"""The fine cloth of a run of `zozo_press`, put on the visual mesh of the set it was made from and into the rollout whose weight pressed it.

    python -m real2sim.bench.soft.fine_cloth run.npz pillow.npz <assets folder> <rollout folder> out/

Far from the weight a vertex is the set's own place plus what the computed cloth moved since the moment before the touch: the cloth that found its
rest in the run lies some millimetres beside the seen one, and frame 0 has to stay what it is. Behind the weight and beside it the vertex lies
where it was computed. In front of it frame 0's own folds are in the paint, so there the cloth follows the broad part of the computed motion
alone: of folds narrower than 7 cm less than a fifth is left, or the picture would show two sets of them. The cord turns with the seam.
Where the set's cloth goes through itself its places are no use once they are seen. A run whose cloth had the seen lengths (`slack` in `sewn`) has
sound places there with the same outline: they take over in the first third of a second after the touch, while the front still hides the spot.
With the flat cut they have not, their surplus stands up as a hump; then the spot stays as it is and the summary counts it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import Delaunay, cKDTree

from ...contract.mesh import read_obj
from .sewn import crossings, turning
from .zozo_press import turned

FILM = 30.0  # frames per second
BROAD = 0.025  # m: the Gaussian that takes the folds out in front of the weight; 7 cm wide ones keep a fifth of their height
AHEAD = (0.09, 0.16)  # m in front of the weight's middle, over which the full motion passes into the broad one
TORN = 0.04  # m on the panel, over which the computed places of a torn spot pass into the set's
HIDDEN = 10.0  # frames after the touch in which they take over
AROUND = (0.09, 0.17)  # m around it, over which the computed place passes into the set's


def step(value: np.ndarray, low: float = 0.0, high: float = 1.0) -> np.ndarray:
    t = np.clip((value - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


class Skin:
    """Every vertex of the visual mesh, from the nodes of the computed cloth."""

    def __init__(self, pillow: dict[str, np.ndarray], meshes: Path):
        m = np.load(meshes / "pillow_panels.npz")
        flat, seam = m["drawn_flat"].astype(float), m["drawn_seam"]
        self.place = np.asarray(read_obj(meshes / "pillow.obj").vertices, float) + pillow["lift"]
        self.pick, self.faces, self.rim = pillow["pick"], pillow["faces"], len(seam)
        # nodes of the lower sheet that were left out: straight between the three around them on the panel
        self.rest = np.setdiff1d(np.arange(len(flat)), self.pick)
        low = np.flatnonzero(pillow["side"] <= 0)
        own = pillow["flat"][low].copy()
        on_seam, half = pillow["side"][low] == 0, np.abs(own).max(0)
        own[on_seam] *= 1 + 1e-4 * (1 - (np.abs(own[on_seam]) / half)[:, ::-1] ** 2)
        mesh = Delaunay(own)
        inside = flat[self.rest] * (1 - 1e-5)
        k = mesh.find_simplex(inside)
        if (k < 0).any():
            raise ValueError("the visual mesh reaches beyond the panel")
        share = np.einsum("nij,nj->ni", mesh.transform[k, :2], inside - mesh.transform[k, 2])
        self.share, self.three = np.column_stack([share, 1 - share.sum(1)]), low[mesh.simplices[k]]
        # the cord: rings of vertices around the places of the seam
        self.cord = np.arange(len(flat), len(self.place))
        self.on = cKDTree(self.place[seam]).query(self.place[self.cord])[1]
        self.arm = self.place[self.cord] - self.place[seam][self.on]
        self.seam, self.start = seam, self._frames(self.place[self.pick])

    def _frames(self, x: np.ndarray) -> np.ndarray:
        """(rim, 3, 3) on every place of the seam: along it, out of the pillow, across both."""
        seam = x[: self.rim]
        along = np.roll(seam, -1, 0) - np.roll(seam, 1, 0)
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        middle, out = x[self.faces].mean(1), np.zeros_like(seam)
        for k in range(3):
            on = self.faces[:, k] < self.rim
            np.add.at(out, self.faces[on, k], seam[self.faces[on, k]] - middle[on])
        for _ in range(3):
            out = 0.5 * out + 0.25 * (np.roll(out, 1, 0) + np.roll(out, -1, 0))
        out -= (out * along).sum(1, keepdims=True) * along
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        return np.stack([along, out, np.cross(along, out)], 2)

    def __call__(self, move: np.ndarray) -> np.ndarray:
        """`move`: how far each node of the computed cloth goes from the set's place for it."""
        x = self.place.copy()
        x[self.pick] += move
        x[self.rest] += (move[self.three] * self.share[..., None]).sum(1)
        turn = self._frames(x[self.pick]) @ self.start.transpose(0, 2, 1)
        x[self.cord] = x[self.seam][self.on] + np.einsum("nij,nj->ni", turn[self.on], self.arm)
        return x


def broadened(flat: np.ndarray, faces: np.ndarray, moves: np.ndarray, width: float, times: int = 2) -> np.ndarray:
    """`moves` (nodes, any) spread along the cloth as heat would, as far as a Gaussian of this width. Lengths are those of the flat cut."""
    n, mass, rows, cols, values = len(flat), np.zeros(len(flat)), [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, v = flat[faces[:, a]] - flat[faces[:, c]], flat[faces[:, b]] - flat[faces[:, c]]
        area = np.abs(turning(flat, faces))  # twice
        half = np.clip((u * v).sum(1) / area, -5, 5) / 2
        for node in (a, b):
            np.add.at(mass, faces[:, node], area / 12)  # each corner comes up twice
        for i, j, sign in ((a, b, -1), (b, a, -1), (a, a, 1), (b, b, 1)):
            rows.append(faces[:, i]), cols.append(faces[:, j]), values.append(sign * half)
    stiff: csr_matrix = coo_matrix(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    solve = splu((diags(mass) + width**2 / 2 / times * stiff).tocsc()).solve
    for _ in range(times):
        moves = solve(mass[:, None] * moves)
    return moves


def torn(pillow: dict[str, np.ndarray]) -> np.ndarray:
    """(nodes,) 1 where the set's cloth had to be taken out of itself and the run has better places, 0 farther than `TORN` from there on the
    panel, on both sheets alike. Only in the back half: a spot in the front half is seen from the first frame on, there it would jump."""
    hot = (np.linalg.norm(pillow["cover"] - pillow["drawn"], axis=1) > 1e-3) & (pillow["flat"][:, 1] > 0)
    if not hot.any() or np.isnan(pillow.get("slack", np.nan)):
        return np.zeros(len(hot))
    return 1 - step(cKDTree(pillow["flat"][hot]).query(pillow["flat"])[0], 0, TORN)


class Iron:
    """The weight's body: puts cloth that lies in it back on its surface."""

    def __init__(self, x: np.ndarray, faces: np.ndarray, air: float = 0.0003):
        normal = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
        self.normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        self.corner, self.tree, self.air, self.reach = x[faces[:, 0]], cKDTree(x[faces].mean(1)), air, np.abs(x).max()

    def off(self, points: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, float]:
        turn = turned(quat)
        own = (points - pos) @ turn
        near = np.flatnonzero(np.abs(own).max(1) < self.reach)
        if not len(near):
            return points, 0.0
        face = self.tree.query(own[near])[1]
        depth = ((own[near] - self.corner[face]) * self.normal[face]).sum(1)
        hit = depth < self.air
        points = points.copy()
        back = own[near[hit]] + self.normal[face[hit]] * (self.air - depth[hit])[:, None]
        points[near[hit]] = back @ turn.T + pos
        return points, max(0.0, -float(depth.min()))


def drawn(run: dict, pillow: dict, meshes: Path, t: np.ndarray, touch: float = 88.0) -> np.ndarray:
    """(len(t), V, 3) m, world: the visual mesh at these times of the clip. `touch`: the last frame before the weight arrives."""
    skin, iron = Skin(pillow, meshes), Iron(pillow["weight"], pillow["weight_faces"])
    frame, x, upper = run["frame"], run["cover"].astype(float), pillow["side"] >= 0
    ref = int(np.argmin(np.abs(frame - touch)))
    beside = skin.place[skin.pick] - x[ref]  # from the cloth at rest in the run to the seen one
    way = [
        np.stack([np.interp(t * FILM, run["way_frame"], c) for c in run[key].T], 1) for key in ("way_pos", "way_quat")
    ]
    front = np.flatnonzero(pillow["flat"][:, 1] < 0.09)
    own = np.full(len(upper), -1)
    own[front] = np.arange(len(front))
    faces = own[pillow["faces"]][(own[pillow["faces"]] >= 0).all(1)]
    since = (x[ref:, front] - x[ref, front]).transpose(1, 0, 2)
    broad = broadened(pillow["flat"][front], faces, since.reshape(len(front), -1), BROAD).reshape(since.shape)
    spoilt = torn(pillow)
    out, deepest = np.empty((len(t), len(skin.place), 3), np.float32), 0.0
    for s, now in enumerate(t * FILM):
        if now <= frame[ref]:
            out[s] = skin.place + pillow["origin"]
            continue
        i = min(int(np.searchsorted(frame, now, side="right")) - 1, len(frame) - 2)
        u = float(np.clip((now - frame[i]) / (frame[i + 1] - frame[i]), 0, 1))
        cloth = x[i] * (1 - u) + x[i + 1] * u
        move, weight = cloth - x[ref], way[0][s]
        ahead = step(weight[1] - cloth[front, 1], *AHEAD)[:, None]
        slow = broad[:, i - ref] * (1 - u) + broad[:, i + 1 - ref] * u
        move[front] = move[front] * (1 - ahead) + slow * ahead
        near = 1 - step(np.linalg.norm(cloth[:, :2] - weight[:2], axis=1), *AROUND)
        computed = upper * near * step(np.linalg.norm(move, axis=1), 0, 0.02)
        computed = np.maximum(computed, spoilt * step(np.array(now - frame[ref]), 0, HIDDEN))
        place = skin(move - beside * computed[:, None])
        shown = skin.pick[upper]
        place[shown], depth = iron.off(place[shown], weight, way[1][s] / np.linalg.norm(way[1][s]))
        deepest = max(deepest, depth)
        out[s] = place + pillow["origin"]
    print(
        f"{len(t)} samples of {len(skin.place)} vertices; cloth was up to {1e3 * deepest:.1f} mm in the iron and was put back"
    )
    # the computed cloth never does; the set's may, and then its places carry that into the picture as a ragged spot
    print(
        f"in the last sample the drawn cloth goes through itself in {len(crossings(out[-1][skin.pick], pillow['faces']))} places"
    )
    return out


def main() -> None:
    from ...contract.artifacts import Assets, Rollout

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("run", "pillow", "assets", "rollout", "out"):
        parser.add_argument(name, type=Path)
    given = parser.parse_args()
    assets, rollout = Assets.load(given.assets), Rollout.load(given.rollout)
    run, pillow = dict(np.load(given.run)), dict(np.load(given.pillow))
    rollout.drawn = {"pillow": drawn(run, pillow, Path(assets.meshes), np.asarray(rollout.soft_t, float))}
    rollout.engine += "+zozo-ppf@2026-12-27-20-59"
    rollout.save(given.out)
    if said := Rollout.load(given.out).check():
        raise SystemExit("\n".join(said))
    rollout.surface(
        assets, "pillow", float(rollout.soft_t[0])
    )  # refuses a cloth that does not begin as the visual mesh


if __name__ == "__main__":
    main()
