"""Brings a body into our camera: moved, turned and sized until its outline lies on the mask, at the depth that the camera's
point map gives or, when it stands there, on the table. A small smooth bend then puts the outline where it is seen.

A picture alone cannot tell a small thing nearby from a large one far away, so outline and depth are two different terms.
What the model has imagined, the back above all, is moved along and otherwise left as it is.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ...contract import Camera, Refused, geom, mesh

RIM = 2.0  # px; how far the outline of a generated thing may be off, 1 sigma
DEEP = 0.03  # relative, 1 sigma, of the point map's depth
TABLE = 0.002  # m, 1 sigma, of the lowest point of a thing that stands on the support
# Share of its height below which the lowest seen point of a standing thing lies: something soft may hide its foot.
STANDS = 0.4


@dataclass
class Sight:
    """What the picture says about one thing, in pixels of the working grid."""

    rim: np.ndarray  # (N, 2) places on its own outline: not where something else covers it or the picture ends
    inner: np.ndarray  # (M, 2) places well inside it
    depth: np.ndarray  # (M,) their depth in the camera; NaN: not known
    stands: bool  # on the support


def sight(mask: np.ndarray, others: np.ndarray, camera: Camera, points: np.ndarray | None, frame: int = 0) -> Sight:
    """`mask` and `others` (H, W) bool: the pixels that show the thing, and those that show anything that may cover it.
    `points` (h, w, 3) in the camera's axes on a raster over the whole picture, NaN where unknown."""
    height, width = mask.shape
    near = cv2.dilate(others.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    near[:3], near[-3:], near[:, :3], near[:, -3:] = True, True, True, True
    lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    rim = np.concatenate([line[:, 0] for line in lines if len(line) > 40] or [np.empty((0, 2), int)])
    rim = rim[~near[rim[:, 1], rim[:, 0]]]
    if len(rim) < 40:
        raise Refused("hidden", "nearly all of the outline is covered or outside the picture")
    rim = rim[np.linspace(0, len(rim) - 1, min(len(rim), 600)).astype(int)] + 0.5
    deep = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.nonzero(deep > max(3.0, 0.1 * deep.max()))
    few = np.linspace(0, len(x) - 1, min(len(x), 800)).astype(int)
    inner, depth, stands = np.stack([x[few], y[few]], -1) + 0.5, np.full(len(few), np.nan), False
    if points is not None:
        h, w = points.shape[:2]
        xyz = points[(inner[:, 1] * h / height).astype(int), (inner[:, 0] * w / width).astype(int)]
        depth = xyz[:, 2]
        high = geom.transform(camera.T(frame), xyz)[:, 2]
        low, top = np.nanpercentile(high, [3, 97])
        stands = bool(abs(low) < STANDS * (top - low))
    return Sight(rim, inner, depth, stands)


@dataclass
class Skin:
    """A closed surface as points in the camera's axes."""

    x: np.ndarray  # (N, 3) the vertices, then the middles of the faces
    normal: np.ndarray  # (N, 3) unit, outward
    gap: float  # how far a place of the surface may be from the nearest of them

    def moved(self, move: Move) -> Skin:
        return Skin(move(self.x), self.normal @ move.turn.T, self.gap * move.size)


def skin_of(m: mesh.Mesh) -> Skin:
    corners = m.vertices[m.faces]
    flat = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    around = np.stack([np.bincount(m.faces.ravel(), np.repeat(flat[:, k], 3), len(m.vertices)) for k in range(3)], -1)
    normal = np.concatenate([around, flat])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    longest = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=-1).max(1)
    return Skin(np.concatenate([m.vertices, corners.mean(1)]), normal, 0.45 * float(np.percentile(longest, 98)))


@dataclass
class Drawn:
    """What a camera sees of a surface, on a window of the picture that may reach beyond its borders."""

    away: np.ndarray  # signed distance to the outline in px of the working grid, below 0 inside
    point: np.ndarray  # number of the point of the skin that is seen nearest to every place
    corner: np.ndarray  # px of the window's first place
    scale: float  # places per px


def draw(skin: Skin, camera: Camera, scale: float = 1.0) -> Drawn:
    """The points are closed to a surface: those in the picture by as much as they may lie apart. Seen are only those that
    face the camera, because between two of them one may look through to the far side."""
    x = skin.x
    if (x[:, 2] <= 0).any():
        raise Refused("lost", "the body went behind the camera while it was fitted")
    uv = pixels(x, camera)
    corner = np.floor(uv.min(0)) - 40
    size = np.ceil((uv.max(0) + 40 - corner) * scale).astype(int)
    if size.max() > 8000:
        raise Refused("lost", "the body grew beyond all measure while it was fitted")
    at = ((uv - corner) * scale).astype(int)
    dots = np.zeros(size[::-1], np.uint8)
    dots[at[:, 1], at[:, 0]] = 1
    apart = 2 * int(np.ceil(skin.gap * camera.K[0, 0] / np.median(x[:, 2]) * scale)) + 1
    seen = cv2.morphologyEx(dots, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(apart, 3),) * 2))
    out, within = (cv2.distanceTransform(part, cv2.DIST_L2, 5) for part in (1 - seen, seen))

    front = np.flatnonzero((skin.normal * x).sum(1) < 0)
    front = front[np.argsort(-x[front, 2])]  # the nearest is written last
    point = np.full(size[::-1], -1, np.int32)
    point[at[front, 1], at[front, 0]] = front
    _, label = cv2.distanceTransformWithLabels(
        (point < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    which = np.zeros(label.max() + 1, np.int32)
    which[label[point >= 0]] = point[point >= 0]
    return Drawn(np.where(seen > 0, 0.5 - within, out - 0.5).astype(np.float32) / scale, which[label], corner, scale)


def pixels(x: np.ndarray, camera: Camera) -> np.ndarray:
    return x[:, :2] / x[:, 2:] * camera.K[[0, 1], [0, 1]] + camera.K[:2, 2]


def beside(drawn: Drawn, rim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N,) how far, in px, the places (N, 2) of the seen rim lie outside of the drawn outline, and (N, 2) which way that is.
    Those places are the middles of the last pixels inside, half a pixel within the edge."""
    smooth = cv2.GaussianBlur(drawn.away, (0, 0), 1.5 * drawn.scale)
    slope = [read(cv2.Sobel(smooth, cv2.CV_32F, *axis, ksize=3), drawn, rim) for axis in ((1, 0), (0, 1))]
    way = np.stack(slope, -1)
    return read(drawn.away, drawn, rim) + 0.5, way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)


def read(picture: np.ndarray, drawn: Drawn, at: np.ndarray) -> np.ndarray:
    """Values at places (N, 2) in px of the working grid."""
    x, y = ((at - drawn.corner) * drawn.scale - 0.5).astype(np.float32).T
    return cv2.remap(picture, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def nearest(drawn: Drawn, at: np.ndarray) -> np.ndarray:
    """(N,) the point of the skin seen nearest to each place, -1 outside of the body's outline."""
    x, y = np.floor((at - drawn.corner) * drawn.scale).astype(int).T
    height, width = drawn.point.shape
    inside = (x >= 0) & (y >= 0) & (x < width) & (y < height)
    x, y = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    return np.where(inside & (drawn.away[y, x] < 0), drawn.point[y, x], -1)


@dataclass
class Move:
    """x -> size * turn x + shift, in the camera's axes."""

    turn: np.ndarray
    size: float
    shift: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.size * x @ self.turn.T + self.shift

    def then(self, step: np.ndarray, middle: np.ndarray) -> Move:
        """After it a turn (rad) about `middle`, a way sideways, a growth about `middle` and one about the camera."""
        turn = geom.quat_to_mat(geom.rotvec_to_quat(step[:3]))
        size, far = np.exp(step[5]), np.exp(step[6])
        about = middle - size * turn @ middle + np.array([step[3], step[4], 0])
        return Move(turn @ self.turn, far * size * self.size, far * (size * turn @ self.shift + about))


def fit(body: mesh.Mesh, seen: Sight, camera: Camera, frame: int = 0, rounds: int = 60) -> Move:
    """The move that brings the body, given in the camera's axes where the model put it, to its place in the picture.

    In every round each place of the seen rim pulls at the nearest place of the body's outline, across that outline only,
    and each known depth at the surface behind its pixel; a thing that stands is pulled to the table by its lowest point.
    What lies far off, because the shape is another one there, counts less and less (Cauchy)."""
    start = skin_of(body)
    up, height = camera.T(frame)[2, :3], camera.T(frame)[2, 3]
    known = np.isfinite(seen.depth)
    focal = float(camera.K[0, 0])
    far = float(np.nanmedian(seen.depth) / np.median(start.x[:, 2])) if known.any() else 1.0
    move = Move(np.eye(3), far, np.zeros(3))
    for turn in range(rounds):
        skin = start.moved(move)
        x, normal = skin.x, skin.normal
        middle = (x.min(0) + x.max(0)) / 2
        drawn = draw(skin, camera)
        rows, wants = [], []

        def pull(
            at: np.ndarray, along: np.ndarray, want: np.ndarray, sigma: float, much: float,
            rows: list = rows, wants: list = wants, middle: np.ndarray = middle,
        ) -> None:  # fmt: skip
            """The places `at` (N, 3) should move by `want` along `along`, both in units in which the error is `sigma`."""
            arm = at - middle
            J = np.concatenate(
                [np.cross(arm, along), along[:, :2], (along * arm).sum(1)[:, None], (along * at).sum(1)[:, None]], 1
            )
            limit = max(3 * sigma, 2 * float(np.median(np.abs(want))))
            weight = np.sqrt(much / len(want) / (1 + np.square(want / limit))) / sigma
            rows.append(J * weight[:, None])
            wants.append(want * weight)

        off, way = beside(drawn, seen.rim)
        near = nearest(drawn, seen.rim - (off + 1.0)[:, None] * way)
        ok = near >= 0
        at, way = x[near[ok]], way[ok]
        across = np.stack([way[:, 0], way[:, 1], -(way * at[:, :2]).sum(1) / at[:, 2]], -1) * focal / at[:, 2:]
        pull(at, across, off[ok], RIM, 100.0)
        if known.any():
            near = nearest(drawn, seen.inner[known])
            ok = near >= 0
            at, flat = x[near[ok]], normal[near[ok]]
            slant = (flat * at).sum(1)
            straight = -slant > 0.2 * np.linalg.norm(at, axis=1)  # a surface seen edge on says little about its depth
            deeper = np.log(seen.depth[known][ok] / at[:, 2])
            pull(at[straight], (flat / slant[:, None])[straight], deeper[straight], DEEP, 30.0)
        if seen.stands:
            low = np.argsort(x @ up)[: max(len(x) // 1000, 1)]
            pull(x[low], np.tile(up, (len(low), 1)), -(x[low] @ up + height), TABLE, 1.0)
        J, want = np.concatenate(rows), np.concatenate(wants)
        H = J.T @ J
        step = np.linalg.solve(H + np.diag(1e-3 * np.diag(H) + 1e-9), J.T @ want)
        step *= min(1.0, 0.2 / max(np.abs(step[[0, 1, 2, 5, 6]]).max(), 1e-9))
        move = move.then(step, middle)
        if turn > 5 and np.abs(step).max() < 1e-4:
            break
    return move


def farther(body: mesh.Mesh, camera: Camera, sides: list[list[float]], width: float) -> float:
    """By what factor the body, given in the camera's axes, has to move away and grow so that the round part of it whose sides
    are seen at two places `sides` (px) is `width` metres wide. In the picture that changes nothing."""
    ends = (np.asarray(sides, float) - camera.K[:2, 2]) / camera.K[[0, 1], [0, 1]]
    rays = np.concatenate([ends, np.ones((2, 1))], 1)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    half = np.arccos(np.clip(rays[0] @ rays[1], -1, 1)) / 2
    middle = rays.sum(0) / rays.sum(0)[2]
    skin = skin_of(body)
    at = pixels(np.stack([middle]), camera)
    near = np.linalg.norm(pixels(skin.x, camera) - at, axis=1) < 3 + skin.gap * camera.K[0, 0] / np.median(skin.x[:, 2])
    if not near.any():
        raise Refused("no_width", "the body has nothing between the two places given in `known`")
    deep = skin.x[near, 2]
    return width / 2 / np.sin(half) / np.linalg.norm(middle) / float((deep.min() + deep.max()) / 2)


def bend(body: mesh.Mesh, seen: Sight, camera: Camera, rounds: int = 8) -> mesh.Mesh:
    """The body, given in the camera's axes, with its vertices moved sideways so that the outline lies where it is seen.

    The way is found at the outline and spread smoothly over the picture; whatever lies behind a pixel goes along, front and
    back alike, at its own depth. Where the outline is covered or outside the picture the neighbours decide."""
    from scipy.interpolate import RBFInterpolator

    x = body.vertices
    for turn in range(rounds):
        drawn = draw(skin_of(mesh.Mesh(x, body.faces)), camera, 2.0)
        off, way = beside(drawn, seen.rim)
        if np.percentile(np.abs(off), 95) < 0.3:
            break
        some = slice(turn % 3, None, 3)
        way = (way * off[:, None])[some]
        here = seen.rim[some] - way  # the place on the body's outline that belongs at the seen one
        spread = RBFInterpolator(here, way, kernel="linear", degree=0, smoothing=2.0)
        # the way is smooth: every 4 px are enough
        places, back = np.unique(np.round(pixels(x, camera) / 4), axis=0, return_inverse=True)
        side = spread(places * 4)[back.reshape(-1)] * x[:, 2:] / camera.K[[0, 1], [0, 1]]
        x = np.concatenate([x[:, :2] + side, x[:, 2:]], 1)
    return mesh.Mesh(x, body.faces)
