"""Fit bodies of known form to a picture by their outlines and creases.

    solid = box((0.015, 0.025, 0.075), radius=0.0005)      # or solid_of(assets, "purple")
    picture = Picture(photo, camera.size)                  # a photo of any resolution, or a crop of one
    placed = fit_pose(picture, camera, solid, pos, quat)   # placed.pos, .quat, .info, .coverage, .rms_px

`fit_pose` is this loop, and every part of it can be used alone:

    lines = draw(solid, camera, pos, quat)                 # samples on the lines the camera should see
    found = search(picture, lines, reach=3.0)              # where the picture has them, along each sample's normal
    rows = pose_rows(camera, lines, pos, quat)             # (N, 6) d residual / d (metres, radians), world axes
    delta, info = solve(rows, -found.offset, weights(lines, found))
    pos, quat = moved(pos, quat, delta)

Pixels are pixels of the clip's working grid `Clip.size`, whatever resolution the photo has. The residual of a sample is
(drawn line - line in the picture) along the sample's normal, so it is `-found.offset`. Pose changes and `info` follow
`Poses.info`: 3 metres and 3 radians (rotation vector) in world axes at the asset origin.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from ..contract import Assets, Camera, geom, mesh

LINE_SIGMA = 0.25  # px; how far a whole edge lies off its true place: paint, wear, shadow. See `weights`
CREASE_SIGMA = 0.5  # of a crease, in widths of its rounding
SAMPLE_SIGMA = 0.35  # px; scatter of one sample about its edge
CREASE_ANGLE = np.radians(30)  # faces that meet at a smaller angle are one smooth surface and show no crease
# Light and shadow change how bright a surface is, but hardly its hue: a shadow on a block, or its round edge turning away from
# the light, is often the strongest change near an outline. So on an outline a change of brightness alone counts little.
HUE = 0.2  # rad between the colours on both sides that count as another surface
SHADE = 0.05  # what a change of brightness alone counts
DARK = 0.02  # linear light; colours darker than this have no hue to speak of


# --- what the camera should see --------------------------------------------------------------------


@dataclass(frozen=True)
class Solid:
    """A convex polyhedron grown by a ball of `radius`, which rounds its edges. Asset frame, metres."""

    corners: np.ndarray  # (V, 3) of the inner polyhedron
    edges: np.ndarray  # (E, 2) corner numbers
    normals: np.ndarray  # (E, 2, 3) outward unit normals of the two faces that meet there
    radius: float = 0.0


def box(size: Sequence[float], radius: float = 0.0) -> Solid:
    """Full edge lengths, centred at the origin."""
    signs = np.stack(np.meshgrid([-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], indexing="ij"), -1).reshape(-1, 3)
    edges, normals = [], []
    for a in range(8):
        for b in range(a + 1, 8):
            if (signs[a] != signs[b]).sum() == 1:
                edges.append((a, b))
                normals.append([np.eye(3)[k] * signs[a, k] for k in range(3) if signs[a, k] == signs[b, k]])
    return Solid(signs * (np.asarray(size, float) / 2 - radius), np.array(edges), np.array(normals), float(radius))


def convex(points: np.ndarray) -> Solid:
    """The convex hull of `points`, with sharp edges."""
    made = mesh.hull(points)
    corners = made.vertices[made.faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    sides: dict[tuple[int, int], list[int]] = {}
    for face, (a, b, c) in enumerate(made.faces):
        for pair in ((a, b), (b, c), (c, a)):
            sides.setdefault((min(pair), max(pair)), []).append(face)
    kept = {pair: faces for pair, faces in sides.items() if normal[faces[0]] @ normal[faces[1]] < np.cos(0.01)}
    return Solid(made.vertices, np.array(list(kept)), np.array([normal[faces] for faces in kept.values()]))


def solid_of(assets: Assets, object_id: str) -> Solid:
    """The form of an asset with one box or one convex collision shape."""
    shapes = assets.get(object_id).collision
    if len(shapes) != 1 or shapes[0].kind not in ("box", "convex"):
        raise ValueError(f"{object_id}: only one box or one convex hull can be drawn, not {[s.kind for s in shapes]}")
    shape = shapes[0]
    if shape.kind == "box":
        solid = box(shape.size, shape.rounding)
    else:
        solid = convex(mesh.read_obj(assets.meshes / shape.mesh).vertices)
    R = geom.quat_to_mat(shape.quat)
    return replace(solid, corners=solid.corners @ R.T + shape.pos, normals=solid.normals @ R.T)


@dataclass
class Lines:
    """N samples on the outline and the creases of one body."""

    local: np.ndarray  # (N, 3) m, the point on the body's surface, asset frame
    outward: np.ndarray  # (N, 3) surface normal there, asset frame
    pixel: np.ndarray  # (N, 2) px, where the camera sees it
    normal: np.ndarray  # (N, 2) unit, across the line; on an outline it points away from the body
    depth: np.ndarray  # (N,) m, z-depth
    edge: (
        np.ndarray
    )  # (N,) number of the edge in `Solid.edges`; from `len(Solid.edges)` on the round corners of the outline
    crease: np.ndarray  # (N,) bool: both faces are visible; otherwise the line is part of the outline
    width: np.ndarray  # (N,) px, projected width of the rounding along a crease; 0 on an outline
    room: np.ndarray  # (N,) px, distance across the line to the nearest other line of the same body
    bend: np.ndarray  # (N,) 1/px, curvature of the line: 0 on an edge, 1 / radius on a round corner

    def __len__(self) -> int:
        return len(self.edge)

    def __getitem__(self, pick: np.ndarray) -> Lines:
        return Lines(**{k: v[pick] for k, v in vars(self).items()})


def draw(
    solid: Solid, camera: Camera, pos: np.ndarray, quat: np.ndarray, *, spacing: float = 3.0, cut: float = 2.0,
    frame: int = 0
) -> Lines:  # fmt: skip
    """Samples every `spacing` px on the visible edges of a body, without what lies outside the picture.

    A rounded edge shows its outline where the line of sight just touches the rounding; a crease is drawn at the middle
    of the rounding. Where two edges of the outline meet, it is an arc of the rounding's radius: nothing else in a picture
    tells that radius as well. The ends of an edge are left out, at least `cut` px. Other bodies: see `hidden`.
    """
    R, eye = geom.quat_to_mat(quat), camera.T(frame)[:3, 3]
    ends = solid.corners[solid.edges] @ R.T + pos  # (E, 2, 3)
    normals = solid.normals @ R.T
    facing = np.einsum("ekj,ej->ek", normals, eye - ends[:, 0]) > solid.radius
    crease = facing.all(1) & (np.einsum("ej,ej->e", normals[:, 0], normals[:, 1]) < np.cos(CREASE_ANGLE))
    shown = np.flatnonzero(crease | (facing.sum(1) == 1))
    outward = _outward(ends[shown], normals[shown], crease[shown], eye, solid.radius)  # (S, 2, 3) at both ends
    tips, z = camera.project(ends[shown] + solid.radius * outward, frame)
    ok = (z > 0).all(1)
    shown, outward, tips = shown[ok], outward[ok], tips[ok]
    length = np.linalg.norm(tips[:, 1] - tips[:, 0], axis=1)
    parts: list[Lines] = []
    for k, e in enumerate(shown):
        bare = max(0.08 * length[k], cut)  # the neighbouring edges and the round corner disturb the picture there
        count = int((length[k] - 2 * bare) / spacing)
        if count < 3:
            continue
        s = ((bare + (np.arange(count) + 0.5) / count * (length[k] - 2 * bare)) / length[k])[:, None]
        inner = ends[e, 0] + s * (ends[e, 1] - ends[e, 0])
        out = _outward(np.repeat(inner[:, None], 2, 1), np.repeat(normals[e][None], count, 0),
                       np.full(count, crease[e]), eye, solid.radius, ends[e, 1] - ends[e, 0])[:, 0]  # fmt: skip
        world = inner + solid.radius * out
        pixel, depth = camera.project(world, frame)
        along = camera.project(
            world + 1e-5 * (ends[e, 1] - ends[e, 0]) / np.linalg.norm(ends[e, 1] - ends[e, 0]), frame
        )
        t = along[0] - pixel
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        n = np.stack([t[:, 1], -t[:, 0]], -1)
        width = np.zeros(count)
        if crease[e]:
            sides = [camera.project(inner + solid.radius * normals[e, i], frame)[0] for i in (0, 1)]
            across, width = sides[1] - sides[0], np.linalg.norm(sides[1] - sides[0], axis=1)
            n *= np.where((n * (across if solid.radius else _beyond(camera, world, normals[e, 1], pixel, frame))).sum(1)
                          < 0, -1, 1)[:, None]  # fmt: skip
        else:
            n *= np.where((n * _beyond(camera, world, out, pixel, frame)).sum(1) < 0, -1, 1)[:, None]
        parts.append(Lines((world - pos) @ R, out @ R, pixel, n, depth, np.full(count, e), np.full(count, crease[e]),
                           width, np.full(count, np.inf), np.zeros(count)))  # fmt: skip
    if solid.radius:
        parts += _arcs(solid, camera, pos, R, shown, outward, crease[shown], tips, spacing, frame)
    if not parts:
        empty = {"edge": np.zeros(0, int), "crease": np.zeros(0, bool)}
        shapes = {"local": (0, 3), "outward": (0, 3), "pixel": (0, 2), "normal": (0, 2)}
        return Lines(**{k: empty.get(k, np.zeros(shapes.get(k, 0))) for k in Lines.__dataclass_fields__})
    lines = Lines(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in Lines.__dataclass_fields__})
    lines.room = np.where(lines.edge < len(solid.edges), room(lines, tips, shown), lines.room)
    inside = ((lines.pixel > 2) & (lines.pixel < np.array(camera.size) - 2)).all(1)
    return lines[inside]


def _arcs(solid, camera, pos, R, shown, outward, crease, tips, spacing, frame) -> list[Lines]:
    """The round corners of the outline: there it is the outline of a ball around the inner corner."""
    T, f, parts = camera.T(frame), camera.K[[0, 1], [0, 1]], []
    for v, corner in enumerate(solid.corners @ R.T + pos):
        meet = np.argwhere(solid.edges[shown] == v)
        ends = [outward[k, end] for k, end in meet if not crease[k]]
        if len(ends) != 2:
            continue
        view = T[:3, 3] - corner
        far = np.linalg.norm(view)
        view, lean = view / far, solid.radius / far
        first, last = (n - (n @ view) * view for n in ends)
        first, last = first / np.linalg.norm(first), last / np.linalg.norm(last)
        turn = np.arccos(np.clip(first @ last, -1, 1))
        radius = solid.radius * f[0] / (-view @ T[:3, 2] * far)  # px
        if turn < 0.1 or radius * turn < 1:
            continue
        count = int(np.clip(radius * turn / min(spacing, 1.0), 3, 12))
        s = ((np.arange(count) + 0.5) / count * turn)[:, None]
        across = last - (first @ last) * first
        out = lean * view + np.sqrt(1 - lean**2) * (np.cos(s) * first + np.sin(s) * across / np.linalg.norm(across))
        pixel, depth = camera.project(corner + solid.radius * out, frame)
        normal = (out @ T[:3, :3])[:, :2] / f  # of the line in which the plane touching the ball cuts the picture
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        arc = Lines((corner - pos + solid.radius * out) @ R, out @ R, pixel, normal, depth,
                    np.full(count, len(solid.edges) + v), np.zeros(count, bool), np.zeros(count), np.zeros(count),
                    np.full(count, 1 / radius))  # fmt: skip
        apart = np.setdiff1d(np.arange(len(shown)), meet[:, 0])
        arc.room = room(arc, tips[apart], shown[apart])
        parts.append(arc)
    return parts


def _beyond(camera: Camera, world: np.ndarray, out: np.ndarray, pixel: np.ndarray, frame: int) -> np.ndarray:
    """(N, 2) px: which way a small step along `out` goes in the picture."""
    return camera.project(world + 1e-5 * out, frame)[0] - pixel


def _outward(ends, normals, crease, eye, radius, direction=None) -> np.ndarray:
    """(S, K, 3) surface normal where the camera sees the line of a rounded edge, for K points on each of S edges."""
    middle = normals.sum(1)
    middle /= np.linalg.norm(middle, axis=1, keepdims=True)
    direction = ends[:, -1] - ends[:, 0] if direction is None else np.broadcast_to(direction, middle.shape)
    direction = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    view = eye - ends
    across = view - np.einsum("skj,sj->sk", view, direction)[..., None] * direction[:, None]
    far = np.linalg.norm(across, axis=2, keepdims=True)
    toward = across / far
    side = np.cross(np.broadcast_to(direction[:, None], toward.shape), toward)
    side *= np.where(np.einsum("skj,sj->sk", side, middle) < 0, -1, 1)[..., None]
    lean = np.clip(radius / far, 0, 1)  # the line of sight touches the rounding where normal . view = radius
    touching = lean * toward + np.sqrt(1 - lean**2) * side
    return np.where(crease[:, None, None], np.broadcast_to(middle[:, None], touching.shape), touching)


def room(lines: Lines, tips: np.ndarray, edges: np.ndarray, start: np.ndarray | None = None) -> np.ndarray:
    """(N,) px from each sample, along its normal, to the nearest of the segments `tips` (S, 2, 2) of other edges.

    `edges` (S,) numbers the segments like `lines.edge`; use -1 for segments of other bodies.
    """
    best = np.full(len(lines), np.inf) if start is None else start.copy()
    d = tips[:, 1] - tips[:, 0]
    n = lines.normal
    cross = n[:, None, 0] * d[None, :, 1] - n[:, None, 1] * d[None, :, 0]  # (N, S)
    gap = tips[None, :, 0] - lines.pixel[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        along = (gap[..., 0] * d[None, :, 1] - gap[..., 1] * d[None, :, 0]) / cross
        place = (gap[..., 0] * n[:, None, 1] - gap[..., 1] * n[:, None, 0]) / cross
    met = (np.abs(cross) > 1e-9) & (place > -0.05) & (place < 1.05) & (edges[None] != lines.edge[:, None])
    return np.minimum(best, np.where(met, np.abs(along), np.inf).min(1, initial=np.inf))


def hidden(
    lines: Lines, camera: Camera, others: Sequence[tuple[Solid, np.ndarray, np.ndarray]], *, margin: float = 3.0,
    frame: int = 0
) -> np.ndarray:  # fmt: skip
    """(N,) bool: a nearer body (solid, pos, quat) covers the sample or comes within `margin` px of it."""
    out = np.zeros(len(lines), bool)
    angle = np.arange(8) * np.pi / 4
    around = np.concatenate([[[0.0, 0.0]], margin * np.stack([np.cos(angle), np.sin(angle)], -1)])
    pixels = lines.pixel[:, None] + around
    T = camera.T(frame)
    rays = np.stack([(pixels[..., 0] - camera.K[0, 2]) / camera.K[0, 0], (pixels[..., 1] - camera.K[1, 2])
                     / camera.K[1, 1], np.ones(pixels.shape[:2])], -1) @ T[:3, :3].T  # fmt: skip
    for solid, pos, quat in others:
        R = geom.quat_to_mat(quat)
        planes = solid.normals.reshape(-1, 3)
        height = np.einsum("ij,ij->i", planes, solid.corners[solid.edges[:, 0]].repeat(2, 0)) + solid.radius
        start, way = (T[:3, 3] - pos) @ R, rays @ R
        gap, speed = height - planes @ start, way @ planes.T  # inside the plane where t * speed <= gap
        with np.errstate(divide="ignore", invalid="ignore"):
            t = gap / speed
        enter = np.where(speed < 0, t, -np.inf).max(-1)
        leave = np.where(speed > 0, t, np.inf).min(-1)
        out |= ((enter < leave) & (enter < lines.depth[:, None] - 1e-4) & (enter > 0)).any(1)
    return out


# --- what the picture shows ------------------------------------------------------------------------


class Picture:
    """A photo in linear light, addressed with pixels of the clip's working grid."""

    def __init__(
        self, image: np.ndarray, size: tuple[int, int], corner: tuple[float, float] = (0.0, 0.0),
        scale: float | None = None, blur: float = 1.0
    ) -> None:  # fmt: skip
        """`image` (H, W, 3) uint8 as shown, or float in linear light. A crop needs `corner`, its top left on the working
        grid, and `scale`, photo pixels per working pixel. `blur`: gaussian sigma in photo pixels."""
        if image.dtype == np.uint8:
            image = geom.srgb_to_linear(np.arange(256) / 255)[image]
        self.image = cv2.GaussianBlur(image, (0, 0), blur) if blur else image
        self.scale = image.shape[1] / size[0] if scale is None else scale
        self.spread = np.hypot(blur, 0.3) / self.scale  # working px: sigma of the blur, with that of the photo's pixels
        self.corner = np.asarray(corner, float)

    def at(self, pixels: np.ndarray) -> np.ndarray:
        """(..., 2) working pixels -> (..., 3) linear light; NaN outside the photo."""
        q = ((pixels - self.corner) * self.scale - 0.5).astype(np.float32).reshape(-1, 2)
        count, wide = len(q), 4096  # OpenCV takes no picture wider or higher than 32,766
        flat = np.resize(q, (-(-count // wide) * wide, 2)).reshape(-1, wide, 2) if count else q.reshape(0, wide, 2)
        nan = (np.nan,) * 3
        out = cv2.remap(self.image, flat[..., 0], flat[..., 1], cv2.INTER_LINEAR, None, cv2.BORDER_CONSTANT, nan)
        out = out.reshape(-1, 3)[:count]
        return out.reshape(*pixels.shape[:-1], 3)


@dataclass
class Found:
    """The line in the picture that belongs to each sample."""

    offset: np.ndarray  # (N,) px along the sample's normal, from the drawn line to the one in the picture; NaN: none
    confidence: np.ndarray  # (N,) 0..1: how far the best place beats the second best; 0 where nothing was found
    change: np.ndarray  # (N, 3) linear light per px across the line, along the normal
    doubt: np.ndarray | float = (
        0.0  # (N,) px: how far a line may be off that has a rival, or changes in brightness only
    )

    @property
    def ok(self) -> np.ndarray:
        return np.isfinite(self.offset)


def search(
    picture: Picture, lines: Lines, reach: float, *, smear: float | np.ndarray = 0.0, least: float = 0.004,
    beside: float = 1.0
) -> Found:  # fmt: skip
    """The strongest change of colour within `reach` px on both sides of each sample; on an outline one that changes the
    hue comes first, see `HUE`.

    First every edge learns which change of colour it makes, from all its samples; then each sample looks for that
    change. Blur moves a curved line towards the centre of its curvature; that much is added again. `smear` (px across the
    line) is the motion blur to expect: the place found is its middle. `least`: a change below this many units of linear
    light per px is no line. `beside`: so many px to both sides of a line the hues are compared. Next to black that has to be
    beyond the blur: a colour that fades into it keeps its hue until it is nearly dark, and the line would be found outside.
    """
    n, step = len(lines), 0.5 / picture.scale
    if not n:
        return Found(np.zeros(0), np.zeros(0), np.zeros((0, 3)))
    smear = np.broadcast_to(np.maximum(smear, 2 * step), n)
    beside = np.maximum(beside, smear / 2)  # px from the line, where the colours of both sides are pure
    far = reach + beside.max() + 2 * step
    o = np.arange(-np.ceil(far / step), np.ceil(far / step) + 1) * step
    profile = picture.at(lines.pixel[:, None] + o[None, :, None] * lines.normal[:, None]).astype(np.float64)
    profile = _along_edges(profile, lines)
    inside = np.abs(o) <= reach + step
    slope = (_shifted(profile, smear / 2 / step) - _shifted(profile, -smear / 2 / step)) / smear[:, None, None]
    slope = np.nan_to_num(slope[:, inside])
    hue = _hue_change(_shifted(profile, -beside / step)[:, inside], _shifted(profile, beside / step)[:, inside])
    counts = np.where(lines.crease[:, None], 1.0, SHADE + (1 - SHADE) * np.minimum(1, hue / HUE))
    o = o[inside]
    window = np.exp(-0.5 * (o / (0.6 * reach)) ** 2)
    row = np.arange(n)
    first = np.argmax(np.linalg.norm(slope, axis=2) * counts * window, 1)
    edges, which = np.unique(lines.edge, return_inverse=True)
    usual = np.stack([_usual(slope[row, first][which == k]) for k in range(len(edges))])
    signed = np.einsum("nkc,nc->nk", slope, usual[which]) * counts
    k = np.argmax(signed * window, 1)
    for _ in range(3):  # the window pulls towards the drawn line: climb to the peak itself
        around = signed[row[:, None], np.clip(k[:, None] + [-1, 0, 1], 0, len(o) - 1)]
        k = np.clip(k + np.argmax(around, 1) - 1, 0, len(o) - 1)
    peak = signed[row, k]
    rim = (k == 0) | (k == len(o) - 1)
    a, b = signed[row, np.maximum(k - 1, 0)], signed[row, np.minimum(k + 1, len(o) - 1)]
    bend = a - 2 * peak + b
    offset = o[k] + step * np.clip(np.where(bend < 0, 0.5 * (a - b) / np.where(bend < 0, bend, 1), 0), -1, 1)
    near = np.abs(o[None] - o[k][:, None]) < np.maximum(1.0, 1.5 * smear)[:, None]
    rival = np.where(near, 0, np.abs(signed) * window).max(1, initial=0)
    confidence = np.clip(1 - rival / np.maximum(peak, 1e-9), 0, 1)
    found = slope[row, k]
    change = peak / counts[row, k]
    same = change > 0.7 * np.linalg.norm(found, axis=1)
    ok = ~rim & (change > least) & same & (confidence > 0.15) & (np.abs(offset) <= reach)
    curl = lines.bend * picture.spread
    offset = offset + curl * picture.spread / 2 / (1 + 6 * curl**2)  # less where the blur is as wide as the corner
    # Both limits and factors: at the true scenes of synthetic clips, how far lines were off against these two signs.
    doubt = np.hypot(2.0 * np.maximum(0, 0.7 - confidence),
                     1.2 * np.maximum(0, 1 - hue[row, k] / (0.75 * HUE)) * ~lines.crease)  # fmt: skip
    return Found(np.where(ok, offset, np.nan), np.where(ok, confidence, 0.0), found, doubt)


def _hue_change(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """rad between two colours (..., 3) in linear light; two dark ones are alike."""
    a, b = (np.nan_to_num(c).clip(0) + DARK for c in (a, b))
    return np.linalg.norm(
        a / np.linalg.norm(a, axis=-1, keepdims=True) - b / np.linalg.norm(b, axis=-1, keepdims=True), axis=-1
    )


def _shifted(profile: np.ndarray, by: np.ndarray) -> np.ndarray:
    """Each row of (N, K, 3) read `by[n]` places further on, linear in between."""
    n, count = profile.shape[:2]
    place = np.clip(np.arange(count)[None] + by[:, None], 0, count - 1)
    low = np.minimum(place.astype(int), count - 2)
    part = (place - low)[..., None]
    row = np.arange(n)[:, None]
    return profile[row, low] * (1 - part) + profile[row, low + 1] * part


def _along_edges(slope: np.ndarray, lines: Lines, sigma: float = 1.5) -> np.ndarray:
    """Mean over the neighbours on the same edge: a line is straight over a few samples, the noise is not."""
    total, weight = slope.copy(), np.ones((len(slope), 1, 1))
    for d in range(1, 4):
        w = np.exp(-0.5 * (d / sigma) ** 2) * (lines.edge[d:] == lines.edge[:-d])[:, None, None]
        total[d:] += w * slope[:-d]
        total[:-d] += w * slope[d:]
        weight[d:] += w
        weight[:-d] += w
    return total / weight


def _usual(changes: np.ndarray) -> np.ndarray:
    """Unit vector: the change of colour most samples of an edge agree on."""
    size = np.linalg.norm(changes, axis=1, keepdims=True)
    unit = changes / np.maximum(size, 1e-12)
    votes = (unit @ unit.T > 0.8) @ size[:, 0]
    best = unit[np.argmax(votes)]
    near = unit @ best > 0.8
    mean = (changes * near[:, None]).sum(0)
    return mean / max(np.linalg.norm(mean), 1e-12)


# --- from lines to a pose --------------------------------------------------------------------------


def slopes(camera: Camera, world: np.ndarray, normal: np.ndarray, *, frame: int = 0) -> np.ndarray:
    """(N, 3) px/m: how the place of a point along its picture normal changes when the point moves in the world."""
    T = camera.T(frame)
    cam = geom.transform(geom.invert(T), world)
    x, y, z = np.moveaxis(cam, -1, 0)
    xy = cam[:, :2] / z[:, None]
    lens = np.broadcast_to(np.eye(2), (len(world), 2, 2))
    if np.any(camera.dist):
        h = 1e-5
        lens = np.stack([(geom.distort(xy + d, camera.dist) - geom.distort(xy - d, camera.dist)) / (2 * h)
                         for d in h * np.eye(2)], -1)  # fmt: skip
    g = np.einsum("ni,ij,njk->nk", normal, camera.K[:2, :2], lens)  # px per unit of x/z, y/z
    in_cam = np.stack([g[:, 0] / z, g[:, 1] / z, -(g[:, 0] * x + g[:, 1] * y) / z**2], -1)
    return in_cam @ T[:3, :3].T


def pose_rows(camera: Camera, lines: Lines, pos: np.ndarray, quat: np.ndarray, *, frame: int = 0) -> np.ndarray:
    """(N, 6) d residual / d pose. `pos` (3,) and `quat` (4,), or one pose per sample (N, 3), (N, 4)."""
    arm = np.einsum("...ij,...j->...i", geom.quat_to_mat(quat), lines.local)
    g = slopes(camera, arm + pos, lines.normal, frame=frame)
    return np.concatenate([g, np.cross(arm, g)], 1)


def weights(lines: Lines, found: Found, *, line_sigma: float = LINE_SIGMA, clamp: float = 1.5) -> np.ndarray:
    """(N,) 1/px^2; 0 where nothing was found.

    Samples of one edge are wrong together, so however many there are, an edge counts like two measurements of
    `line_sigma`: one for its place, one for its direction. A crease is far less certain than an outline: the light decides
    where in the width of its rounding the colour changes most. So is a line that `search` doubts. Samples far from the
    rest of the fit (Huber, at `clamp` px) count less.
    """
    sigma = np.sqrt(line_sigma**2 + (CREASE_SIGMA * lines.width) ** 2 + np.square(found.doubt))
    offset = np.nan_to_num(found.offset)
    fair = found.ok * np.minimum(1, clamp / np.maximum(np.abs(offset), 1e-9)) * np.sqrt(found.confidence)
    count = np.bincount(lines.edge, fair, lines.edge.max(initial=0) + 1)[lines.edge]
    return fair / (SAMPLE_SIGMA**2 + sigma**2 * count / 2)


def solve(
    rows: np.ndarray, residual: np.ndarray, weight: np.ndarray, *, prior: tuple[np.ndarray, np.ndarray] | None = None,
    damping: float = 1e-3
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """One Levenberg-Marquardt step. Returns the change of the unknowns and `info`, the information of the picture alone.

    `prior` = (information matrix, gap from the present value to the expected one).
    """
    ok = weight > 0
    J, w = rows[ok], weight[ok, None]
    info = J.T @ (J * w)
    H, g = info.copy(), -(J * w).T @ residual[ok]
    if prior is not None:
        H, g = H + prior[0], g + prior[0] @ prior[1]
    size = np.sqrt(np.maximum(np.diag(H), 1e-12))
    H = H / size / size[:, None] + damping * np.eye(len(H))
    return np.linalg.lstsq(H, g / size, rcond=1e-12)[0] / size, info


def moved(pos: np.ndarray, quat: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A pose after a change of 3 metres and 3 radians in world axes at the asset origin."""
    quat = geom.quat_mul(geom.rotvec_to_quat(delta[3:]), quat)
    return np.asarray(pos) + delta[:3], quat / np.linalg.norm(quat)


@dataclass
class Placed:
    pos: np.ndarray  # (3,)
    quat: np.ndarray  # (4,)
    info: np.ndarray  # (6, 6) what the picture says, as `Poses.info`; without `prior`
    coverage: float  # share of the visible samples that found their line; below 0.9 the pose is not to be trusted
    rms_px: float  # over the found samples
    lines: Lines = field(repr=False)  # as drawn at the final pose, visible samples only
    found: Found = field(repr=False)


def fit_pose(
    picture: Picture, camera: Camera, solid: Solid, pos: np.ndarray, quat: np.ndarray, *,
    reach: Sequence[float] = (8.0, 4.0, 2.0, 2.0), steps: int = 3, others: Sequence[tuple] = (),
    free: np.ndarray | None = None, prior: tuple | Callable | None = None, frame: int = 0
) -> Placed:  # fmt: skip
    """Refine a pose that is right within about `reach[0]` px.

    `others`: bodies (solid, pos, quat) that may stand in front. `free` (6, M): the directions in which the pose may
    change, e.g. x, y and yaw for a block that stands on the table; None: all six. `prior`: (info, pos, quat) that pulls
    the pose, e.g. the motion so far, or a function of the present pos and quat that gives (info, info @ (wanted change)),
    e.g. the table below; it is not part of the returned `info`.
    """
    free = np.eye(6) if free is None else free

    def look(distance: float) -> tuple[Lines, Found, np.ndarray]:
        lines = draw(solid, camera, pos, quat, frame=frame)
        lines = lines[~hidden(lines, camera, others, frame=frame) & (lines.room > 1.5 * distance)]
        found = search(picture, lines, distance)
        return lines, found, pose_rows(camera, lines, pos, quat, frame=frame)

    for distance in reach:
        for _ in range(steps):
            lines, found, rows = look(distance)
            if found.ok.sum() < 6:
                break
            pull = None
            if prior is not None:
                if callable(prior):
                    known, toward = prior(pos, quat)
                else:
                    known, turn = prior[0], geom.quat_to_rotvec(geom.quat_mul(prior[2], geom.quat_conj(quat)))
                    toward = known @ np.r_[prior[1] - pos, turn]
                H = free.T @ known @ free
                pull = (H, np.linalg.lstsq(H, free.T @ toward, rcond=None)[0])
            delta, _ = solve(rows @ free, -found.offset, weights(lines, found), prior=pull)
            pos, quat = moved(pos, quat, free @ delta)
    lines, found, rows = look(reach[-1])
    weight = weights(lines, found)
    info = rows.T @ (rows * weight[:, None])
    rms = float(np.sqrt(np.mean(found.offset[found.ok] ** 2))) if found.ok.any() else np.inf
    return Placed(np.asarray(pos), quat, info, float(found.ok.mean()) if len(lines) else 0.0, rms, lines, found)
