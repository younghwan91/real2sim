"""What the things that move are painted with, read off the clip.

A soft thing carries the picture of one frame in which everything lies still. What a place of its cloth shows there is

    picture = paint x light + own

`light` is what our lamps send there, `own` is light that the place keeps wherever it goes. The paint stays close to that of plain
cloth, however dark or bright the picture is. A picture divided by our light alone is a paint only where our light is right: a fold
that the mesh does not have, or a shadow that ends a little too early, would be painted on, and it shows as torn patches as soon as
the light changes. As `own` it stays what it was in the film, and the frame itself comes out as it was filmed.

Cloth that the frame does not show gets paint without a pattern: the colour of what lies next to it, in the end that of plain cloth.
A rigid thing is photographed where it is seen best, and the photograph divided by our light; only what stands out of its noise is kept
as a pattern, because coats of rubber and paint have none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..contract import Appearance, Assets, Camera, Clip, Masks, Material, Poses, Refused, geom
from . import parts as meshes

WHITE = 0.8  # paint of the cloth on which our light is measured
TOP = 1.45  # times plain cloth: brighter than that no place is painted
DIM = 0.4  # share of the light around, below which the light on a place counts as badly known
EDGE = (2.0, 6.0)  # px inside the outline over which the picture comes in
SLANT = (0.10, 0.22)  # cosine between the cloth and the way to the camera over which it comes in
BORDER = (14.0, 38.0)  # px from the border of the picture over which it comes in, on a thing that the border cuts
PLAIN = 0.03  # m from the last seen place within which cloth beyond the crest becomes plain
FINE = 2  # texels, and pixels of the photograph, per pixel of the clip's grid
CORD = 0.05  # share of a thing's pixels below which a group of its mesh, like a piping, gets one colour
GRAIN = 0.012  # unevenness of cloth nobody saw; without any it looks like plastic
LARGEST = 4096  # texels
BLOCK = 1 << 19  # texels that are worked on at a time
CODEC = (1.5, 3.0)  # display levels of detail on a dark coat over which it counts as a pattern
COAT = 5.0  # px, sigma of the even part of a coat
RIM = (
    2.0,
    6.0,
)  # px inside the outline over which a photograph of a rigid thing comes in: at the rim the wall shines through
SQUARE = (0.2, 0.45)  # cosine between its surface and the way to the camera, likewise
CLOTH = {"roughness": 0.85, "ior": 1.2}


# --- a thing in a picture ------------------------------------------------------------------------------


@dataclass
class Sight:
    """One group of a thing's mesh where it was filmed."""

    part: meshes.Part
    vertices: np.ndarray  # (V, 3) m, world
    normals: np.ndarray  # (V, 3)
    pixels: np.ndarray  # (V, 2)
    depth: np.ndarray  # (V,) m
    slant: np.ndarray  # (V,) cosine between the normal and the way to the camera


def sight(camera: Camera, part: meshes.Part, vertices: np.ndarray) -> Sight:
    faces = part.faces
    big = np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]])
    normals = np.stack([np.bincount(faces.ravel(), np.repeat(x, 3), len(vertices)) for x in big.T], -1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    way = camera.T()[:3, 3] - vertices
    slant = np.einsum("ij,ij->i", normals, way) / np.linalg.norm(way, axis=1)
    return Sight(part, vertices, normals, *camera.project(vertices), slant)


def seen_faces(sights: Sequence[Sight], size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(H, W) which of the sights each pixel shows, -1 for none; (H, W) how squarely; (H, W) m, how far away. Nearer faces are
    drawn over farther ones, which is right up to the size of a face."""
    owner = np.full(size[::-1], -1, np.int32)
    square, far = np.zeros(size[::-1], np.float32), np.full(size[::-1], np.inf, np.float32)
    corners, away, slants, whose = [], [], [], []
    for n, s in enumerate(sights):
        f = s.part.faces
        front = (s.slant[f].max(1) > 0) & (s.depth[f].min(1) > 0.01)
        corners.append(s.pixels[f[front]])
        away.append(s.depth[f[front]].mean(1))
        slants.append(s.slant[f[front]].mean(1))
        whose.append(np.full(front.sum(), n))
    corners, away, slants, whose = (np.concatenate(x) for x in (corners, away, slants, whose))
    fixed = np.round(np.clip(corners, -4000, 8000) * 16 - 8).astype(np.int32)
    for i in np.argsort(-away):
        cv2.fillConvexPoly(owner, fixed[i], int(whose[i]), shift=4)
        cv2.fillConvexPoly(square, fixed[i], float(max(slants[i], 0)), shift=4)
        cv2.fillConvexPoly(far, fixed[i], float(away[i]), shift=4)
    return owner, square, far


def at(picture: np.ndarray, pixels: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """The picture at places (N, 2) in px of the clip's grid; `scale`: how much finer the picture is. Beyond its border the border
    goes on."""
    place = (np.asarray(pixels, np.float32) * scale - 0.5).astype(np.float32)
    rows = [
        cv2.remap(picture, q[None, :, 0], q[None, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        for q in np.array_split(place, len(place) // 30000 + 1)
    ]
    return np.concatenate(rows)


def around(picture: np.ndarray, known: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian mean over the known pixels alone."""
    weight = np.maximum(cv2.GaussianBlur(known.astype(np.float32), (0, 0), sigma), 1e-4)
    weight = weight[..., None] if picture.ndim == 3 else weight
    held = np.where(known[..., None] if picture.ndim == 3 else known, picture, 0).astype(np.float32)
    return cv2.GaussianBlur(held, (0, 0), sigma) / weight


def ramp(x: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    share = np.clip((x - limits[0]) / (limits[1] - limits[0]), 0, 1)
    return share * share * (3 - 2 * share)


# --- paint, and light of its own -----------------------------------------------------------------------


def parted(
    picture: np.ndarray, light: np.ndarray, trusted: np.ndarray, plain: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Paint and own light with paint x light + own = picture. `light` (..., 3): on a surface of paint 1; `trusted`: the same, where
    it is badly known raised to what is likely; `plain` (3,): the paint of plain cloth."""
    paint = picture / np.maximum(trusted, 1e-4)
    paint = paint / (1 + (paint / (TOP * plain)) ** 6) ** (1 / 6)
    paint = np.minimum(paint, picture / np.maximum(light, 1e-4))
    return paint, np.maximum(picture - paint * light, 0)


def likely(light: np.ndarray, known: np.ndarray) -> np.ndarray:
    """(H, W, 3) the light, nowhere much darker than what is common around: a darker place is one that we do not know well."""
    common = around(light.mean(-1), known, 25)[..., None]
    return (np.maximum(around(light, known, 1.2), 0) ** 4 + (DIM * common) ** 4) ** 0.25


# --- cloth that the frame does not show ----------------------------------------------------------------


def carried_on(s: Sight, known: np.ndarray, values: np.ndarray, pull: float, towards: np.ndarray) -> np.ndarray:
    """(V, C) the known values, going on smoothly over the rest of the mesh; `pull` draws what is far from them to `towards`."""
    faces, V = s.part.faces, s.vertices
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    near = 1 / np.maximum(np.linalg.norm(V[pairs[:, 0]] - V[pairs[:, 1]], axis=1), 1e-4) ** 2
    links = coo_matrix((near, pairs.T), (len(V), len(V))).tocsr()
    total = np.asarray(links.sum(1)).ravel()
    free = ~known
    out = np.array(values, float)
    if not free.any():
        return out
    pull = pull * np.median(total)
    inner = (diags(total) - links)[free][:, free] + pull * diags(np.ones(free.sum()))
    given = links[free][:, known] @ out[known] + pull * np.asarray(towards)
    out[free] = splu(inner.tocsc()).solve(np.asarray(given))
    return out


def unseen(
    s: Sight, picture: np.ndarray, known: np.ndarray, inside: np.ndarray, plain: np.ndarray, own: bool
) -> np.ndarray:
    """(V, 3) the paint of every vertex, or its own light: what the picture shows there without its detail, carried on where it
    shows nothing. Beyond the crest that is soon the paint of plain cloth; below the outline and beside the picture the colour next to
    it goes on, because that is what comes into view first."""
    height, width = known.shape
    broad, support = around(picture, known, 6), cv2.GaussianBlur(known.astype(np.float32), (0, 0), 6)
    p = s.pixels
    in_picture = ((p > BORDER[0] - 2) & (p < [width - BORDER[0] + 2, height - BORDER[0] + 2])).all(1)
    seen = (s.slant > SLANT[1]) & (at(inside, p) > EDGE[1] + 1) & in_picture & (at(support, p) > 0.4)
    if seen.sum() < 50:
        raise Refused("thing_not_seen", "the still frame shows too little of the cloth to paint it")
    none = np.zeros(3)
    out = carried_on(s, seen, np.where(seen[:, None], at(broad, p), 0), 2e-3 if own else 2e-5, none if own else plain)
    if not own:
        way = cKDTree(s.vertices[seen]).query(s.vertices)[0]
        turned_down = (s.normals[:, 2] < 0.1) | ~in_picture
        dark = np.clip(out.mean(1) / plain.mean(), 0.35, 1.25)[:, None] * plain
        share = np.where(turned_down | seen, 0, 1 - np.exp(-way / PLAIN))[:, None]
        out = out * (1 - share) + dark * share
    middle = np.mean(BORDER) - 6  # beside the picture the last column that is seen well goes on, row by row
    edge = np.clip(p, middle, [width - middle, height - middle])
    beside = np.abs(p - edge).max(1)
    holds = (s.slant > -0.3) & (at(support, edge) > 0.4)
    share = (ramp(BORDER[1] + 6 - np.minimum(p, [width, height] - p).min(1), (0, 24)) * holds * (beside < 80))[:, None]
    return out * (1 - share) + at(around(picture, known, 2), edge) * share


# --- textures --------------------------------------------------------------------------------------------


@dataclass
class Texels:
    """The part of a texture that the charts of a mesh cover."""

    size: int
    which: np.ndarray  # (K,) number of the texel, row by row
    corners: np.ndarray  # (K, 3) vertices of the face on which it lies
    shares: np.ndarray  # (K, 3)

    def of(self, values: np.ndarray) -> np.ndarray:
        """(K, C) a value of the vertices (V, C) at every texel."""
        values, out = np.asarray(values, np.float32), np.empty((len(self.which), values.shape[1]), np.float32)
        for k in range(0, len(out), BLOCK):
            here = np.s_[k : k + BLOCK]
            out[here] = np.einsum("ki,kic->kc", self.shares[here], values[self.corners[here]])
        return out

    def picture(self, values: np.ndarray) -> np.ndarray:
        """(size, size, C) from (K, C); a few texels beyond the charts take what is next to them, so that no gap shows."""
        out = np.zeros((self.size**2, values.shape[1]), np.float32)
        out[self.which] = values
        covered = np.zeros(self.size**2, bool)
        covered[self.which] = True
        out, covered = out.reshape(self.size, self.size, -1), covered.reshape(self.size, self.size)
        spread = around(out, covered, 3)
        near = cv2.GaussianBlur(covered.astype(np.float32), (0, 0), 3) > 1e-3
        return np.where(covered[..., None], out, np.where(near[..., None], spread, values.mean(0)))


def texels(part: meshes.Part, size: int) -> Texels:
    places = np.stack([part.uv[..., 0], 1 - part.uv[..., 1]], -1) * size - 0.5  # (F, 3, 2) column, row
    numbers = np.zeros((size, size), np.int32)
    for n, corner in enumerate(np.round(places * 16).astype(np.int32), 1):
        cv2.fillConvexPoly(numbers, corner, n, shift=4)
    which = np.flatnonzero(numbers)
    face = numbers.ravel()[which] - 1
    first, one, two = (places[face, k].astype(np.float32) for k in range(3))
    one, two = one - first, two - first
    off = np.stack([which % size, which // size], -1).astype(np.float32) - first
    area = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
    area = np.where(np.abs(area) < 1e-9, 1e-9, area)
    b, c = (
        (off[:, 0] * two[:, 1] - off[:, 1] * two[:, 0]) / area,
        (one[:, 0] * off[:, 1] - one[:, 1] * off[:, 0]) / area,
    )
    shares = np.clip(np.stack([1 - b - c, b, c], -1), 0, 1)
    shares = (shares / shares.sum(1, keepdims=True)).astype(np.float32)
    return Texels(size, which, part.faces[face].astype(np.int32), shares)


def fitting(s: Sight) -> int:
    """How large a texture has to be to hold FINE texels per pixel where the thing is seen."""
    f = s.part.faces
    front = s.slant[f].min(1) > 0.3
    if s.part.uv is None or not front.any():
        raise Refused("no_charts", "a thing that is painted needs texture coordinates and a side that the camera sees")

    def area(p: np.ndarray) -> np.ndarray:
        one, two = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        return np.abs(one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0])

    ratio = area(s.pixels[f[front]]).sum() / max(area(s.part.uv[front]).sum(), 1e-12)
    return int(np.clip(64 * np.ceil(FINE * np.sqrt(ratio) / 64), 256, LARGEST))


# --- a soft thing ----------------------------------------------------------------------------------------


@dataclass
class Photo:
    """A frame of the clip in the scene's light, freed of the exposure of its moment."""

    frame: int
    picture: np.ndarray  # (H, W, 3)
    fine: np.ndarray  # (FINE H, FINE W, 3), or as large as the file has it


def photo(clip: Clip, look: Appearance, frame: int) -> Photo:
    width, height = clip.size
    gain = np.asarray(look.camera.gain_t[frame] if look.camera.gain_t else [1.0] * 3, np.float32)
    read = lambda size: look.camera.to_linear(clip.read(frame, frame + 1, size=size)[0] / np.float32(255)) / gain
    return Photo(frame, *(np.asarray(read((width * k, height * k)), np.float32) for k in (1, FINE)))


@dataclass
class Skin:
    """The textures of one group of a soft thing, still to be compared with the film."""

    texels: Texels
    paint: np.ndarray  # (S, S, 3) linear
    own: np.ndarray  # (S, S, 3)
    trust: np.ndarray  # (H, W) share of the picture in what a place shows
    pixels: np.ndarray  # (K, 2) where the frame shows each texel

    def corrected(self, off: np.ndarray, drawn: np.ndarray) -> Skin:
        """`off` (H, W, 3): film minus drawing. Light that is missing becomes light of its own; what is too much is taken from that
        first, and then from the paint."""
        flat = self.own.reshape(-1, 3)[self.texels.which] + at(off * self.trust[..., None], self.pixels)
        less = np.minimum(flat, 0) / np.maximum(at(drawn, self.pixels), 2e-3)
        paint = self.paint.reshape(-1, 3)[self.texels.which] * (1 + np.clip(less, -0.7, 0))
        return replace(self, paint=self.texels.picture(paint), own=self.texels.picture(np.maximum(flat, 0)))


def cloth(
    camera: Camera, s: Sight, shot: Photo, light: np.ndarray, mask: np.ndarray, shown: np.ndarray, square: np.ndarray, seed: int,
) -> tuple[Skin, np.ndarray]:  # fmt: skip
    """The skin of the main group of a soft thing, and the paint of plain cloth. `light` (H, W, 3): what our lamps send there, on paint
    1; `mask`: the pixels that show the thing in the film; `shown`, `square`: those that show this group in our drawing, and how
    squarely."""
    height, width = mask.shape
    inside = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    rows, columns = np.mgrid[:height, :width] + 0.5
    border = np.minimum.reduce([columns, width - columns, rows, height - rows])
    known = (inside > EDGE[0] + 1) & shown & (border > EDGE[0])
    sure = known & (inside > EDGE[1])
    if sure.sum() < 200:
        raise Refused("thing_not_seen", "the still frame shows too little of the cloth to paint it")
    plain = np.median(shot.picture[sure] / np.maximum(light[sure], 1e-4), axis=0)
    trusted = likely(light, known)
    paint, own = parted(shot.picture, light, trusted, plain)
    trust = ramp(cv2.GaussianBlur(np.where(shown, square, 0).astype(np.float32), (0, 0), 2), SLANT) * ramp(inside, EDGE)
    gone = cv2.GaussianBlur((~shown & mask).astype(np.float32), (0, 0), 1)  # another group of the mesh, as the piping
    trust = (
        cv2.GaussianBlur(trust.astype(np.float32), (0, 0), 1.5) * ramp(border, BORDER) * np.clip(1 - 1.6 * gone, 0, 1)
    )
    trust = trust.astype(np.float32)

    where = texels(s.part, fitting(s))
    pixels = where.of(s.pixels)
    side = where.of(np.maximum(s.slant, 0)[:, None])[:, 0]
    # A chart holds both sides of a thing: only what faces the camera lies where the picture shows it.
    share = (at(trust, pixels) * ramp(side, (0.02, 0.1)))[:, None]
    ends = (pixels > 0) & (pixels < [width, height])
    share = np.where(ends.all(1)[:, None], share, 0)
    fine = at(shot.fine, pixels, shot.fine.shape[1] / width)
    detail = parted(fine, at(light, pixels), at(trusted, pixels), plain)
    plainly = [where.of(unseen(s, x, known, inside, plain, own=n == 1)) for n, x in enumerate((paint, own))]
    noise = cv2.GaussianBlur(
        np.random.default_rng(seed).standard_normal((where.size,) * 2).astype(np.float32), (0, 0), 2
    )
    plainly[0] = plainly[0] * (1 + GRAIN * noise / noise.std()).ravel()[where.which, None]
    made = [where.picture(share * a + (1 - share) * np.maximum(b, 0)) for a, b in zip(detail, plainly)]
    return Skin(where, *made, trust, pixels), plain


# --- a rigid thing -----------------------------------------------------------------------------------------


def best_of(photographs: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """(K, 3) paint from (paint (K, 3), trust (K,), how squarely it is seen (K,)) of every photograph: nearly that of the best one, because
    a mean of two would show every scratch twice. And (K,) how far it can be trusted."""
    weight = np.stack([(trust * square).astype(float) for _, trust, square in photographs]) ** 8
    found = np.einsum("nk,nkc->kc", weight, np.stack([paint for paint, *_ in photographs]))
    trust = np.max([trust for _, trust, _ in photographs], axis=0)
    return found / np.maximum(weight.sum(0), 1e-30)[:, None], np.where(weight.sum(0) > 1e-30, trust, 0)


def evened(paint: np.ndarray, covered: np.ndarray, level: np.ndarray, wide: float) -> np.ndarray:
    """(S, S, 3) the even part of a coat, and of its detail only what no codec makes of an even one, such as a print or the scars of
    steel. `level` (S, S): by how much the paint changes with one display level of the film."""
    even = around(paint, covered, wide)
    detail = np.where(covered[..., None], paint - even, 0)
    strong = np.abs(around(detail, covered, max(wide / 8, 1))).max(-1) / np.maximum(level, 1e-6)
    return even + detail * ramp(cv2.GaussianBlur(strong.astype(np.float32), (0, 0), wide / 8), CODEC)[..., None]


# --- all things ---------------------------------------------------------------------------------------------


@dataclass
class Resting:
    """The things as the clip shows them while nothing touches the soft ones: those in the shape of the assets, the others at their
    measured poses."""

    assets: Assets
    poses: Poses
    still: float  # s, a moment at which the places of the soft things are known

    def at(self, object_id: str, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.poses.at(object_id, t)

    def surface(self, assets: Assets, object_id: str, t: np.ndarray) -> np.ndarray:
        pos, quat = self.poses.at(object_id, self.still)
        placed = assets.drawn(object_id, assets.outside(object_id)[0]) @ geom.quat_to_mat(quat).T + pos
        return np.broadcast_to(placed, (*np.shape(t), *placed.shape)).copy()

    def vertices(self, object_id: str, t: float) -> np.ndarray:
        if self.assets.get(object_id).soft:
            return self.surface(self.assets, object_id, np.asarray(t))
        pos, quat = self.poses.at(object_id, t)
        whole = meshes.read(self.assets.visual_path(object_id))
        count = 1 + max(int(p.lines.max()) for p in whole.values())
        out = np.full((count, 3), np.nan)
        for p in whole.values():
            out[p.lines] = p.vertices @ geom.quat_to_mat(quat).T + pos
        return out


def sights(motion: Resting, camera: Camera, object_id: str, t: float) -> dict[str, Sight]:
    """{group of the mesh: how the camera sees it at that time}."""
    placed = motion.vertices(object_id, t)
    return {n: sight(camera, p, placed[p.lines]) for n, p in meshes.read(motion.assets.visual_path(object_id)).items()}


def spread_out(light: np.ndarray, known: np.ndarray) -> np.ndarray:
    """The light, going on beyond the places where it is known."""
    out = np.where(known[..., None], light, 0).astype(np.float32)
    done = known.copy()
    for sigma in (3, 12, 50):
        reach = cv2.GaussianBlur(known.astype(np.float32), (0, 0), sigma) > 0.02
        out = np.where(done[..., None], out, around(light, known, sigma))
        done |= reach
    return out


def name_of(object_id: str, group: str) -> str:
    return f"{object_id}/{group}" if group else object_id


def store(folder: Path, name: str, picture: np.ndarray) -> str:
    shown = np.empty(picture.shape, np.uint8)
    for k in range(0, len(shown), 256):  # in bands, because a whole one is a third of a gigabyte in floating point
        shown[k : k + 256] = np.round(255 * np.clip(geom.linear_to_srgb(picture[k : k + 256]), 0, 1))
    cv2.imwrite(str(folder / name), shown[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return name


def with_white(look: Appearance, names: Sequence[str]) -> Appearance:
    """The look with a white, matte coat on these groups."""
    white = {n: Material([WHITE] * 3, roughness=0.85, ior=1.0) for n in names}
    painted = {i: v for i, v in look.painted_on.items() if i not in {n.split("/")[0] for n in names}}
    return replace(look, materials=look.materials | white, painted_on=painted)


def linear(now: Any, look: Appearance) -> np.ndarray:
    """(H, W, 3) scene light of a drawn picture as the film would show it, without noise and without the exposure of the moment."""
    from ..contract.look import finish

    quiet = replace(look.camera, noise=[0.0, 0.0], chroma_px=0.0, gain_t=[])
    return look.camera.to_linear(finish(now, replace(look, camera=quiet), 0))


@dataclass
class Dresser:
    """The clip, the scene at rest, and the look so far. Runs where Blender is."""

    clip: Clip
    masks: Masks
    camera: Camera
    assets: Assets
    poses: Poses
    look: Appearance
    folder: Path  # gets the textures
    frame: int  # in which everything lies still
    samples: int = 128

    def __post_init__(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for file in Path(self.look.textures).iterdir() if self.look.textures else ():
            (self.folder / file.name).write_bytes(file.read_bytes())
        camera = self.look.camera
        if camera.noise_frozen:  # it stands still in the pictures from which the textures come
            camera = replace(camera, noise=[0.0, 0.0])
        self.look = replace(self.look, textures=self.folder, camera=camera)
        self.motion = Resting(self.assets, self.poses, self.time(self.frame))
        self.hidden = [
            a.id for a in self.assets.items if a.role in ("dynamic", "driver", "drawn") and a.id not in self.poses.pos
        ]
        for a in self.assets.items:
            if a.soft and (a.id in self.hidden or not np.isfinite(self.motion.vertices(a.id, 0.0)).all()):
                raise Refused("no_pose", f"nobody measured where {a.id} lies in frame {self.frame}")

    def time(self, frame: int) -> float:
        return float(self.clip.t[frame])

    def mask(self, object_id: str, frame: int) -> np.ndarray:
        rows = np.flatnonzero(self.masks.frames == frame)
        if not len(rows) or object_id not in self.masks.ids():
            raise Refused("frame_without_mask", f"{object_id} has no mask in frame {frame}")
        return self.masks.mask(object_id)[rows[0]]

    def drawn(self, look: Appearance, frame: int, things_only: bool = False) -> Any:
        from . import layers

        more = {"samples": self.samples, "hide": self.hidden, "things_only": things_only}
        return layers(self.assets, self.camera, look, self.motion, self.time(frame), **more)

    def light(self, names: Sequence[str], frame: int, mine: np.ndarray) -> np.ndarray:
        """(H, W, 3) what our lamps send to these groups, on paint 1; `mine`: the pixels where the drawing shows them."""
        now = self.drawn(with_white(self.look, names), frame, things_only=True)
        known = mine & (np.asarray(now.alpha) > 0.98)
        light = np.asarray(now.color) / np.maximum(np.asarray(now.alpha), 1e-3)[..., None] / WHITE
        return np.maximum(spread_out(light, known), 1e-4)

    # --- soft things

    def soft(self, object_id: str, turns: int, seed: int) -> dict[str, float]:
        """Paints a soft thing: `turns` times the drawing of the frame is compared with the film, and what is left becomes light of the
        cloth's own. Returns how far the last drawing is off, in display levels, inside the outline."""
        shot, mask = photo(self.clip, self.look, self.frame), self.mask(object_id, self.frame)
        groups = sights(self.motion, self.camera, object_id, self.time(self.frame))
        owner, square, _ = seen_faces(list(groups.values()), self.camera.size)
        counts = {name: int((owner == n).sum()) for n, name in enumerate(groups)}
        main = max(counts, key=counts.get)
        names = {g: name_of(object_id, g) for g in groups}
        light = self.light(list(names.values()), self.frame, mask & (owner >= 0))
        skin, plain = cloth(
            self.camera, groups[main], shot, light, mask, owner == list(groups).index(main), square, seed
        )
        colours = {g: self._cord(groups[g], shot, light, mask, plain) for g in groups if g != main}
        core = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        level = lambda x: 255 * self.look.camera.to_display(x)
        for turn in range(turns + 1):
            look = self.look
            texture = store(self.folder, f"{object_id}.png", skin.paint)
            store(self.folder, f"{object_id}.glow.png", skin.own)
            made = {names[main]: Material(plain.tolist(), texture, **CLOTH)}
            made |= {names[g]: Material(c.tolist(), roughness=1.0, ior=1.0) for g, c in colours.items()}
            painted = look.painted_on | {object_id: self.assets.mesh_sha256(object_id)}
            self.look = replace(
                look, materials=look.materials | made | {object_id: made[names[main]]}, painted_on=painted
            )
            now = self.drawn(self.look, self.frame)
            drawn = linear(now, self.look)
            off = np.abs(level(shot.picture) - level(drawn)).mean(-1)[core]
            if turn < turns:
                whole = cv2.erode((np.asarray(now.alpha) > 0.995).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                skin = skin.corrected(np.where(whole[..., None], shot.picture - drawn, 0), drawn)
        return {"levels_off_mean": float(off.mean()), "levels_off_median": float(np.median(off)), "levels_off_95th": float(np.percentile(off, 95))}  # fmt: skip

    def _cord(self, s: Sight, shot: Photo, light: np.ndarray, mask: np.ndarray, plain: np.ndarray) -> np.ndarray:
        """One colour for a thin group. It lies a pixel or two beside the one in the film, so of the places where it is seen those count
        that look least like the cloth."""
        p = s.pixels
        there = (s.slant > 0.3) & (at(mask.astype(np.float32), p) > 0.9)
        if there.sum() < 20:
            return plain
        colour = at(shot.fine, p[there], shot.fine.shape[1] / mask.shape[1]) / np.maximum(at(light, p[there]), 1e-3)
        unlike = np.abs(np.log(np.maximum(colour, 1e-4) / plain)).mean(1)
        return np.median(colour[unlike >= np.percentile(unlike, 75)], axis=0)

    # --- rigid things

    def rigid(self, object_id: str, frames: Sequence[int]) -> dict[str, float]:
        """Paints a rigid thing from its photographs in these frames. Returns the share of every group that they show."""
        parts = meshes.read(self.assets.visual_path(object_id))
        names = {g: name_of(object_id, g) for g in parts}
        if any(p.uv is None for p in parts.values()):
            raise Refused("no_charts", f"the mesh of {object_id} has no texture coordinates")
        fine: dict[str, list] = {g: [] for g in parts}  # per texel
        broad: dict[str, list] = {g: [] for g in parts}  # per vertex, without detail
        levels: dict[str, list] = {g: [] for g in parts}
        where: dict[str, Texels] = {}
        for frame in frames:
            t = self.time(frame)
            if not np.isfinite(self.motion.at(object_id, np.asarray(t))[0]).all():
                raise Refused("no_pose", f"nobody measured where {object_id} is in frame {frame}")
            mine = sights(self.motion, self.camera, object_id, t)
            others = [s for a in self.assets.items if a.role in ("dynamic", "driver", "drawn") and a.id not in (object_id, *self.hidden)
                      for s in sights(self.motion, self.camera, a.id, t).values() if np.isfinite(s.pixels).all()]  # fmt: skip
            owner, _, far = seen_faces([*mine.values(), *others], self.camera.size)
            shown = self.mask(object_id, frame) & (owner >= 0) & (owner < len(mine))
            light = self.light(list(names.values()), frame, shown)
            shot = photo(self.clip, self.look, frame)
            inside = cv2.distanceTransform(shown.astype(np.uint8), cv2.DIST_L2, 5)
            far = np.where(np.isfinite(far), far, 1e3).astype(np.float32)
            even = around(shot.picture / np.maximum(light, 1e-3), inside > RIM[0], 2.5)

            def trusted(p: np.ndarray, square: np.ndarray, depth: np.ndarray, inside=inside, far=far) -> np.ndarray:
                end = np.minimum(p, np.array(self.camera.size) - p).min(1)  # beyond it `at` repeats the border
                return ramp(at(inside, p), RIM) * ramp(end, RIM) * ramp(square, SQUARE) * (depth < at(far, p) + 0.006)

            for g, s in mine.items():
                w = where[g] = where.get(g) or texels(s.part, fitting(s))
                p, square, depth = w.of(s.pixels), w.of(s.slant[:, None])[:, 0], w.of(s.depth[:, None])[:, 0]
                lit, colour = np.maximum(at(light, p), 1e-3), at(shot.fine, p, shot.fine.shape[1] / self.camera.size[0])
                fine[g].append((colour / lit, trusted(p, square, depth), square))
                broad[g].append((at(even, s.pixels), trusted(s.pixels, s.slant, s.depth), s.slant))
                levels[g].append(self._level(colour) / lit.mean(1))
        shares = {}
        for g, w in where.items():
            paint, trust = best_of(fine[g])
            rough, known = best_of(broad[g])
            seen = known > 0.9
            if seen.sum() < 20:
                raise Refused("thing_not_seen", f"none of the named frames shows enough of {names[g]} to photograph it")
            usual = np.median(rough[seen], axis=0)
            rest = w.of(
                carried_on(mine[g], seen, rough, 2e-3, usual)
            )  # what no photograph shows goes on from what they do
            paint = trust[:, None] * paint + (1 - trust[:, None]) * rest
            covered = np.zeros(w.size**2, bool)
            covered[w.which] = True
            level = w.picture(np.min(levels[g], axis=0)[:, None])[..., 0]
            made = evened(w.picture(paint), covered.reshape(w.size, w.size), level, COAT * FINE)
            file = store(self.folder, f"{names[g].replace('/', '_')}.png", np.maximum(made, 0))
            self.look.materials[names[g]] = Material(usual.tolist(), file, 1.0, 1.0)
            shares[names[g]] = float((trust > 0.5).mean())
        self.look = replace(
            self.look, painted_on=self.look.painted_on | {object_id: self.assets.mesh_sha256(object_id)}
        )
        return shares

    def _level(self, light: np.ndarray) -> np.ndarray:
        """(K,) by how much light (K, 3) changes with one display level."""
        shown = self.look.camera.to_display(light)
        up = self.look.camera.to_linear(np.minimum(shown + 1 / 255, 1))
        return np.maximum((up - self.look.camera.to_linear(shown)).mean(1), 1e-5)
