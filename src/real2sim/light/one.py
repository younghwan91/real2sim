"""The lamps of a clip whose things never leave the picture: one still window, and scenery behind the things.

A thing that hangs before a wall throws its shadows on it. The still picture over the plate, which shows the wall without the thing,
leaves nothing but these shadows, and every one of them points to a lamp (`shadows`, by rays, before anything is drawn). They tell the
direction of a lamp well and its distance hardly: so each lamp gets its best place for every one of some distances.

Then every lamp is drawn alone, with all that bounces, at every such place, next to some broad and even light from the room. Strengths
without negative numbers explain the still picture (`strengths`): the shading of what is soft and has one paint all over, the brightness
of table and wall, each of one unknown paint, and the depth of the shadows. The place of a lamp is the one with which that works best.
Near lamps and far ones differ there: only a near one makes a wall brighter on one side. Nothing after the still window is looked at.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares, nnls

from ..contract import Appearance, Assets, Camera, Clip, Light, Masks, Material, Poses, Refused, geom
from . import measure, rays

SMALL = 320  # px, width of the pictures in which light is compared
POINTS = 420  # places on the scenery that are asked for shadows
DISTANCES = (0.5, 0.6, 0.72, 0.9, 1.3, 2.0, 3.0)  # m from the thing that throws the shadow
AROUND, HEIGHTS = np.radians(np.arange(0, 360, 12)), np.radians(np.arange(-10, 80, 12))  # the directions that are tried
HALF = np.radians(6.0)  # half the width of a trial lamp
JOINED = np.radians(26)  # trial lamps closer than this are one lamp
MOST = 3  # lamps that shadows tell
WEAKEST = 0.06  # share by which a lamp must darken its shadow
AS_GOOD = 1.3  # times the smallest error of a shadow's shape: a distance with a larger one is out
CLOTH = 0.8  # paint of white cloth: with it the light that the scenery is seen to send weighs right against the lamps
WEIGHTS = (3.0, 3.0, 1.0, 1.0)  # depth of the shadows, cloth, scenery, table
BAD = 0.25  # share of a surface's usual brightness from which on an error counts less, in the end not at all
PAINT = 0.62  # of plain cloth in the look: brighter places need room up to 1
LIT = 0.42  # share of the open light from which on the paint of the table can be told
SURE = 0.7  # and from which on the still picture alone says what is there
STRIP = 0.004  # m, width of the strips of the table that get one colour
FAINT = 0.01  # share of the light on the cloth below which a lamp is dropped
FILLS = [(a, e, 20, 15) for e in (18, 50) for a in (200, 240, 280, 325)] + [(270, 82, 26, 26)]  # degrees


# --- what the shadows on the scenery tell ---------------------------------------------------------------


@dataclass
class Shades:
    """Places on the scenery: how much darker the thing makes them, as a share of `level`, the light that the plate shows there."""

    points: np.ndarray  # (P, 3) m
    normals: np.ndarray  # (P, 3)
    missing: np.ndarray  # (P,)
    level: np.ndarray  # (P,)


@dataclass
class Found:
    """A lamp by its shadow: a place and size for every distance that explains the shadow's shape."""

    depth: float  # share of the light that is missing in the darkest part of its shadow
    places: list[tuple[np.ndarray, float]]  # [(m, half size in m)]
    errors: list[float]


def _way(azimuth: float, height: float) -> np.ndarray:
    return np.array([np.cos(height) * np.cos(azimuth), np.cos(height) * np.sin(azimuth), np.sin(height)])


def _dimmed(
    s: Shades, place: Sequence[float], middle: np.ndarray, distance: float, things: list, count: int
) -> np.ndarray:
    """(P,) what the things keep from the places of a lamp of radiance 1, over the light there. `place`: azimuth, height, half size, rad."""
    light = rays.lamp(np.array([place[0], place[1], place[2], place[2]]), middle, distance)
    kept = [rays.from_lamp(s.points, s.normals, light, bodies, count) for bodies in ([], things)]
    return (kept[0] - kept[1]) / s.level


def shadows(s: Shades, things: list[rays.Solid], middle: np.ndarray) -> list[Found]:
    """The lamps whose shadows of `things` lie on the scenery, the strongest first. `middle`: of the things."""
    if s.missing.max() < WEAKEST:
        return []
    trials = np.array([(a, e, HALF) for e in HEIGHTS for a in AROUND])
    maps = np.stack([_dimmed(s, q, middle, 1.5, things, 4) for q in trials], 1)
    maps /= np.maximum(maps.max(0), 1e-9)
    strength, _ = nnls(np.vstack([maps, 0.05 * np.sqrt(len(s.points)) * np.ones(len(trials))]), np.append(s.missing, 0))
    ways, starts = np.stack([_way(a, e) for a, e, _ in trials]), []
    while len(starts) < MOST and strength.max() > WEAKEST / 2:
        near = ways @ ways[strength.argmax()] > np.cos(JOINED)
        mean = strength[near] @ ways[near]
        starts.append(np.array([np.arctan2(mean[1], mean[0]), np.arcsin(mean[2] / np.linalg.norm(mean)), HALF]))
        strength[near] = 0

    def shape(q: np.ndarray, distance: float, missing: np.ndarray) -> tuple[np.ndarray, float]:
        dimmed = _dimmed(s, np.append(q[:2], np.maximum(q[2], 0.01)), middle, distance, things, 16)
        power = max(dimmed @ missing, 0) / max(dimmed @ dimmed, 1e-12)
        return power * dimmed, power

    def fitted(q: np.ndarray, distance: float, missing: np.ndarray) -> Any:
        off = lambda x: shape(x, distance, missing)[0] - missing
        return least_squares(off, q, x_scale=[0.09, 0.09, 0.035], diff_step=0.02, max_nfev=20)

    parts = [np.zeros(len(s.points)) for _ in starts]
    for _ in range(2):  # each on what the others leave
        for n in range(len(starts)):
            left = s.missing - (sum(parts) - parts[n])
            starts[n] = fitted(starts[n], 1.0, left).x
            parts[n] = shape(starts[n], 1.0, left)[0]
    out = []
    for n, start in enumerate(starts):
        if parts[n].max() < WEAKEST:
            continue
        left, tried, q = s.missing - (sum(parts) - parts[n]), {}, start
        order = sorted(DISTANCES, key=lambda d: abs(np.log(d)))
        for d in order:  # from the middle outwards, each from the answer of its neighbour
            near = min(tried, key=lambda e: abs(np.log(e / d)), default=None)
            q = fitted(start if near is None else tried[near].x, d, left)
            tried[d] = q
        errors = {d: float(np.sqrt(np.mean(r.fun**2))) for d, r in tried.items()}
        good = [d for d in DISTANCES if errors[d] <= AS_GOOD * min(errors.values())]
        places = [(middle + d * _way(*tried[d].x[:2]), d * np.tan(max(tried[d].x[2], 0.01))) for d in good]
        out.append(Found(float(parts[n].max()), places, [errors[d] for d in good]))
    return sorted(out, key=lambda f: -f.depth)


# --- how strong they are --------------------------------------------------------------------------------


@dataclass
class Rows:
    """What the still picture shows, and what every source of light alone would make of it; S sources, the last one is the scenery
    itself, whose light is known."""

    cloth: np.ndarray  # (K,)
    on_cloth: np.ndarray  # (K, S), on white cloth
    scenery: list[
        tuple[np.ndarray, np.ndarray]
    ]  # [((K,), (K, S))] per surface of one paint, wall or table; without paint
    ratio: np.ndarray  # (K,) still picture over plate, on the scenery
    shaded: np.ndarray  # (K, S)
    open: np.ndarray  # (K, S) the same without the things


@dataclass
class Strengths:
    radiance: np.ndarray  # (S,)
    errors: dict[str, float]  # medians, shares of the usual brightness of each surface
    paints: list[float]  # of the scenery

    @property
    def score(self) -> float:
        return sum(self.errors.values())


def strengths(r: Rows, use: np.ndarray, rounds: int = 12) -> Strengths:
    """`use` (S,) bool: the sources that are there. Each kind of row counts the same however many it has, and an outlier, like a fold
    that the mesh does not have, counts less."""
    count, usual = len(use), lambda x: x + 0.5 * np.median(x)
    known = np.zeros(count)
    known[-1] = 1
    free = use & (known == 0)
    pictures = [(r.cloth, r.on_cloth, usual(r.cloth), WEIGHTS[1])]
    pictures += [(x, light, usual(x) if n == 0 else np.full(len(x), np.median(x)), WEIGHTS[2 + min(n, 1)])
                 for n, (x, light) in enumerate(r.scenery)]  # fmt: skip
    trust, paints = [np.ones(len(p[0])) for p in pictures], [1.0] * len(pictures)
    w = np.where(free, 0.2, known)
    for turn in range(
        rounds
    ):  # the first one asks cloth and shadows alone: only then the paints of the scenery can be told
        base = np.maximum(r.open @ w, 1e-3)
        blocks = [(r.shaded - r.ratio[:, None] * r.open) * (WEIGHTS[0] / np.sqrt(len(r.ratio)) / base)[:, None]]
        wanted = [np.zeros(len(r.ratio))]
        for (x, light, scale, weight), t, paint in zip(pictures, trust, paints):
            each = weight * t / scale / np.sqrt(len(x)) * (turn > 0 or light is r.on_cloth)
            blocks.append(paint * light * each[:, None])
            wanted.append(x * each)
        table, want = np.vstack([*blocks, 0.01 * np.eye(count)]), np.concatenate([*wanted, np.zeros(count)])
        w = nnls(table * free, want - table @ known)[0] * free + known
        paints = [1.0, *(float(np.median(x / np.maximum(light @ w, 1e-6))) for x, light, *_ in pictures[1:])]
        off = [(p * (light @ w) - x) / scale for (x, light, scale, _), p in zip(pictures, paints)]
        trust = [(1 + (o / BAD) ** 2) ** (-0.5 if turn < rounds // 2 else -1.0) for o in off]
    errors = {n: float(np.median(np.abs(o))) for n, o in zip(("cloth", "wall", "table"), off)}
    errors["shadows"] = float(np.sqrt(np.mean(((r.shaded @ w) / np.maximum(r.open @ w, 1e-6) - r.ratio) ** 2)))
    return Strengths(w, errors, paints[1:])


# --- from the clip ---------------------------------------------------------------------------------------


@dataclass
class Scenery:
    """What the pixels of the small picture show where no thing is."""

    owner: np.ndarray  # (H, W) index of a background object, rays.SUPPORT or rays.NOTHING
    point: np.ndarray  # (H, W, 3)
    normal: np.ndarray  # (H, W, 3)


def scenery(camera: Camera, assets: Assets, size: tuple[int, int]) -> Scenery:
    ids = [a.id for a in assets.items if a.role == "background"]
    solid = {i: x for i, x in rays.solids(assets).items() if i in ids}
    seen = rays.look(camera, size, solid, ids)
    owner = seen.owner.copy()
    if assets.support:  # beyond its end there is no table
        ring = np.array(assets.support, np.float32).reshape(-1, 1, 2)
        for row, column in np.argwhere(owner == rays.SUPPORT):
            if cv2.pointPolygonTest(ring, tuple(map(float, seen.point[row, column, :2])), False) < 0:
                owner[row, column] = rays.NOTHING
    return Scenery(owner, seen.point, seen.normal)


def near_lamp(place: np.ndarray, half: float, facing: np.ndarray) -> Light:
    """A square lamp of radiance 1 at a place, half a side in m."""
    back = -facing / np.linalg.norm(facing)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= max(np.linalg.norm(right), 1e-9)
    turn = geom.mat_to_quat(np.stack([right, np.cross(back, right), back], -1))
    return Light("area", [1.0] * 3, place.tolist(), turn.tolist(), [2 * half] * 2)


@dataclass
class Stage:
    """The inputs, and the still picture."""

    clip: Clip
    masks: Masks
    camera: Camera
    assets: Assets
    poses: Poses
    look: Appearance
    window: tuple[int, int]

    def __post_init__(self) -> None:
        from ..render.skin import Resting

        self.soft = [a.id for a in self.assets.items if a.soft]
        if not self.soft:
            raise Refused(
                "nothing_soft", "one still window tells the lamps from the shading of something soft and plain"
            )
        self.still = measure.still(self.clip, self.masks, self.window, self.look.camera, self.clip.size)
        self.t = float(self.clip.t[self.still.frame])
        self.motion = Resting(self.assets, self.poses, self.t)
        moving = [a for a in self.assets.items if a.role in ("dynamic", "driver", "drawn")]
        self.hidden = [a.id for a in moving if a.id not in self.poses.pos or not np.isfinite(self.poses.at(a.id, self.t)[0]).all()]  # fmt: skip
        self.rigid = [a.id for a in moving if a.collision and a.id not in self.hidden]
        self.size = (SMALL, round(SMALL * self.clip.size[1] / self.clip.size[0]))
        self.room = scenery(self.camera, self.assets, self.size)

    def small(self, picture: np.ndarray) -> np.ndarray:
        return cv2.resize(np.asarray(picture, np.float32), self.size, interpolation=cv2.INTER_AREA)

    def mask(self, object_id: str) -> np.ndarray:
        rows = np.flatnonzero(self.masks.frames == self.still.frame)
        if not len(rows) or object_id not in self.masks.ids():
            raise Refused("frame_without_mask", f"{object_id} has no mask in frame {self.still.frame}")
        return self.masks.mask(object_id)[rows[0]]

    def colour(self, object_id: str) -> np.ndarray | None:
        """(3,) the light that the pixels of a thing usually show, in the still picture or else in the frame that shows most of it."""
        if object_id not in self.masks.ids():
            return None
        bits = self.masks.bits[object_id]
        size = np.bitwise_count(bits).sum((1, 2), dtype=int)
        still = np.flatnonzero(self.masks.frames == self.still.frame)
        row = still[0] if len(still) and size[still[0]] > 0.3 * size.max() else int(size.argmax())
        if size[row] < 50:
            return None
        mask = np.unpackbits(bits[row], axis=-1, count=self.masks.size[0]).astype(np.uint8)
        core = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
        frame, camera = int(self.masks.frames[row]), self.look.camera
        light = camera.to_linear(self.clip.read(frame, frame + 1)[0] / np.float32(255))
        light = light / np.asarray(camera.gain_t[frame] if camera.gain_t else [1.0] * 3, np.float32)
        return np.median(light[core if core.sum() > 20 else mask > 0], axis=0)

    def free(self) -> np.ndarray:
        """(H, W) bool, small: scenery that nothing covers, in the still picture or in the plate."""
        covered = self.small(self.still.covered) > 0
        for i in self.masks.ids():  # what stands still is no thing of the plate, but no scenery either
            covered |= measure.grown(self.small(self.mask(i)) > 0, 1)
        unknown = self.small((self.look.plate_count == 0).astype(np.float32)) > 0.5
        ends = np.zeros(covered.shape, bool)
        ends[2:-2, 2:-2] = True
        return ~covered & ~unknown & ends

    def shades(self) -> tuple[Shades, np.ndarray]:
        """Of the scenery behind the things, and the pixels from which they come."""
        free = self.free() & (self.room.owner >= 0)
        if free.sum() < 200:
            raise Refused("no_scenery", "too little of the scenery is seen to look for shadows on it")
        smooth = lambda x: measure.smooth(self.small(x), free, 1.0).mean(-1)
        shown, level = smooth(self.still.picture), np.maximum(smooth(self.look.plate), 1e-4)
        ratio, places = shown / level, np.flatnonzero(free)
        dark = ratio.ravel()[places] < 1 - WEAKEST / 2  # half of the places from the shadows, half from beside them
        rng = np.random.default_rng(0)
        some = [rng.choice(x, min(POINTS // 2, len(x)), replace=False) for x in (places[dark], places[~dark]) if len(x)]
        pick = np.concatenate(some)
        take = lambda x: x.reshape(-1, *x.shape[2:])[pick]
        return Shades(take(self.room.point), take(self.room.normal), 1 - take(ratio), take(level)), pick

    def rows(self, drawn: list, pick: np.ndarray) -> Rows:
        """`drawn`: `Layers` of every source alone, small, with white cloth."""
        color, lit, open_ = (np.stack([np.asarray(getattr(x, n)).mean(-1) for x in drawn], -1) for n in ("color", "lit", "open"))  # fmt: skip
        alpha, picture = np.asarray(drawn[0].alpha), self.small(self.still.picture).mean(-1)
        cloth = np.zeros(alpha.shape, bool)
        for i in self.soft:
            cloth |= self.small(self.mask(i)) > 0.99
        cloth = (cv2.erode((cloth & (alpha > 0.99)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (picture > 1e-3)
        cloth[:, :2] = cloth[:, -2:] = cloth[:2] = cloth[-2:] = False
        if cloth.sum() < 200:
            raise Refused("thing_not_seen", "too little of the soft things is seen to read light off them")
        broad = lambda x: measure.smooth(x[..., None], cloth, 3.0)[
            ..., 0
        ]  # the mesh does not have every fold of the film
        every = lambda mask, step: np.flatnonzero(mask)[::step]
        on = every(cloth, max(1, int(cloth.sum() // 1800)))
        take = lambda x, where: x.reshape(-1, *x.shape[2:])[where]
        free, surfaces = self.free(), []
        for owner in (*range(sum(a.role == "background" for a in self.assets.items)), rays.SUPPORT):
            here = free & (self.room.owner == owner) & (alpha < 0.01) & (picture > 1e-3)
            if here.sum() >= 100:
                where = every(here, max(1, int(here.sum() // 1200)))
                surfaces.append((take(picture, where), take(lit, where)))
        plate = np.maximum(measure.smooth(self.small(self.look.plate), free, 1.0).mean(-1), 1e-4)
        shown = measure.smooth(self.small(self.still.picture), free, 1.0).mean(-1)
        light = np.stack([broad(color[..., n]) for n in range(color.shape[-1])], -1)
        return Rows(take(broad(picture), on), take(light, on), surfaces, take(shown / plate, pick), take(lit, pick), take(open_, pick))  # fmt: skip


def find(stage: Stage, samples: int = 32) -> tuple[list[Light], dict[str, Any]]:
    """The lamps, and what was found on the way. With them white cloth of paint CLOTH makes the still picture."""
    from ..render import layers

    bodies = [b for x in _rigid(stage).values() for b in x]
    if not bodies:
        raise Refused("nothing_hangs", "no rigid thing is there whose shadow could tell where the lamps are")
    middle = np.mean([b.middle for b in bodies], axis=0)
    shades, pick = stage.shades()
    found = shadows(shades, bodies, middle)
    if not found:
        raise Refused("no_shadow", "no shadow lies on the scenery, so nothing tells where the lamps are")
    soft = np.mean([stage.motion.vertices(i, stage.t).mean(0) for i in stage.soft], axis=0)
    lamps, owner = [], []
    for n, lamp in enumerate(found):
        for place, half in lamp.places:
            ways = [x / np.linalg.norm(x) for x in (middle - place, soft - place)]
            lamps.append(near_lamp(place, half, sum(ways) - shades.normals.mean(0)))
            owner.append(n)
    even = [rays.lamp(np.radians(p), soft, 1.6) for p in FILLS]
    look = _white(stage, [Light("world", [1.0] * 3), *lamps, *even])
    drawn = layers(stage.assets, stage.camera, look, stage.motion, stage.t, samples=samples, size=stage.size, per_light=True, hide=stage.hidden)  # fmt: skip
    rows, owner = stage.rows(drawn, pick), np.array(owner)
    choices = [np.flatnonzero(owner == n) + 1 for n in range(len(found))]
    best, tried = None, 0
    for chosen in itertools.product(*choices):
        use = np.ones(len(drawn), bool)
        use[1 : 1 + len(lamps)] = False
        use[list(chosen)] = True
        made, tried = strengths(rows, use), tried + 1
        if best is None or made.score < best.score:
            best = made
    share = (rows.on_cloth * best.radiance).mean(0)
    keep = share[:-1] > FAINT * share.sum()
    lights = [replace(x, radiance=[float(p)] * 3) for x, p, k in zip(look.lights, best.radiance, keep) if k]
    about = {
        "shadows": [{"depth": round(f.depth, 2), "metres_away": [round(float(np.linalg.norm(p - middle)), 2) for p, _ in f.places],
                     "errors": np.round(f.errors, 3).tolist()} for f in found],
        "errors": {k: round(v, 3) for k, v in best.errors.items()},
        "paint_of_scenery": np.round(best.paints, 2).tolist(),
        "combinations": tried,
        "share_on_cloth": np.round(share[:-1][keep] / share.sum(), 3).tolist(),
    }  # fmt: skip
    return lights, about


def dressed(stage: Stage, lights: list[Light], folder: Path, samples: int = 128) -> tuple[Appearance, dict[str, Any]]:
    """The look under these lamps: everything in its plain colour, the table as it would be without the things, and beside it, in
    `folder`, the surfaces as the still picture shows them."""
    from ..render import layers
    from ..render.surfaces import keep

    def drawn(look: Appearance) -> Any:
        return layers(stage.assets, stage.camera, look, stage.motion, stage.t, samples=samples, hide=stage.hidden)

    folder.mkdir(parents=True, exist_ok=True)
    picture, white = stage.still.picture, _white(stage, lights)
    now = drawn(white)
    cloth = np.logical_or.reduce([stage.mask(i) for i in stage.soft])
    core = (cv2.erode(cloth.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (np.asarray(now.alpha) > 0.99)
    light = np.asarray(now.color)[core] / CLOTH
    plain = np.median(picture[core] / np.maximum(light, 1e-3), axis=0)
    more, usual = (
        float(plain.max() / PAINT),
        np.median(light, axis=0),
    )  # stronger lamps, darker paint: room for what is brighter
    materials = dict(white.materials)
    for a in stage.assets.items:
        old = materials[a.id]
        if a.role == "background":
            materials[a.id] = replace(old, base_color=[more] * 3)
        elif a.soft:
            materials[a.id] = replace(old, base_color=(plain / more).tolist())
        elif (seen := stage.colour(a.id)) is not None:
            color = seen / usual / more
            materials[a.id] = replace(old, base_color=np.clip(color, 0.002, 0.9).tolist())
    look = replace(
        white, materials=materials, lights=[replace(x, radiance=[r * more for r in x.radiance]) for x in lights]
    )
    now = drawn(look)
    room = scenery(stage.camera, stage.assets, stage.camera.size)
    known = np.ones(picture.shape[:2], bool)
    for i in stage.masks.ids():
        known &= ~measure.grown(stage.mask(i), 2)
    table = bare_table(picture, now, room, known, stage.camera)
    plate, count = look.plate, look.plate_count
    if table is not None:
        made, seen = table
        here = room.owner == rays.SUPPORT
        for i in stage.masks.ids("static"):  # what stands on the table for good belongs to the plate
            here &= ~stage.mask(i)
        plate = np.where(here[..., None], made, plate).astype(np.float32)
        count = np.where(here & ~seen, 0, count)
        inside = here & seen
        materials["support"] = replace(materials["support"], base_color=np.clip(np.median(made[inside] / np.maximum(np.asarray(now.open)[inside], 1e-3), axis=0), 0.005, 0.9).tolist())  # fmt: skip
    keep(folder, picture, known)
    found = {"plain_cloth": np.round(plain, 3).tolist(), "lamps_stronger_by": round(more, 2)}
    return replace(look, materials=materials, plate=plate, plate_count=count, textures=folder), found


def bare_table(
    picture: np.ndarray, now: Any, room: Scenery, known: np.ndarray, camera: Camera
) -> tuple[np.ndarray, np.ndarray] | None:
    """(H, W, 3) the light of the table without the things, and (H, W) bool where the still picture shows it well; None without a table.
    What it is painted with is read where at least LIT of the light arrives. Under and beside the things it goes on away from the
    camera: its colour as it is at the same x, its grain mirrored in the plane of the table, so that fibres stay straight."""
    here = room.owner == rays.SUPPORT
    share, open_ = (np.asarray(x, np.float32) for x in (now.shadow, now.open))
    lit = here & known & (share.min(-1) > LIT) & (open_.min(-1) > 1e-3)
    core = cv2.erode(lit.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if core.sum() < 500:
        return None
    paint = np.where(lit[..., None], picture / np.maximum(share * open_, 1e-4), 0).astype(np.float32)
    x, y = room.point[..., 0], room.point[..., 1]
    edges = np.arange(x[core].min(), x[core].max() + STRIP, STRIP)
    column = np.clip(np.digitize(x[core], edges) - 1, 0, len(edges) - 1)
    full = np.flatnonzero(np.bincount(column, minlength=len(edges)) >= 5)
    order = np.argsort(column, kind="stable")
    parts = dict(zip(np.unique(column), np.split(order, np.flatnonzero(np.diff(column[order])) + 1)))
    values, depth = paint[core], y[core]
    colour = np.stack([np.median(values[parts[n]], axis=0) for n in full])
    colour = np.stack([np.interp(np.arange(len(edges)), full, c) for c in colour.T], -1).astype(np.float32)
    colour = cv2.GaussianBlur(colour[None], (0, 0), 3, borderType=cv2.BORDER_REPLICATE)[0]
    near, far = (
        np.interp(np.arange(len(edges)), full, [np.quantile(depth[parts[n]], q) for n in full]) for q in (0.12, 0.95)
    )
    near, far = (
        cv2.GaussianBlur(e[None].astype(np.float32), (0, 0), 3, borderType=cv2.BORDER_REPLICATE)[0] for e in (near, far)
    )
    at_x = lambda table: np.stack([np.interp(x, edges, c) for c in np.atleast_2d(table.T)], -1).astype(np.float32)
    even = at_x(colour)
    grain = np.where(lit[..., None], np.clip(paint / np.maximum(measure.smooth(paint, lit, 3.0), 1e-4), 0.8, 1.25), 1)
    low, high = at_x(near)[..., 0], at_x(far)[..., 0]
    long = np.maximum(high - low, 1e-3)
    turn = np.mod(y - low, 2 * long)
    back = low + np.where(turn < long, turn, 2 * long - turn)
    source, _ = camera.project(np.stack([x, back, np.zeros_like(x)], -1).reshape(-1, 3))
    source = np.nan_to_num(source, nan=-1.0).reshape(*x.shape, 2).astype(np.float32) - 0.5
    grain = cv2.remap(grain.astype(np.float32), source, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    keep = np.clip((share.min(-1) - LIT) / (SURE - LIT), 0, 1) * lit
    keep = np.where(lit, cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.5), 0)[..., None]
    return open_ * (paint * keep + even * grain * (1 - keep)), lit


def _rigid(stage: Stage) -> dict[str, list[rays.Solid]]:
    out = {}
    for name, bodies in rays.solids(stage.assets).items():
        if name in stage.rigid:
            pos, quat = stage.motion.at(name, np.asarray(stage.t))
            out[name] = [b.moved(pos, quat) for b in bodies]
    return out


def _white(stage: Stage, lights: list[Light]) -> Appearance:
    """Everything matte and plain, the cloth white. Things get the mean of their pixels, which is enough for the light they return."""
    picture, materials = stage.still.picture, {"support": Material(roughness=1.0, ior=1.0)}
    for a in stage.assets.items:
        if a.role == "background":
            materials[a.id] = Material([1.0] * 3)
        elif a.soft:
            materials[a.id] = Material([CLOTH] * 3, roughness=0.85, ior=1.2)
        else:
            seen = stage.colour(a.id)
            color = np.full(3, 0.02) if seen is None else seen
            materials[a.id] = Material(np.clip(color / 0.7, 0.005, 0.8).tolist(), roughness=1.0, ior=1.0)
    table = stage.free() & (stage.room.owner == rays.SUPPORT)
    if table.any():
        color = np.median(stage.small(picture)[table], axis=0)
        materials["support"] = Material(np.clip(color / 0.7, 0.01, 0.8).tolist(), roughness=1.0, ior=1.0)
    return replace(stage.look, materials=materials, lights=lights, textures=None, painted_on={})
