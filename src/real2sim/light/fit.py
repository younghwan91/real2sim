"""The steps of `light.fit`: look for lamps, draw what each one does, solve for lamps and paints, bake the paints, clean the
plate.

The things are drawn where they were measured, standing and at rest. That serves to learn light and paint and is never a
result.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..contract import (
    Appearance,
    Asset,
    Assets,
    Camera,
    Clip,
    Light,
    Masks,
    Material,
    Poses,
    Refused,
    geom,
    media,
    mesh,
)
from ..contract.look import lens
from ..render import layers
from . import clean, measure, paint, rays, solve
from .measure import Still
from .search import LEVEL, search

SMALL = 2  # what need not be sharp is drawn on 1 / SMALL of the clip's grid
POINTS = 1500  # places on the support that the search looks at
SHADES = 150  # of them at least where the light has changed, if there are so many
MARGIN = 2  # px next to an edge that show a mixture
SAMPLES = 64
DISTANCE = 1.5  # m from the things to a lamp. A shadow tells a lamp's direction and angular size, hardly its distance
FAINTEST = 0.02  # paint is drawn at least this bright, so that the light on it can be told in every channel
WEAKEST = 0.03  # share of the light on the support below which a lamp is dropped
ABOVE = 0.02  # share of the pixels of a surface at which it may mirror more than the plate shows: seams and edges
GRAIN = 3.0  # px of the small pictures, sigma of the means that are compared
FEW = 50  # pixels that are too few to judge a surface by
SLANT = 62  # degrees from the vertical at which a camera sees a table and the tops of things on it
TEXTURE = 1024  # px
ONE_PAINT = 8  # levels on average by which the sides of a thing may be off when one paint is to do for all of them
OFF = 5.0  # px between the outlines of a thing in its mask and at its pose, above which paint is read off the wrong places


@dataclass
class Bench:
    """The inputs, and what does not change from round to round."""

    clip: Clip
    masks: Masks
    camera: Camera
    assets: Assets
    poses: Poses
    # Frames in which only the driver moves, before and after the event; first come those that show the things
    windows: list[tuple[int, int]]
    stills: list[Still]  # one per window, the second as bright as the first
    exposure: float  # of the second window, the first one is 1
    target: np.ndarray  # (3,) m, where the lamps point: the middle of the things
    one_paint: set[str] = field(default_factory=set)  # things whose sides all agree with one paint
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def ids(self) -> list[str]:
        return [a.id for a in self.assets.items]

    @property
    def small(self) -> tuple[int, int]:
        return self.camera.size[0] // SMALL, self.camera.size[1] // SMALL

    def of(self, *roles: str) -> list[Asset]:
        return [a for a in self.assets.items if a.role in roles]

    def look(self, size: tuple[int, int], things: dict[str, list[rays.Solid]]) -> rays.Seen:
        """What the pixels of a picture of this size show."""
        return rays.look(self.camera, size, things, self.ids, self.assets.support)

    def time(self, still: int) -> float:
        return float(self.clip.t[self.stills[still].frame])

    def mask(self, name: str, frame: int) -> np.ndarray:
        """(H, W) bool, the pixels that show the thing in this frame; none when nobody segmented it."""
        rows = np.flatnonzero(self.masks.frames == frame)
        return self.masks.mask(name)[rows[0]] if len(rows) else np.zeros(self.masks.size[::-1], bool)

    def brightness(self, frame: int) -> float:
        """Of a frame: that of the second window from there on, or up to there when it is the earlier one."""
        (one, _), (begin, end) = self.windows
        return self.exposure if (frame >= begin if begin > one else frame < end) else 1.0

    def spent(self, on: str, began: float) -> None:
        self.seconds[on] = round(self.seconds.get(on, 0) + time.perf_counter() - began, 1)


def bench(
    clip, masks, camera, assets, poses, look: Appearance, windows: Sequence[Sequence[int]], since: float = 0.0
) -> Bench:
    """`since`: s, from which on nobody has a hand in the picture any more; a calm frame is not looked for before that."""
    told = [tuple(w) for w in windows]
    things = [a.id for a in assets.items if a.role in ("dynamic", "static") and a.id in poses.pos]
    windows = [w or _calm(poses, camera, things, *(other for other in told if other), since) for w in told]
    stills = [measure.still(clip, masks, w, look.camera, clip.size) for w in windows]
    there = [
        any(np.isfinite(poses.at(a.id, float(clip.t[s.frame]))[0]).all() for a in assets.items if a.role == "dynamic")
        for s in stills
    ]
    if there == [False, True]:  # nothing has come in yet: the empty table is the other picture
        windows, stills = windows[::-1], stills[::-1]
    seen = rays.look(
        camera,
        clip.size,
        rays.placed(assets, poses, float(clip.t[stills[0].frame])),
        [a.id for a in assets.items],
        assets.support,
    )
    fixed = [n for n, a in enumerate(assets.items) if a.role == "background"]
    shown = ~stills[0].covered & ~stills[1].covered
    still = np.isin(seen.owner, [rays.NOTHING, *fixed]) & shown
    if still.sum() < 100:  # the table fills the picture: most of it lies in no shadow, and the median goes by most
        still = shown
    if still.sum() < 100:
        raise Refused("no_scenery", "no part of the picture stays untouched, so a drift of the exposure cannot be told")
    before, after = (s.picture[still].mean(1) for s in stills)
    drift = float(np.median(after / np.maximum(before, 1e-3)))
    stills[1] = replace(stills[1], picture=stills[1].picture / np.float32(drift))
    middles = [poses.at(a.id, float(clip.t[stills[0].frame]))[0] for a in assets.items if a.role == "dynamic"]
    if not np.isfinite(middles).any():
        raise Refused("no_pose", "nobody measured where the things stand in either window")
    b = Bench(clip, masks, camera, assets, poses, windows, stills, drift, np.nanmean(middles, axis=0) * [1, 1, 0])
    off = {f"{name}, frame {s.frame}": px for n, s in enumerate(stills) for name, px in _off(b, n).items() if px > OFF}
    if off:
        raise Refused("pose_off_the_picture", f"px between mask and pose: {off}")
    return b


def _calm(poses: Poses, camera: Camera, things: Sequence[str], still: tuple[int, int], since: float) -> tuple[int, int]:
    """[first, stop) of the frame outside of `still` in which these things go on least, for the way they are from their places in `still`: for a film
    in which nothing lies still before the event, or after it."""
    lies = (poses.frames >= still[0]) & (poses.frames < still[1])
    goes, away = np.zeros(len(lies)), np.zeros(len(lies))
    for places in (camera.project(poses.pos[i])[0] for i in things):
        goes = np.maximum(goes, np.linalg.norm(np.gradient(places, axis=0), axis=1))
        if np.isfinite(places[lies]).any():  # else it has come in since
            away = np.fmax(away, np.linalg.norm(places - np.nanmedian(places[lies], axis=0), axis=1))
    # 1 px more: what stands is no better than what nearly does
    calm = np.where(lies | (poses.t < since - 1e-6), np.nan, (goes + 1) / np.maximum(away, 1e-3))
    if not np.isfinite(calm).any():
        raise Refused("no_still_frames", f"no frame but {still} shows where everything is")
    first = int(poses.frames[np.nanargmin(calm)])
    return first, first + 1


def _off(b: Bench, still: int) -> dict[str, float]:
    """How far, in px, the outline of each thing that has a mask and a pose in this still lies from that of its mask."""
    frame, things = b.stills[still].frame, rays.placed(b.assets, b.poses, b.time(still))
    owner = b.look(b.masks.size, things).owner
    masks = {n: b.mask(a.id, frame) for n, a in enumerate(b.assets.items) if a.role == "dynamic" and a.id in things}
    return {b.ids[n]: round(measure.apart(m, owner == n), 1) for n, m in masks.items() if m.any()}


def focused(b: Bench, look: Appearance) -> tuple[Appearance, dict[str, float]]:
    """The look with the focus of the lens. It is sharp at the things, where `plate.build` measured the blur, and its opening
    smears the foot of a wall as much as the plate shows. Without a wall, or with a known focus, nothing changes."""
    if look.camera.focus_m is not None:
        return look, {}
    to_camera = np.linalg.inv(b.camera.T())[2]

    def depth(points: np.ndarray) -> float:
        return float(np.nanmedian(points @ to_camera[:3] + to_camera[3]))

    near = depth(np.array([b.poses.at(a.id, b.time(0))[0] for a in b.of("dynamic")]))
    for a in b.of("background"):
        corners = mesh.read_obj(b.assets.visual_path(a.id)).vertices
        if rays.sheet(corners, b.target) is None:
            continue
        foot = corners[np.argsort(corners[:, 2])[:2]]
        pixels, _ = b.camera.project(foot)
        smear = measure.smear(look.plate, *pixels[np.argsort(pixels[:, 0])])
        if smear is not None and smear > look.camera.psf_px:
            # A round opening of width A draws a place at depth z as a disc A * f * |1 / near - 1 / z| px wide, whose sigma
            # is a quarter of that.
            wide = 4 * np.sqrt(smear**2 - look.camera.psf_px**2)
            opening = wide / (b.camera.K[0, 0] * abs(1 / near - 1 / depth(foot)))
            camera = replace(look.camera, focus_m=round(near, 4), aperture_m=round(float(opening), 5))
            return replace(look, camera=camera), {"focus_m": camera.focus_m, "aperture_m": camera.aperture_m, "wall_foot_px": round(smear, 2)}  # fmt: skip
    return look, {}


# --- a start that knows nothing of the room -------------------------------------------------------------


def first(b: Bench, look: Appearance) -> tuple[Appearance, dict[str, Any]]:
    """Every thing in its mean colour, and the lamps that the shadows tell of."""
    began = time.perf_counter()
    frame = b.stills[0].frame
    picture = look.camera.to_linear(b.clip.read(frame, frame + 1)[0] / 255)
    row = int(np.flatnonzero(b.masks.frames == frame)[0]) if frame in b.masks.frames else 0
    colors = {n: picture[m] for n in b.masks.ids() if (m := b.masks.mask(n)[row]).any()}
    plain = np.median(np.concatenate([*colors.values(), picture[:1, 0]]), axis=0)
    materials = {}
    for a in b.of("dynamic", "driver", "static"):
        color = np.median(colors[a.id], axis=0) if a.id in colors else plain
        materials[a.id] = Material(_paint(color / LEVEL), roughness=0.4, ior=1.25)
    for a in b.of("background"):
        materials[a.id] = Material([1.0] * 3)
    things = [rays.placed(b.assets, b.poses, b.time(n)) for n in range(2)]
    seen = [b.look(b.camera.size, t) for t in things]
    table = np.logical_and.reduce(
        [(s.owner == rays.SUPPORT) & ~p.covered & s.inside(4) for s, p in zip(seen, b.stills)]
    )
    table = np.flatnonzero(table)
    if len(table) < 200:
        raise Refused("support_not_seen", "too little of the support is free in both windows to tell the lamps from it")
    pictures = [np.maximum(cv2.blur(s.picture, (9, 9)).reshape(-1, 3), 1e-3) for s in b.stills]
    changed = np.abs(np.log(pictures[0][table] / pictures[1][table])).mean(1) > solve.CHANGED
    some = np.arange(0, len(table), max(1, len(table) // POINTS))
    if changed[some].sum() < SHADES:  # small things have small shadows
        shades = np.flatnonzero(changed)
        some = np.union1d(some, shades[:: max(1, len(shades) // SHADES)])
    table = table[some]
    points = seen[0].point.reshape(-1, 3)[table]
    walls = _walls(b, look)
    pictures = [p[table] for p in pictures]
    fixed = {a.id for a in b.of("background", "static")}
    scenery = [x for name in fixed for x in things[0].get(name, ())]
    movers = [[x for name, bodies in t.items() if name not in fixed for x in bodies] for t in things]
    lights, errors = search(points, *pictures, _varnish(b, points, walls), b.camera.T()[:3, 3], movers, scenery, walls,
                            b.target, DISTANCE)  # fmt: skip
    materials["support"] = Material((np.median(pictures[0], axis=0) / LEVEL).tolist(), roughness=0.45, ior=1.5)
    b.spent("search", began)
    return replace(look, materials=materials, lights=lights, textures=None, painted_on={}), errors


def _walls(b: Bench, look: Appearance) -> list[Light]:
    """Flat scenery as lamps with the light that the plate shows there."""
    found, height, width = [], *look.plate.shape[:2]
    for a in b.of("background"):
        corners = mesh.read_obj(b.assets.visual_path(a.id)).vertices
        light = rays.sheet(corners, b.target)
        if light:
            middle, _ = b.camera.project(corners)
            columns = np.clip(np.linspace(*np.sort(middle[:, 0])[[0, -1]], 50), 0, width - 1).astype(int)
            foot = np.clip(middle[:, 1].max(), 1, height).astype(int)
            found.append(replace(light, radiance=np.median(look.plate[:foot, columns], (0, 1)).tolist()))
    return found


def _varnish(b: Bench, points: np.ndarray, walls: Sequence[Light]) -> np.ndarray:
    """(P, 3) what a varnish of index 1.5 on the support mirrors of the walls into the camera."""
    way = points - b.camera.T()[:3, 3]
    way = way * [1, 1, -1] / np.linalg.norm(way, axis=1, keepdims=True)
    out = np.zeros((len(points), 3))
    share = fresnel(1.5, np.degrees(np.arccos(way[:, 2])))
    for wall in walls:
        axes = geom.quat_to_mat(wall.quat)
        reach = ((np.asarray(wall.pos) - points) @ axes[:, 2]) / np.minimum(way @ axes[:, 2], -1e-6)
        at = (points + reach[:, None] * way - wall.pos) @ axes[:, :2]
        shown = (reach > 0) & (np.abs(at) < np.asarray(wall.size) / 2).all(1)
        out[shown] = share[shown, None] * wall.radiance
    return out


# --- one round -----------------------------------------------------------------------------------------


def views(b: Bench, look: Appearance) -> list[solve.View]:
    """Both stills with what every lamp does in them, with plain paints and with black ones, and the empty scene, whose
    picture is the plate."""
    began = time.perf_counter()
    size, drawn, black = b.camera.size, _plain(b, look), _black(b, look)
    out = []
    for n, still in enumerate(b.stills):
        things = rays.placed(b.assets, b.poses, b.time(n))
        seen = b.look(size, things)
        painted, dark = (
            layers(b.assets, b.camera, x, b.poses, b.time(n), samples=SAMPLES, per_light=True, things_only=x is black)
            for x in (drawn, black)
        )
        table = seen.owner == rays.SUPPORT
        trusted = np.where(table, ~still.covered & seen.inside(MARGIN), seen.inside(MARGIN))
        out.append(solve.View(still.picture, seen, things, painted, dark, trusted))
    scenery = {a.id: out[0].things[a.id] for a in b.of("background")}
    empty = [replace(p, lit=p.open, gloss1=p.gloss0) for p in out[0].painted]
    seen = b.look(size, scenery)
    out.append(solve.View(look.plate, seen, scenery, empty, empty, seen.inside(MARGIN)))
    b.spent("draw", began)
    return out


def _with_paint(b: Bench, look: Appearance, paints: dict[str, list[float]]) -> Appearance:
    """The look with one colour for each of these things, all their groups included."""
    materials = {
        name: replace(m, base_color=paints[thing], base_color_texture=None)
        if (thing := name.split("/")[0]) in paints
        else m
        for name, m in look.materials.items()
    }
    return replace(look, materials=materials)


def _plain(b: Bench, look: Appearance) -> Appearance:
    """One paint per thing, nowhere quite black."""
    names = [a.id for a in b.of("dynamic")]
    return _with_paint(b, look, {n: np.maximum(look.materials[n].base_color, FAINTEST).tolist() for n in names})


def _black(b: Bench, look: Appearance) -> Appearance:
    return _with_paint(b, look, {a.id: [0.0] * 3 for a in b.of("dynamic", "driver")})


def relight(b: Bench, look: Appearance, shown: Sequence[solve.View]) -> tuple[Appearance, dict[str, Any]]:
    """The look with the lamps, paints, gloss and sheen that explain both stills best. `shown`: what `views` made of it."""
    began = time.perf_counter()
    drawn = _plain(b, look).materials
    base = np.full((len(b.ids), 3), np.nan)
    for n, a in enumerate(b.assets.items):
        if a.role == "dynamic":
            base[n] = drawn[a.id].base_color
    painted = np.flatnonzero(np.isfinite(base[:, 0]))
    table, faces = solve.table_and_faces(shown, painted)
    if len(table[0].real) < 50:
        raise Refused("support_not_seen", "too little of the support is free in both windows to tell the lamps from it")
    # The scenery was drawn as bright as it was found last time; its unknown is the factor on what the plate shows.
    scenery = b.of("background")
    glow = np.maximum(look.materials[scenery[0].id].base_color, 1e-3) if scenery else np.ones(3)
    for c in (*table, faces):
        c.light[:, -1], c.mirrored[:, -1] = c.light[:, -1] / glow, c.mirrored[:, -1] / glow
    lamps = [x for x in look.lights if x.kind == "area"]
    radiance = np.array([*(x.radiance for x in look.lights), glow])
    start = solve.Look(
        np.array([_place(x, b.target) for x in lamps]).reshape(-1, 4), radiance, np.ones_like(base), 1.0, 1.0
    )
    solids = [[s for bodies in v.things.values() for s in bodies] for v in shown]
    found, errors = solve.solve(table, faces, solids, look.lights, base, start, b.target, DISTANCE, look.camera)
    materials = dict(look.materials)
    for n in painted:
        m = materials[b.ids[n]]
        color = np.clip(base[n] * found.paint[n], 0, 1).tolist()
        materials[b.ids[n]] = replace(m, base_color=color, ior=ior(found.sheen, m.ior, SLANT))
    for a in scenery:
        materials[a.id] = replace(materials[a.id], base_color=found.radiance[-1].tolist())
    for a in b.of("driver"):  # too thin, or of too many paints, to tell anything about the lamps
        rod = solve.sides(shown[:2], np.array([b.ids.index(a.id)]))
        if len(rod.real):
            m = materials[a.id]
            color = m.base_color * solve.paint(rod, found.radiance, found.sheen)
            materials[a.id] = replace(m, base_color=_paint(color), ior=ior(found.sheen, m.ior, SLANT))
    support, color = materials["support"], solve.paint(table[1], found.radiance, found.gloss)
    materials["support"] = replace(support, base_color=_paint(color), ior=ior(found.gloss, support.ior, SLANT))
    lights = _strong(solve.relit(look.lights, found, b.target, DISTANCE), table[1], found.radiance)
    b.spent("solve", began)
    things = {b.ids[n]: levels for n, levels in errors["thing_error_levels"].items()}
    b.one_paint = {name for name, levels in things.items() if levels < ONE_PAINT}
    errors |= {"thing_error_levels": things, "gloss": round(found.gloss, 3), "sheen": round(found.sheen, 3)}
    return replace(look, materials=materials, lights=lights), errors


def _paint(color: np.ndarray) -> list[float]:
    return np.clip(color, 0.001, solve.LIGHTEST).tolist()


def _strong(lights: list[Light], table: solve.Cells, radiance: np.ndarray) -> list[Light]:
    """Without the lamps that hardly count. The sky stays, however dark: it says that the rest of the room is."""
    each = np.einsum("ksc,sc->s", table.light, radiance) / len(table.real)
    return [x for x, light in zip(lights, each) if x.kind == "world" or light > WEAKEST * each.sum()]


def described(b: Bench, look: Appearance) -> list[dict[str, Any]]:
    """The lamps in words that can be checked against a room: directions in degrees, counter-clockwise from +x."""
    return [{"radiance": np.round(x.radiance, 3).tolist()} if x.kind == "world" else
            dict(zip(("azimuth", "height", "half_width", "half_height"), np.degrees(_place(x, b.target)).round(1).tolist()),
                 radiance=np.round(x.radiance, 2).tolist()) for x in look.lights]  # fmt: skip


def _place(light: Light, target: np.ndarray) -> np.ndarray:
    way = np.asarray(light.pos) - target
    distance = np.linalg.norm(way)
    return np.array([np.arctan2(way[1], way[0]) % (2 * np.pi), np.arcsin(way[2] / distance),
                     *np.arctan(np.asarray(light.size) / 2 / distance)])  # fmt: skip


def ior(factor: float, old: float, angle: float) -> float:
    """The refractive index with which a surface mirrors `factor` times as much at this angle, in degrees."""
    want = factor * fresnel(old, angle)
    low, high = 1.0, 3.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if fresnel(middle, angle) < want else (low, middle)
    return round(low, 4)


def fresnel(n: float, angle: float | np.ndarray) -> float | np.ndarray:
    """Share of unpolarized light that a clear varnish of index `n` mirrors at this angle, in degrees."""
    outside = np.cos(np.radians(angle))
    inside = np.sqrt(1 - (np.sin(np.radians(angle)) / n) ** 2)
    across, along = (outside - n * inside) / (outside + n * inside), (n * outside - inside) / (n * outside + inside)
    return (across**2 + along**2) / 2


# --- mirror light that the plate has no room for ---------------------------------------------------------


def bounded(b: Bench, look: Appearance) -> tuple[Appearance, dict[str, float]]:
    """A surface of the plate cannot mirror more light than the plate shows there, whatever its own colour is. One that does
    in the drawing gets a lower refractive index. Also returns, by name, the share of its pixels at which it still does."""
    size = b.small
    surfaces = {n: a.id for n, a in enumerate(b.assets.items) if a.role in ("background", "static")}
    standing = rays.placed(b.assets, b.poses, b.time(0))
    seen = b.look(size, {n: x for n, x in standing.items() if n in surfaces.values()})
    way = b.camera.T()[:3, 3] - seen.point
    angle = np.degrees(np.arccos(np.clip((way * seen.normal).sum(-1) / np.linalg.norm(way, axis=-1), 0.01, 1)))
    plate = cv2.resize(look.plate, size, interpolation=cv2.INTER_AREA)
    movers = [a.id for a in b.of("dynamic", "driver")]
    where = {name: seen.owner == n for n, name in ({rays.SUPPORT: "support"} | surfaces).items()}
    where = {name: here for name, here in where.items() if here.sum() >= FEW}
    # Means over the grain: the pores of a varnished wood mirror less than the mean, and nobody can draw that.
    shown = {name: measure.smooth(plate, here, GRAIN) for name, here in where.items()}
    for last in (False, False, True):
        drawn = layers(b.assets, b.camera, look, b.poses, b.time(0), samples=SAMPLES, size=size, hide=movers)
        light = drawn.gloss0 * lens(look.camera, plate.shape[:2])
        mirrored = {name: measure.smooth(light, here, GRAIN) for name, here in where.items()}
        above = {name: float((mirrored[name] > shown[name]).any(-1)[here].mean()) for name, here in where.items()}
        if last or max(above.values()) <= ABOVE:
            break
        materials = dict(look.materials)
        for name, here in where.items():
            if above[name] > ABOVE:
                room = np.min(shown[name][here] / np.maximum(mirrored[name][here], 1e-6), axis=-1)
                for part in (k for k in materials if k.split("/")[0] == name):
                    materials[part] = replace(materials[part], ior=_index(materials[part].ior, angle[here], room))
        look = replace(look, materials=materials)
    return look, {name: round(share, 4) for name, share in above.items()}


def _index(old: float, angle: np.ndarray, room: np.ndarray) -> float:
    """The refractive index with which all but a small share of the pixels mirror at most `room` times as much as with the old
    one; aims at half of the share that is allowed, because a rough surface mirrors at many angles at once."""
    low, high = 1.0, old
    for _ in range(30):
        middle = (low + high) / 2
        fits = (fresnel(middle, angle) <= room * fresnel(old, angle)).mean() >= 1 - ABOVE / 2
        low, high = (middle, high) if fits else (low, middle)
    return round(low, 4)


# --- paint ---------------------------------------------------------------------------------------------


def repaint(b: Bench, look: Appearance, folder: Path) -> tuple[Appearance, dict[str, Any]]:
    """Textures in `folder` for all things that move: baked from the two stills, or the photograph that a thing came with,
    freed of its light. A clip whose noise stands still has it in these textures, so none is added on top."""
    began = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    materials, notes = dict(look.materials), {}
    photos = _photos(b, look)
    for a in b.of("dynamic"):
        shape = mesh.read_obj(b.assets.visual_path(a.id))
        if a.texture is None and shape.uv is not None:
            skin = paint.skin(shape, TEXTURE)
            plain = np.asarray(materials[a.id].base_color)
            color = paint.bake(skin, a.id, photos, b.camera, look.camera, plain, a.id in b.one_paint)
            materials[a.id] = _textured(materials[a.id], color, skin.side >= 0, folder / f"{a.id}.png")
    look = replace(look, materials=materials, textures=folder)
    for a in b.of("dynamic", "driver"):
        if a.texture is not None:
            look, notes[a.id] = _delight(b, look, a, folder)
    painted = {name.split("/")[0] for name, m in look.materials.items() if m.base_color_texture}
    look = replace(look, painted_on={name: b.assets.mesh_sha256(name) for name in sorted(painted)})
    if look.camera.noise_frozen and all(look.materials[a.id].base_color_texture for a in b.of("dynamic")):
        look = replace(look, camera=replace(look.camera, noise=[0.0, 0.0]))
    b.spent("paint", began)
    return look, notes


def _textured(m: Material, color: np.ndarray, covered: np.ndarray, file: Path) -> Material:
    """`color`: (H, W, 3) linear. A texture takes the place of the base colour, which is its mean."""
    media.write_image(file, np.round(np.clip(geom.linear_to_srgb(color), 0, 1) * 255).astype(np.uint8))
    return replace(m, base_color=color[covered].mean(0).tolist(), base_color_texture=file.name)


def _photos(b: Bench, look: Appearance) -> list[paint.Photo]:
    drawn, black = _plain(b, look), _black(b, look)
    out = []
    for n, still in enumerate(b.stills):
        near = (still.frame, min(still.frame + 5, b.windows[n][1]))  # still pixels repeat: a few frames are enough
        real = measure.still(b.clip, b.masks, near, look.camera, _full_size(b.clip)).picture
        painted, dark = (
            layers(b.assets, b.camera, x, b.poses, b.time(n), samples=2 * SAMPLES, things_only=True)
            for x in (drawn, black)
        )
        things = rays.placed(b.assets, b.poses, b.time(n))
        seen = b.look(b.camera.size, things)
        light = np.full_like(painted.color, np.nan)
        for number, a in enumerate(b.assets.items):
            if a.role == "dynamic":
                here = (seen.owner == number) & (painted.alpha > 0.98)
                light[here] = ((painted.color - dark.color) / np.asarray(drawn.materials[a.id].base_color))[here]
        poses = {a.id: b.poses.at(a.id, b.time(n)) for a in b.of("dynamic") if a.id in things}
        gain = np.float32(b.exposure if n else 1)
        masks = {name: b.mask(name, still.frame) for name in poses}
        out.append(paint.Photo(real / gain, _spread_out(light), dark.color, things, poses, masks))
    return out


def _full_size(clip: Clip) -> tuple[int, int]:
    """The size of the pictures in the file, or the clip's where they are bigger than 4K."""
    film = cv2.VideoCapture(str(clip.video))
    size = int(film.get(cv2.CAP_PROP_FRAME_WIDTH)), int(film.get(cv2.CAP_PROP_FRAME_HEIGHT))
    film.release()
    return size if clip.size[0] <= size[0] <= 3840 else clip.size


def _spread_out(light: np.ndarray) -> np.ndarray:
    """Light on the paint, continued a few pixels over the outline, so that no sample next to it is spoilt."""
    known = np.isfinite(light).all(-1)
    for _ in range(3):
        weight = cv2.blur(known.astype(np.float32), (3, 3))[..., None]
        around = cv2.blur(np.where(known[..., None], light, 0).astype(np.float32), (3, 3)) / np.maximum(weight, 1e-6)
        light = np.where(~known[..., None] & (weight > 0), around, light)
        known |= weight[..., 0] > 0
    return light


def _delight(b: Bench, look: Appearance, a: Asset, folder: Path) -> tuple[Appearance, dict[str, Any]]:
    """The photograph that came with a thing as its paint: one factor per colour channel and group of the mesh takes the light
    out. Its shine is in the photograph already, so it gets no varnish."""
    from ..render import parts

    photo = look.camera.to_linear(media.read_image(b.assets.meshes / a.texture)[..., :3] / 255)
    names = [f"{a.id}/{group}" if group else a.id for group in parts.read(b.assets.visual_path(a.id))]
    everything = np.ones(photo.shape[:2], bool)
    whole = _textured(Material([1.0] * 3, roughness=1.0, ior=1.0), photo, everything, folder / f"{a.id}_photo.png")
    dark = replace(whole, base_color=[0.0] * 3, base_color_texture=None)
    frames = [int(f) for low, high in b.windows for f in np.linspace(low, high - 1, 3)]
    rows: dict[str, list[np.ndarray]] = {n: [] for n in names}
    for frame in frames:
        t = float(b.clip.t[frame])
        real = cv2.resize(b.clip.read(frame, frame + 1)[0], b.small, interpolation=cv2.INTER_AREA) / 255
        real = look.camera.to_linear(real) / np.float32(b.brightness(frame))
        shown = {}
        for lit in names:  # one group at a time shows its picture, the others are black
            made = {n: whole if n == lit else dark for n in names}
            shown[lit] = layers(b.assets, b.camera, replace(look, materials=look.materials | made), b.poses, t,
                                samples=SAMPLES, size=b.small, things_only=True)  # fmt: skip
        # Only where the thing itself is seen: what it throws back at the others is lit by the photograph, too.
        inside = cv2.resize(b.mask(a.id, frame).astype(np.float32), b.small, interpolation=cv2.INTER_AREA) > 0.99
        total = sum(x.color for x in shown.values()).sum(-1)
        for n, x in shown.items():
            here = inside & (x.alpha > 0.99) & (x.color.sum(-1) > 0.9 * total)
            if here.sum() >= 20:
                rows[n].append(np.median(x.color[here], axis=0) / np.maximum(np.median(real[here], axis=0), 1e-4))
    materials, notes = dict(look.materials), {}
    for n in names:
        if not rows[n]:
            raise Refused("thing_not_seen", f"no frame shows enough of {n} to tell its paint")
        light = np.median(rows[n], axis=0)
        file = folder / f"{n.replace('/', '_')}.png"
        materials[n] = _textured(whole, np.clip(photo / np.maximum(light, 1e-3), 0, 1), everything, file)
        notes[n] = np.round(light, 3).tolist()
    materials[a.id] = replace(materials[names[0]])
    (folder / whole.base_color_texture).unlink()
    return replace(look, materials=materials), notes


# --- plate ---------------------------------------------------------------------------------------------


def scrub(b: Bench, look: Appearance, count: int) -> tuple[Appearance, dict[str, Any]]:
    """The look with a plate from which shadows and reflections of the things are gone, from `count` frames per window. A plate from before any of
    them came in, or after all had gone, has none."""
    began = time.perf_counter()
    frames = [int(f) for low, high in b.windows for f in np.linspace(low, high - 1, count)]
    rows = {int(f): n for n, f in enumerate(b.masks.frames)}
    missing = sorted(set(frames) - set(rows))
    if missing:
        raise Refused("frame_without_mask", f"{missing}: the plate cannot be cleaned with frames nobody segmented")
    covered = [b.masks.mask(name) for name in b.masks.ids("dynamic", "driver")]
    (begin, end), seen = b.windows[1], np.logical_or.reduce([mask.any((1, 2)) for mask in covered])
    if not seen[b.masks.frames < end].any() or not seen[b.masks.frames >= begin].any():
        return look, {}

    def shots():
        for n in frames:
            now = layers(b.assets, b.camera, look, b.poses, float(b.clip.t[n]), samples=SAMPLES, size=b.small)
            now = replace(
                now, **{k: cv2.resize(v, b.camera.size, interpolation=cv2.INTER_LINEAR) for k, v in vars(now).items()}
            )
            hidden = np.logical_or.reduce([now.alpha > 0.01, *(m[rows[n]] for m in covered)])
            real = look.camera.to_linear(b.clip.read(n, n + 1)[0] / 255)
            yield (
                real / np.float32(b.brightness(n)),
                measure.grown(hidden, measure.GROWN),
                now,
            )

    groups = [n // count for n in range(len(frames))]
    plate, seen, differ = clean.plate(shots(), look, groups)
    b.spent("clean", began)
    return replace(look, plate=plate, plate_count=seen), {"plate_halves_differ_levels": differ}
