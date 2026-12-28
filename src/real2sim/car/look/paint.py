"""What the car is painted with, read off the film before the first touch.

The paint is a mirror as well: a picture of it, laid on the car, would freeze the lamps in it. So the car is drawn as it rolls past the
camera, under the lamps of the hall, in trial materials: under clear coat it is black one time, white one time, and of rough metal one time.
The light that the film shows on the paint is that of the coat plus some share of what the other two add, times the colour of the paint.
Stickers and wheels get pictures: what the film shows of them, joined from all pictures, over the light that fell on the white car.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ...contract import Appearance, Camera, Impact, Light, Material, Refused, geom
from ...contract.look import blur, lens
from . import film
from .skin import BELOW
from .worn import Worn

if TYPE_CHECKING:
    from ...render import Paint

TEXEL = 0.0015  # m, of a sticker's picture
SPRAY = 0.002  # m, of the picture of the car from below
DIM = 0.12  # share of the usual light below which a place in a cavity does not tell its colour
FAINT = 0.35  # share below which the computed light is not believed: it is taken for so much, and the colour gets rather too dark
VEIL = 0.3  # share of the light that a pane may take before what lies behind it is not read
SMALL = 0.004  # m^2 that a material must show there to get a picture
WHEELS = 1024  # texels along the picture of the four wheels
PAPER = 0.85  # what white paper sends back
FULL = 0.80  # share of the most that a channel can hold from which on it may have been more
METAL = 0.48  # roughness of the metallic share of the paint: of 0.28 to 0.6 the one that explains the doors of the first film best
SHARES = np.linspace(0, 1, 11)  # metallic shares that are tried
PLAIN = (
    "black",
    "black_film",
    "plate",
    "silver",
)  # one even colour each, taken from the film when it shows enough of them
FEW = 150  # pixels
SQUARE = 0.8  # cosine of the angle at which the paint is seen; beyond it the hall behind the camera is mirrored more than its colour shows
CLEAR = {"coat": 1.0, "coat_roughness": 0.02}
TRIALS = {
    "chalk": Material([0.5] * 3, roughness=1.0, ior=1.0),
    "coat": Material([0.0] * 3, roughness=1.0, ior=1.0, **CLEAR),
    "white": Material([0.5] * 3, roughness=1.0, ior=1.0, **CLEAR),
    # Dark, because light that a bright one throws from grain to grain is not in proportion to its colour
    "metal": Material([0.1] * 3, roughness=METAL, metallic=1.0, **CLEAR),
}
Draw = Callable[
    [Appearance, float], tuple[np.ndarray, np.ndarray]
]  # look, s after the touch -> light (H, W, 3), cover (H, W)


class Studio:
    """The car on its way past the camera before the touch: what the film shows, and what the renderer makes of trial materials."""

    def __init__(
        self,
        worn: Worn,
        impact: Impact,
        camera: Camera,
        look: Appearance,
        numbers: np.ndarray,
        pictures: np.ndarray,
        samples: int,
    ) -> None:
        """`pictures` (N, H, W, 3) uint8: these `numbers` (N,) of the film, all from before the touch."""
        self.worn, self.impact, self.camera, self.look, self.samples = worn, impact, camera, look, samples
        self.times = impact.since(camera.t[numbers])
        gains = (
            np.asarray(look.camera.gain_t, np.float32)[numbers]
            if look.camera.gain_t
            else np.ones((len(numbers), 3), np.float32)
        )
        shown = (
            look.camera.to_linear(p.astype(np.float32) / 255) / gain for p, gain in zip(pictures, gains, strict=True)
        )
        if look.front is not None:  # haze and seams of the pane that the camera looks through
            shown = ((light - look.front[..., :3]) / np.maximum(1 - look.front[..., 3:], 0.1) for light in shown)
        self.pictures = [np.maximum(light, 0).astype(np.float32) for light in shown]
        self.places = [worn.surface(float(t)) for t in self.times]

    def draw(self, look: Appearance, t: float, floor: Paint | None = None) -> np.ndarray:
        """(H, W, 3) light of the car alone, as sharp as the film."""
        from ...render.crash import crash_layers

        now = crash_layers(self.worn, self.impact, self.camera, look, t, samples=self.samples, things_only=True, paint=floor,
                           size=tuple(s // 2 for s in self.camera.size))  # fmt: skip
        p = self.look.camera
        light = blur(now.color * lens(p, now.alpha.shape), p.psf_px / 2)
        return cv2.resize(light, self.camera.size, interpolation=cv2.INTER_LINEAR)

    @cached_property
    def floor(self) -> Paint | None:
        """What floor and wall are painted with; the lower half of the car mirrors them."""
        from ...render.crash import floor_paint

        return floor_paint(self.worn, self.impact, self.camera, self.look, samples=self.samples)

    def trial(self, name: str, t: float) -> np.ndarray:
        """The car with everything that the camera sees from outside in one trial material; what lies behind glass stays as it is. Where the
        paint shows its coat alone, the plain materials show their own sheen alone."""
        kept = ("support", "obstacle") if self.below else INSIDE
        its = {
            key: m if m.clear or key.removeprefix("car/") in kept else TRIALS[name]
            for key, m in self.look.materials.items()
        }
        if name == "coat":
            plain = [key for key in its if key.removeprefix("car/") in PLAIN]
            its |= {key: replace(self.look.materials[key], base_color=[0.0] * 3) for key in plain}
        return self.draw(replace(self.look, materials=its), t, self.floor)

    def trials(self, t: float) -> dict[str, np.ndarray]:
        """The light of all trial materials: that of the coat, and what the others send back under it for a colour of 1."""
        light = {name: self.trial(name, t) for name in TRIALS}
        return light | {
            name: (light[name] - under) / TRIALS[name].base_color[0]
            for name, under in (("chalk", 0.0), ("white", light["coat"]), ("metal", light["coat"]))
        }

    @property
    def below(self) -> bool:
        """Whether the camera looks up through a floor of glass."""
        return self.camera.T()[2, 3] < 0

    def square(self, t: float) -> np.ndarray:
        """(H, W) the cosine of the angle at which the camera sees each place: how bright chalk is under a sun behind the camera."""
        turn = geom.mat_to_quat(
            self.camera.T()[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        )  # a sun shines along its -z, a camera looks along +z
        sun = Light("sun", [1 / (np.pi * np.sin(0.005) ** 2) * np.pi] * 3, quat=turn.tolist(), size=[0.01, 0.0])
        chalk = {key: TRIALS["chalk"] for key in self.look.materials}
        return self.draw(replace(self.look, materials=chalk, lights=[sun]), t).mean(-1) / TRIALS["chalk"].base_color[0]

    def names(self, t: float) -> np.ndarray:
        """(H, W) the row of the material in `Skin.groups` that a pixel and all around it show, -1 where there are several or none."""
        groups = self.worn.skin.groups
        codes = np.stack(np.unravel_index(np.arange(len(groups)) + 1, (4, 4, 4)), 1) / 3.0
        dark = {key: Material([0.0, 0.0, 0.0], roughness=1.0, ior=1.0) for key in self.look.materials}
        dark |= {
            f"car/{g}": Material([0.0, 0.0, 0.0], roughness=1.0, ior=1.0, glow=c.tolist())
            for g, c in zip(groups, codes)
        }
        light = self.draw(
            replace(self.look, materials=dark, lights=[], camera=replace(self.look.camera, psf_px=0.0)), t
        )
        off = np.linalg.norm(light[..., None, :] - codes, axis=-1)
        name = np.where(off.min(-1) < 0.03, off.argmin(-1), -1).astype(np.int16)
        around = np.ones((5, 5), np.uint8)
        same = cv2.erode(name, around) == cv2.dilate(name, around)
        return np.where(same, name, -1)


INSIDE = ("seat", "dash", "trim_light", "headliner", "paint_inner", "steel", "engine", "floor", "suspension", "subframe", "black_plastic",
          "lamp_body", "lamp_rear", "brake", "support", "obstacle")  # fmt: skip


def beside(studio: Studio, folder: Path, when: Iterable[int]) -> tuple[dict[str, Material], dict[str, object], float]:
    """What a camera beside the car tells: materials, their pictures in `folder`, what is to be noted, and by how much the lamps are brighter
    than the look has them. `when`: the pictures that are compared with trial drawings."""
    groups, look = studio.worn.skin.groups, studio.look
    drawn = [studio.trials(t) | {"name": studio.names(t), "square": studio.square(t), "film": studio.pictures[n]}
             for n, t in zip(when, studio.times[when].tolist())]  # fmt: skip
    found, notes = {}, {}

    def of(group: str, which: Callable[[dict], np.ndarray] = lambda d: True) -> dict[str, np.ndarray]:
        """The light of all pixels of a material, (P, 3) each."""
        rows = [(d["name"] == groups.index(group)) & which(d) for d in drawn] if group in groups else []
        return {
            k: np.concatenate([d[k][r] for d, r in zip(drawn, rows)] or [np.zeros((0, 3))]) for k in ("film", *TRIALS)
        }

    held = _held(look)
    its = of("paint", lambda d: _dull(d["film"], d["coat"]) & (d["square"] > SQUARE))
    if len(its["film"]) < FEW:
        raise Refused("no_paint", "the film shows too little of the paint without a lamp in it")
    color, share, off = mixed(its["film"], its["white"], its["coat"], its["metal"])
    found["car/paint"] = replace(look.materials["car/paint"], base_color=color.tolist(), metallic=float(share))
    notes |= {"paint": color.round(4).tolist(), "metallic": round(float(share), 2), "paint_off": round(off, 3)}
    for group in PLAIN:
        its = of(group)
        if len(its["film"]) > FEW:
            plain = look.materials[f"car/{group}"]
            back = (1 - plain.metallic) * its["chalk"] + plain.metallic * its["metal"]
            ratio = np.median((its["film"] - its["coat"]) / np.maximum(back, 0.05), 0)
            found[f"car/{group}"] = replace(plain, base_color=np.clip(ratio, 0.001, PAPER).tolist())
    chalk = np.median([d["chalk"] for d in drawn], 0)
    for group in groups:
        if group.startswith("sticker_"):
            _save(folder / f"{group}.png", sticker(studio, group, drawn, list(when), held))
            found[f"car/{group}"] = replace(look.materials[f"car/{group}"], base_color_texture=f"{group}.png")
    if {"rim", "tyre"} <= set(groups):
        _save(folder / "wheels.png", wheels(studio, chalk))
        found |= {
            f"car/{g}": replace(look.materials[f"car/{g}"], base_color_texture="wheels.png") for g in ("rim", "tyre")
        }
    return found, notes, 1.0


def underneath(
    studio: Studio, folder: Path, when: Iterable[int]
) -> tuple[dict[str, Material], dict[str, object], float]:
    """What a camera below the car tells, as `beside`: a picture for every material that one sees from there. All sheets are read as one map,
    as the camera sees them, and the map is divided among the materials; where one hides another, the hidden one goes on as it is beside
    that place."""
    skin, look = studio.worn.skin, studio.look
    shape = tuple(round(m / SPRAY) for m in (BELOW[3] - BELOW[2], BELOW[1] - BELOW[0]))
    plain = lambda g: not g.startswith("sticker_") and g not in ("rim", "tyre") and not look.materials[f"car/{g}"].clear
    groups = [g for g in skin.groups if plain(g)]
    shown = film.chart(skin, groups, shape, toward=(0.0, 0.0, -1.0))
    light, known = _joined_below(studio, shown)
    white = np.zeros_like(light)
    chalk = [
        film.seen(shown, skin, studio.places[n], studio.camera, studio.trial("chalk", float(studio.times[n])))
        for n in when
    ]
    white[shown.triangle >= 0] = np.median(chalk, 0) / TRIALS["chalk"].base_color[0]
    usual = np.median(white[known].mean(-1))
    its = known & (white.mean(-1) > DIM * usual)
    share = _paper(light, np.maximum(_filled(white, known), FAINT * usual), _held(look))
    brighter = _brighter(share[its])
    share /= brighter
    found = {}
    for group in groups:
        own = its & (np.append(skin.group, -1)[shown.triangle] == skin.groups.index(group))
        if own.sum() * SPRAY**2 > SMALL:
            _save(folder / f"below_{group}.png", _possible(_filled(share, own)))
            # What it mirrors is in the picture already
            found[f"car/{group}"] = replace(look.materials[f"car/{group}"], base_color_texture=f"below_{group}.png",
                                            base_color=share[own].mean(0).tolist(), ior=1.0, metallic=0.0, coat=0.0)  # fmt: skip
    notes = {"seen_from_below_m2": round(float(known.sum() * SPRAY**2), 2), "brighter": round(brighter, 2),
             "painted": sorted(k.removeprefix("car/") for k in found)}  # fmt: skip
    return found, notes, brighter


def _joined_below(studio: Studio, shown: film.Chart) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) the light of all that the film shows of these texels, joined, the blur undone; and (H, W) bool, which it shows."""
    skin, camera, p = studio.worn.skin, studio.camera, studio.look.camera
    on, front = shown.triangle >= 0, studio.look.front
    corners = studio.places[0][skin.faces[shown.triangle[on]]]
    faces = (_normals(corners) * (camera.T()[:3, 3] - corners[:, 0])).sum(1) > 0
    light, count = np.zeros((*on.shape, 3), np.float32), np.zeros(on.shape, np.float32)
    for places, picture in zip(studio.places, studio.pictures, strict=True):
        at, depth = camera.project(shown.places(places[skin.faces].astype(np.float64)))
        free = faces & (depth > 0.1) & (at > 3).all(1) & (at < np.array(camera.size) - 3).all(1)
        if front is not None:
            free &= film.read(front[..., 3:].astype(np.float32), at)[:, 0] < VEIL
        light[on] += np.where(free[:, None], film.read(picture, at), 0)
        count[on] += free
    whole = _filled(light / np.maximum(count, 1)[..., None], count > 0)
    pixel = float(np.median(depth) / camera.K[0, 0])
    kernels = film.blur_of(studio.impact.speed.value * p.shutter_s / SPRAY, p.psf_px * pixel / SPRAY, pixel / SPRAY)
    return film.sharpened(whole, *kernels, most=1.15 * whole.max((0, 1))), count > 0


def _filled(picture: np.ndarray, known: np.ndarray) -> np.ndarray:
    """A picture (H, W, 3) that is known at some places: elsewhere the mean of what is known around, the nearer the more."""
    if known.all() or min(known.shape) < 2:
        return picture
    weight = known.astype(np.float32)[..., None]
    half = ((known.shape[1] + 1) // 2, (known.shape[0] + 1) // 2)
    sums, weights = (cv2.resize(x, half, interpolation=cv2.INTER_AREA) for x in (picture * weight, weight))
    coarse = _filled(sums / np.maximum(weights[..., None], 1e-6), weights > 1e-6) if weights.any() else sums
    return np.where(
        known[..., None], picture, cv2.resize(coarse, known.shape[::-1], interpolation=cv2.INTER_LINEAR)
    ).astype(np.float32)


def mixed(shown: np.ndarray, white: np.ndarray, coat: np.ndarray, metal: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The colour (3,) of a paint and its metallic share, from the light (P, 3) that the film shows and that of the trials: the coat's light plus
    colour x ((1 - share) x white + share x metal). And how far off that is, as a share of the light. Places that differ much, because a
    lamp is mirrored a little beside where it is in the film, count little."""
    best = None
    for share in SHARES:
        base, rest = (1 - share) * white + share * metal, shown - coat
        weight = np.ones_like(rest)
        for _ in range(8):
            color = (weight * base * rest).sum(0) / np.maximum((weight * base**2).sum(0), 1e-12)
            wrong = rest - base * color
            spread = 1.48 * np.median(np.abs(wrong), 0) + 1e-6
            weight = 1 / (1 + (wrong / (2 * spread)) ** 2)
        off = float(spread.sum() / np.median(shown, 0).sum())
        if best is None or off < best[2]:
            best = np.clip(color, 0.0005, PAPER), float(share), off
    return best


def sticker(
    studio: Studio, group: str, drawn: list[dict], when: list[int], held: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """(H, W, 3) the picture of a sticker: all that the film shows with this picture, joined, the blur undone, over the light on it."""
    skin, camera, p = studio.worn.skin, studio.camera, studio.look.camera
    metres = _per_picture(skin, group)
    shape = tuple(int(np.clip(round(m / TEXEL), 16, 4000)) for m in metres[::-1])
    inner = np.s_[film.MARGIN : -film.MARGIN, film.MARGIN : -film.MARGIN]
    views, lights = [], []
    for rows in film.stickers(skin, group):
        seen = [n for n, places in enumerate(studio.places) if _in_view(camera, places[rows])]
        if len(seen) >= 5 and _facing(studio, group, rows, seen[0]):
            views.append(
                film.joined(
                    film.laid_flat(
                        skin, rows, shape, [studio.places[n] for n in seen], camera, [studio.pictures[n] for n in seen]
                    )
                )
            )
            near = [(d, n) for d, n in zip(drawn, when) if n in seen] or [(drawn[0], when[0])]
            fallen = [film.laid_flat(skin, rows, shape, [studio.places[n]], camera, [d["chalk"]])[0] for d, n in near]
            lights.append(cv2.GaussianBlur(np.median(fallen, 0).astype(np.float32), (0, 0), film.MARGIN / 3))
    if not views:
        return np.full((*shape, 3), 0.5, np.float32)
    texel = np.array(metres) / shape[::-1]
    pixel = _metres_per_pixel(studio, group)
    kernels = film.blur_of(
        studio.impact.speed.value * p.shutter_s / texel[0], p.psf_px * pixel / texel.mean(), pixel / texel.mean()
    )
    sharp = [film.sharpened(view, *kernels, most=1.15 * view.max((0, 1))) for view in views]
    # Lamps that are mirrored in one of them are not in the others: the middle one of all
    shown = np.median([_paper(s[inner], np.maximum(light[inner], 0.05), held) for s, light in zip(sharp, lights)], 0)
    return _possible(shown)


def wheels(studio: Studio, chalk: np.ndarray) -> np.ndarray:
    """(WHEELS, WHEELS, 3) tyres and rims, turned back in every picture. Lamps glide over them and are left out: of all pictures the darker
    ones count. A wheel that the film does not show looks like the one before it on the other side."""
    skin = studio.worn.skin
    shown = film.chart(skin, ["rim", "tyre"], (WHEELS, WHEELS))
    on = shown.triangle >= 0
    normal = _normals(studio.places[0][skin.faces[shown.triangle[on]]])
    toward = studio.camera.T()[:3, 3] - studio.places[0][skin.faces[shown.triangle[on]][:, 0]]
    faces = (normal * toward).sum(1) > 0
    views = np.stack(
        [
            film.seen(shown, skin, places, studio.camera, picture)
            for places, picture in zip(studio.places, studio.pictures)
        ]
    )
    light = film.seen(
        shown, skin, studio.places[len(studio.places) // 2], studio.camera, cv2.GaussianBlur(chalk, (0, 0), 6)
    )
    color = np.percentile(views, 35, axis=0) / np.maximum(light, 0.2)
    out = np.zeros((WHEELS, WHEELS, 3), np.float32)
    out[on] = np.where(faces[:, None], np.clip(color, 0.0005, PAPER), 0)
    half = WHEELS // 2
    for row, column in (
        (slice(half, None), slice(0, half)),
        (slice(half, None), slice(half, None)),
    ):  # front and rear, the film's side below
        out[:half][:, column] = out[row, column]
    return np.where(out > 0, out, 0.002)


def _paper(light: np.ndarray, white: np.ndarray, held: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """The share of the light that comes back. A channel that was full may have been more: the nearer it is to the most that it can hold, the
    more it goes with the colour beside it in the spectrum, green for red and blue. When all three were full it was white."""
    share = light / white
    full = np.clip((held(light) - FULL) / (1 - FULL), 0, 1)
    red, green, blue = np.moveaxis(share, -1, 0)
    beside = np.stack([green, (red + blue) / 2, green], -1)
    beside = np.where(full.min(-1, keepdims=True) > 0.5, np.maximum(beside, PAPER), beside)
    return share + full * np.maximum(beside - share, 0)


def _brighter(share: np.ndarray) -> float:
    """By how much the lamps have to be brighter than computed, so that nothing of what is seen (P, 3) sends back more than white paper."""
    return max(1.0, float(np.percentile(share.max(-1), 98)) / PAPER)


def _possible(share: np.ndarray) -> np.ndarray:
    """What would send back more than white paper does was lit better than computed: it gets darker as a whole and keeps its hue."""
    return np.maximum(share * np.minimum(PAPER / np.maximum(share.max(-1, keepdims=True), PAPER), 1), 0.001)


def _held(look: Appearance) -> Callable[[np.ndarray], np.ndarray]:
    """What a light takes of the most that each channel of the camera can hold."""
    limit = np.asarray(look.camera.limit or [1.0, 1.0, 1.0], np.float32)
    return lambda light: look.camera.recorded(light.astype(np.float32)) / limit


def _dull(shown: np.ndarray, coat: np.ndarray) -> np.ndarray:
    """(H, W) bool: no lamp is mirrored here or beside it, neither in the film nor in the drawing."""
    lit = (shown.min(-1) > 0.12) | (coat.max(-1) > 0.05)
    return cv2.dilate(lit.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0


def _per_picture(skin, group: str) -> tuple[float, float]:
    """m that the picture of a sticker covers, along and up."""
    rows = np.unique(skin.faces[skin.group == skin.groups.index(group)])
    its = film.stickers(skin, group)[0] if len(rows) else rows
    along, up, _ = np.linalg.lstsq(np.c_[skin.uv[its], np.ones(len(its))], skin.rest[its], rcond=None)[0]
    return float(np.linalg.norm(along)), float(np.linalg.norm(up))


def _metres_per_pixel(studio: Studio, group: str) -> float:
    skin = studio.worn.skin
    rows = film.stickers(skin, group)[0]
    _, depth = studio.camera.project(studio.places[0][rows].astype(np.float64))
    return float(depth.mean() / studio.camera.K[0, 0])


def _in_view(camera: Camera, places: np.ndarray) -> bool:
    at, depth = camera.project(places.astype(np.float64))
    return bool((depth > 0.1).all() and (at > 2).all() and (at < np.array(camera.size) - 2).all())


def _facing(studio: Studio, group: str, rows: np.ndarray, picture: int) -> bool:
    """Whether the camera sees these stickers from their front and at no small angle."""
    skin, places = studio.worn.skin, studio.places[picture].astype(np.float64)
    faces = skin.faces[skin.group == skin.groups.index(group)]
    faces = faces[np.isin(faces[:, 0], rows)]
    normal, toward = _normals(places[faces]).sum(0), studio.camera.T()[:3, 3] - places[rows].mean(0)
    return bool(normal @ toward > 0.5 * np.linalg.norm(normal) * np.linalg.norm(toward))


def _normals(corners: np.ndarray) -> np.ndarray:
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def _save(path: Path, picture: np.ndarray) -> None:
    levels = np.round(255 * np.clip(geom.linear_to_srgb(picture), 0, 1)).astype(np.uint8)
    cv2.imwrite(str(path), levels[..., ::-1])
