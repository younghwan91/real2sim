"""Table, wall and all else that stands still as painted things of the scene, instead of pixels of the video.

    paint = fit_paint(assets, camera, look, rollout)
    now = layers(assets, any_camera, look, rollout, t, paint=paint)
    picture = finish(now, without_plate(now, look), seed)

The paint is what a surface needs to look as in the plate under the lamps of `look`. It is thrown onto the surfaces from the
place of the plate's camera, so it is as sharp as the plate, has the blur of the real lens already, and keeps the grain of
the wood: only light goes through the denoiser. A camera in another place also sees what the plate's camera did not, behind
the things that stand there and beside the picture. There each surface goes on as it is next to it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cached_property

import cv2
import numpy as np

from ..contract import Appearance, Assets, Camera, Refused
from ..contract.look import Layers, lens
from .layers import Bare, Motion, Scene, _scene, studio
from .quilt import laid

RANGE = (0.001, 0.95)  # darkest and brightest colour
DULL = 0.01  # least share of the mirrored light; at 0 the renderer could not tell what light there is to mirror
TURNS = 2  # corrections of the paint, each from a picture of the empty scene
BEYOND = (0.4, 0.25)  # so many widths and heights of the picture the paint goes on beyond each of its borders
RIM = 5  # px beside an outline where the lens has mixed two surfaces
EVEN = 6.0  # px: the grain of a surface is what a blur this wide takes away


@dataclass
class Paint:
    """Pictures on the grid of the plate. Below 1, `shine` says that lamps and material mirror more light than the plate has
    there; `rest` above 0, that the lamps leave the place too dark for any colour."""

    camera: Camera  # the one that saw the plate
    color: np.ndarray  # (H, W, 3) base colour
    shine: np.ndarray  # (H, W) factor on the mirrored light
    rest: np.ndarray  # (H, W, 3) light the surface gives off by itself
    shows: np.ndarray  # (H, W) which part a pixel shows, counted from 1 as in `parts`; 0: none
    parts: list[str]
    off: float  # levels rms, the empty scene drawn with this paint against the plate

    def seen_from(self, camera: Camera) -> tuple[Camera, dict[str, dict[str, np.ndarray]]]:
        """The camera from which the paint is thrown when `camera` looks, and `color`, `shine` and `rest` of each part."""
        if np.array_equal(camera.T(), self.camera.T()):  # nothing else comes into view
            own = {"color": self.color, "shine": self.shine, "rest": self.rest}
            return self.camera, {name: own for name in self.parts}
        return self.whole

    @cached_property
    def whole(self) -> tuple[Camera, dict[str, dict[str, np.ndarray]]]:
        """The same for a camera in another place: every part as if nothing stood in front of it, also beyond the picture."""
        width, height = self.camera.size
        aside, above = round(BEYOND[0] * width), round(BEYOND[1] * height)
        K = self.camera.K + np.array([[0, 0, aside], [0, 0, above], [0, 0, 0]])
        camera = replace(self.camera, size=(width + 2 * aside, height + 2 * above), K=K)
        wider = ((above, above), (aside, aside))
        look = np.concatenate([self.color, self.shine[..., None], self.rest], -1)
        look = np.pad(look, (*wider, (0, 0))).astype(np.float32)
        rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RIM + 1, 2 * RIM + 1))
        parts = {}
        for number, name in enumerate(self.parts, 1):
            seen = (self.shows == number).astype(np.uint8)
            clear = next((x for x in (cv2.erode(seen, rim), seen) if x.any()), np.ones_like(seen))
            known = np.pad(clear, wider) > 0
            even = _continued(look, known)
            full = np.where(known[..., None], look, even)
            color = _grained(full[..., :3], even[..., :3], known, camera) if name == "support" else full[..., :3]
            parts[name] = {"color": color, "shine": full[..., 3], "rest": full[..., 4:]}
        return camera, parts


def _continued(look: np.ndarray, known: np.ndarray) -> np.ndarray:
    """The even part of `look` (H, W, C), given where `known` (H, W): there the mean over the known pixels around, elsewhere
    that of the nearest known place, the softer the farther away it is."""
    weight = cv2.GaussianBlur(known.astype(np.float32), (0, 0), EVEN)[..., None]
    out = cv2.GaussianBlur(look * known[..., None], (0, 0), EVEN) / np.maximum(weight, 1e-3)
    away = (~known).astype(np.uint8)
    away, label = cv2.distanceTransformWithLabels(away, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    place = np.zeros((label.max() + 1, 2), int)
    place[label[known]] = np.argwhere(known)
    out = out[tuple(np.moveaxis(place[label], -1, 0))]
    for width in (17, 33, 65, 129):
        soft = cv2.blur(cv2.blur(out, (width, width)), (width, width))
        out = out + np.clip(away / width - 0.5, 0, 1)[..., None] * (soft - out)
    return out


def _grained(color: np.ndarray, even: np.ndarray, known: np.ndarray, camera: Camera) -> np.ndarray:
    """`color` (H, W, 3) of the plane z = 0, given where `known`, with `even` its even part: the grain goes on as far away as
    the farthest place that is known."""
    y, x = np.indices(known.shape) + 0.5
    rays = np.stack([x, y, np.ones_like(x)], -1) @ (camera.T()[:3, :3] @ np.linalg.inv(camera.K)).T
    far = np.where(rays[..., 2] < 0, 1 / np.maximum(-rays[..., 2], 1e-6), np.inf)
    even = np.maximum(even, RANGE[0])
    return np.clip(even * laid(color / even, known, far <= far[known].max(), camera), *RANGE)


def fit_paint(assets: Assets, camera: Camera, look: Appearance, motion: Motion, *, samples: int = 64) -> Paint:
    """`camera` is the one of the plate. `samples` as in the pictures to come: the light then has the same small errors, and
    the paint makes up for them."""
    paint, bare = painted(lambda paint: _scene(assets, camera, look, motion, paint=paint), camera, look, samples)
    nothing = (bare.surface < 0.99).mean()
    if nothing > 1e-3:
        raise Refused("no_background", f"{nothing:.1%} of the picture shows nothing that has a shape")
    return paint


def painted(
    scene: Callable[[Paint | None], Scene], camera: Camera, look: Appearance, samples: int
) -> tuple[Paint, Bare]:
    """The paint with which the surfaces of `scene`, a function of their paint, look as in the plate, and the light that they are then in.
    Where a picture shows no surface the paint means nothing."""
    room, glass = studio(), lens(look.camera, look.plate.shape[:2])
    plate = look.plate / glass

    def light_on(paint: Paint) -> Bare:
        now = scene(paint)
        room.load(now)
        room.shine(now.lamps, 1.0)
        return room.bare_light(now, samples)

    parts = [part["name"] for part in scene(None).parts if part["plate"]]
    white, nowhere = np.ones(plate.shape[:2], np.float32), np.zeros(plate.shape[:2], np.uint8)
    paint = Paint(camera, np.clip(plate, *RANGE), white, np.zeros_like(plate), nowhere, parts, np.nan)
    bare = light_on(paint)
    for _ in range(TURNS):
        paint = _mixed(paint, bare, plate)
        bare = light_on(paint)
    drawn = bare.scattered * bare.color + bare.rest + bare.mirrored * bare.mirror
    off = (look.camera.to_display(drawn * glass) - look.camera.to_display(look.plate))[bare.surface > 0.99]
    return replace(paint, shows=bare.shows, off=255 * float(np.sqrt(np.mean(off**2)))), bare


def _mixed(paint: Paint, bare: Bare, plate: np.ndarray) -> Paint:
    """A better paint, from the light that `paint` was seen in."""
    left = bare.color / paint.color  # what the mirror leaves of the light to scatter
    mirrored = bare.mirrored * bare.mirror / paint.shine[..., None]
    shine = np.clip(((plate - RANGE[0] * bare.scattered * left) / np.maximum(mirrored, 1e-6)).min(-1), DULL, 1)
    white = bare.scattered * (1 - (1 - left) * (shine / paint.shine)[..., None])
    matte = plate - mirrored * shine[..., None]
    color = np.clip(matte / np.maximum(white, 1e-3), *RANGE)
    return replace(paint, color=color, shine=shine, rest=np.maximum(matte - white * color, 0))


def without_plate(now: Layers, look: Appearance) -> Appearance:
    """`look` for a picture that was drawn with paint: the drawn empty scene in the place of the plate."""
    return replace(look, plate=(now.open + now.gloss0) * lens(look.camera, now.alpha.shape))
