"""Table, wall and all else that stands still as painted things of the scene, instead of pixels of the video.

    paint = fit_paint(assets, camera, look, rollout)
    now = layers(assets, any_camera, look, rollout, t, paint=paint)
    picture = finish(now, without_plate(now, look), seed)

The paint is what a surface needs to look as in the plate under the lamps of `look`. It is thrown onto the surfaces from the
place of the plate's camera, so it is as sharp as the plate, has the blur of the real lens already, and keeps the grain of
the wood: only light goes through the denoiser. What that camera did not see gets the paint of what hid it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..contract import Appearance, Assets, Camera, Refused
from ..contract.look import Layers, lens
from .layers import Bare, Motion, _scene, studio

RANGE = (0.001, 0.95)  # darkest and brightest colour
DULL = 0.01  # least share of the mirrored light; at 0 the renderer could not tell what light there is to mirror
TURNS = 2  # corrections of the paint, each from a picture of the empty scene


@dataclass
class Paint:
    """Pictures on the grid of the plate. Below 1, `shine` says that lamps and material mirror more light than the plate has
    there; `rest` above 0, that the lamps leave the place too dark for any colour."""

    camera: Camera  # the one that saw the plate
    color: np.ndarray  # (H, W, 3) base colour
    shine: np.ndarray  # (H, W) factor on the mirrored light
    rest: np.ndarray  # (H, W, 3) light the surface gives off by itself
    off: float  # levels rms, the empty scene drawn with this paint against the plate


def fit_paint(assets: Assets, camera: Camera, look: Appearance, motion: Motion, *, samples: int = 64) -> Paint:
    """`camera` is the one of the plate. `samples` as in the pictures to come: the light then has the same small errors, and
    the paint makes up for them."""
    room, glass = studio(), lens(look.camera, look.plate.shape[:2])
    plate = look.plate / glass

    def light_on(paint: Paint) -> Bare:
        scene = _scene(assets, camera, look, motion, paint=paint)
        room.load(scene)
        room.shine(scene.lamps, 1.0)
        return room.bare_light(scene, samples)

    paint = Paint(camera, np.clip(plate, *RANGE), np.ones(plate.shape[:2], np.float32), np.zeros_like(plate), np.nan)
    bare = light_on(paint)
    nothing = (bare.surface < 0.99).mean()
    if nothing > 1e-3:
        raise Refused("no_background", f"{nothing:.1%} of the picture shows nothing that has a shape")
    for _ in range(TURNS):
        paint = _mixed(paint, bare, plate)
        bare = light_on(paint)
    drawn = bare.scattered * bare.color + bare.rest + bare.mirrored * bare.mirror
    off = look.camera.to_display(drawn * glass) - look.camera.to_display(look.plate)
    return replace(paint, off=255 * float(np.sqrt(np.mean(off**2))))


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
