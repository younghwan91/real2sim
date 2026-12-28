"""From rendered light to the picture the camera would have delivered. The renderer and the look fit both call `finish`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .artifacts import Appearance, CameraProfile


@dataclass
class Layers:
    """One frame of rendered light: linear, on the clip's grid, blurred by motion and focus, before the lens.

    `lit`, `open`, `gloss0` and `gloss1` describe the surfaces the plate shows. Under the things, where the camera cannot see
    them, they continue what is next to them, because the lens blur mixes both. Every array but `alpha` is a sum over the
    lamps, so the layers of single lamps can be added, see `mix`.
    """

    color: np.ndarray  # (H, W, 3) light of the simulated things, multiplied by alpha
    alpha: np.ndarray  # (H, W) their coverage
    lit: np.ndarray  # (H, W, 3) light those surfaces scatter with the things
    open: np.ndarray  # (H, W, 3) light they scatter without them
    gloss0: np.ndarray  # (H, W, 3) light they reflect like a mirror without the things
    gloss1: np.ndarray  # (H, W, 3) the same with the things

    @property
    def shadow(self) -> np.ndarray:
        """What the things leave of the scattered light; 1 where a surface scatters none. Its own colour cancels out."""
        lit, bare = np.broadcast_arrays(np.asarray(self.lit, np.float32), np.asarray(self.open, np.float32))
        return np.divide(lit, bare, out=np.ones_like(lit), where=bare > 1e-6)


def mix(parts: Sequence[Layers], strengths: np.ndarray) -> Layers:
    """The picture of all lamps together from one `Layers` per lamp, each made at strength 1. `strengths`: (N,) or (N, 3)."""
    weights = np.asarray(strengths, np.float32).reshape(len(parts), -1)
    names = ("color", "lit", "open", "gloss0", "gloss1")
    sums = {
        n: sum(np.asarray(getattr(p, n), np.float32) * w for p, w in zip(parts, weights, strict=True)) for n in names
    }
    return Layers(alpha=parts[0].alpha, **sums)


def behind(layers: Layers, look: Appearance) -> np.ndarray:
    """The plate as it looks with the simulated things around but not in front of it: linear light, (H, W, 3).

    A shadow takes light from what the surface scatters, not from what it mirrors, hence (plate - gloss0) * shadow + gloss1.
    Where the rendered mirror light is more than the whole plate, both are scaled down to what the plate has. What the plate gives off by
    itself, `Appearance.own`, stays as it is.
    The plate went through the real lens: it gets neither blur nor vignette.
    """
    p, shine = look.camera, 1.0 if look.shine is None else look.shine[..., None]
    own = 0.0 if look.own is None else look.own[..., None] * look.plate
    before, after = (blur(g * lens(p, layers.alpha.shape), p.psf_px) * shine for g in (layers.gloss0, layers.gloss1))
    lit = look.plate - own
    mirrored = np.minimum(before, lit)
    share = np.divide(mirrored, before, out=np.ones_like(before), where=before > 0)
    return own + (lit - mirrored) * blur(layers.shadow, p.psf_px) + after * share


def finish(
    layers: Layers, look: Appearance, seed: int, frame: int | None = None, haze: np.ndarray | None = None
) -> np.ndarray:
    """Compose one frame over the plate and add what the camera does. Returns display values 0..1, (H, W, 3) float32. `haze` (H, W, 4) is
    smoke over car and hall, see `contract.Haze`.

    The plate gets noise only when the noise of the clip changes from frame to frame. `frame`: which one of the clip it is;
    a camera whose exposure moves (`CameraProfile.gain_t`) has to know.
    """
    p = look.camera
    cover = blur(layers.alpha, p.psf_px)[..., None]
    seen, plate = layers.color * lens(p, layers.alpha.shape), behind(layers, look)
    if p.limit:  # the picture is softened after the sensor was full
        seen, plate = (np.minimum(x, a * np.float32(p.limit)) for x, a in ((seen, layers.alpha[..., None]), (plate, 1)))
    things = sharpen(blur(seen, p.psf_px), p.sharpen)
    light = plate * (1 - cover) + things
    for over in (haze, look.front):
        if over is not None:
            light = light * (1 - over[..., 3:]) + over[..., :3]
    if p.gain_t:
        if frame is None:
            raise ValueError("the exposure of this camera moves: say which frame of the clip is drawn")
        light = light * np.float32(p.gain_t[frame])
    light = p.recorded(light)  # the noise was measured in the file
    grain = noise(light, p, 0 if p.noise_frozen else seed)
    return soften_color(p.encode(light + (grain * cover if p.noise_frozen else grain)), cover, p.chroma_px)


def lens(p: CameraProfile, shape: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) what the camera makes of rendered light before its blur: colour gain and darker corners."""
    return np.asarray(p.gain, np.float32) * vignette(p, shape)[..., None]


def vignette(p: CameraProfile, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    y, x = np.mgrid[:height, :width].astype(np.float32) + 0.5
    r2 = ((x - width / 2) ** 2 + (y - height / 2) ** 2) / ((width / 2) ** 2 + (height / 2) ** 2)
    a, b, c = p.vignette
    return 1 + r2 * (a + r2 * (b + r2 * c))


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian over the two picture axes, border repeated. Below 0.6 px a sampled one would blur too little: 0.42 px gave 0.32.
    There three weights with exactly the variance that was asked for take its place."""
    image = np.asarray(image, np.float32)
    if sigma <= 0:
        return image
    if sigma < 0.6:
        reach, kernel = 1, np.array([sigma**2 / 2, 1 - sigma**2, sigma**2 / 2], np.float32)
    else:
        reach = int(np.ceil(3.5 * sigma))
        kernel = np.exp(-0.5 * (np.arange(-reach, reach + 1) / sigma) ** 2)
        kernel = (kernel / kernel.sum()).astype(np.float32)
    for axis in (0, 1):
        pad = [(reach, reach) if a == axis else (0, 0) for a in range(image.ndim)]
        wide = np.pad(image, pad, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(wide, len(kernel), axis=axis)
        image = windows @ kernel
    return image


def sharpen(image: np.ndarray, amount: float) -> np.ndarray:
    return image if amount == 0 else image + amount * (image - blur(image, 1.0))


def soften_color(shown: np.ndarray, cover: np.ndarray, sigma: float) -> np.ndarray:
    """What a codec does to display values: brightness stays sharp, colour does not. Only on the things and right beside them,
    where their colour runs into the plate's; the plate has been through the codec already."""
    if sigma <= 0:
        return shown
    grey = shown @ np.float32([0.2126, 0.7152, 0.0722])[:, None]
    near = blur((cover > 0.01).astype(np.float32), 1.5) > 0.01
    return np.where(near, np.clip(grey + blur(shown - grey, sigma), 0, 1), shown)


def noise(light: np.ndarray, p: CameraProfile, seed: int) -> np.ndarray:
    """Sensor noise in linear light: variance = noise[0] * x + noise[1], correlated over `noise_corr_px`."""
    if not any(p.noise):
        return np.zeros_like(light)
    white = np.random.default_rng(seed).standard_normal(light.shape, dtype=np.float32)
    if p.noise_corr_px > 0:
        white = blur(white, p.noise_corr_px)
        white /= white.std()
    return white * np.sqrt(np.clip(p.noise[0] * light + p.noise[1], 0, None))
