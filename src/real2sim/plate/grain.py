"""The noise of a clip as `look.finish` draws it: variance a * x + b in linear light, the size of its grain, and whether
the codec holds it still.

Both kinds are found by trial: known noise takes the same way as the clip's and is changed until it measures the same."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from ..contract import CameraProfile, Refused, geom, look, media
from .background import CODES, LUMA

HELD = 5  # frames in a row
PATCH = 12  # px
WIDEST = 1.2  # px: wider grain cannot be told from the shading of a small patch
LEVELS = np.arange(256.0)
SLOPE = np.gradient(LEVELS, CODES.astype(np.float64))  # levels per unit of light, at every level
ROUNDING = float((LUMA**2).sum()) / 12  # levels^2: the noise that storing 8-bit colours adds to the brightness

Measured = tuple[np.ndarray, float]  # variance of brightness per group of pixels in levels^2, likeness of neighbours


@dataclass(frozen=True)
class Grain:
    noise: list[float]
    corr_px: float
    frozen: bool
    held: float  # share of the still pixels that the codec holds


def grain(film: np.ndarray, still: np.ndarray, window: range, resting: dict[int, np.ndarray]) -> Grain:
    """Measured where `still` (H, W) says that nothing happens during `window`. Noise that flickers is that before the
    encoder. Noise that stands still is the fine pattern of single decoded pictures on the `resting` things (frame ->
    (H, W)), because drawn things get it; the texture of their paint is in it, so it is an upper limit."""
    held = held_still(film, still, window)
    if held <= 0.5:
        return Grain(*_flicker(film, still, window), False, held)
    patches = np.concatenate([_patches(film[f], inside) for f, inside in resting.items()])
    if len(patches) < 40:
        patches = _patches(film[window[0]], still)
    return Grain(*_pattern(patches), True, held)


def held_still(film: np.ndarray, still: np.ndarray, window: range) -> float:
    """The share of the still pixels that keep their exact colour through five frames in a row. Two frames do not tell a
    codec that skips from one that does not: with noise of one level even a good one repeats half of the pixels."""
    some = still[::2, ::2]
    same = np.array([(film[f, ::2, ::2] == film[f + 1, ::2, ::2]).all(-1)[some] for f in window[:-1]])
    return float(np.median([same[i : i + HELD - 1].all(0).mean() for i in range(max(len(same) - HELD + 2, 1))]))


# --- noise that changes from frame to frame ---------------------------------------------------------


def _flicker(film: np.ndarray, still: np.ndarray, window: range, most: int = 60) -> tuple[list[float], float]:
    """What a codec leaves of the noise depends on how much there was, so the trial goes through our own encoder."""
    window = window[:most]
    base = np.mean([film[f] for f in window], 0, dtype=np.float32)
    level = base @ LUMA
    groups = [still & g for g in _by_brightness(level, level[still], 8)]
    groups = [g for g in groups if g.sum() > 100]
    pairs = still[:, 1:] & still[:, :-1]

    def measure(frames: np.ndarray) -> Measured:
        change = np.diff(frames.astype(np.float32) @ LUMA, axis=0)
        near = (change[:, :, 1:] * change[:, :, :-1])[:, pairs].mean() / (change[:, still] ** 2).mean()
        return np.array([(change[:, g] ** 2).mean() / 2 for g in groups]), float(near)

    def trial(profile: CameraProfile) -> Measured:
        light = geom.srgb_to_linear(base / 255)
        frames = (_noisy(light, profile, seed) for seed in range(min(most, len(film))))
        with tempfile.TemporaryDirectory() as folder:
            media.write_video(Path(folder) / "noise.mp4", frames, 30.0)
            return measure(media.read_video(Path(folder) / "noise.mp4")[: len(window)])

    weight = np.stack([_sensitivity(base[g]).mean(0) for g in groups])
    return _match(measure(film[window.start : window.stop]), trial, weight)


# --- noise that stands still ------------------------------------------------------------------------


def _patches(picture: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """(N, PATCH, PATCH, 3) levels: the small squares, half overlapping, that lie wholly inside."""
    corners = np.lib.stride_tricks.sliding_window_view(inside, (PATCH, PATCH))[:: PATCH // 2, :: PATCH // 2]
    squares = np.lib.stride_tricks.sliding_window_view(picture, (PATCH, PATCH), (0, 1))[:: PATCH // 2, :: PATCH // 2]
    return np.moveaxis(squares[corners.all((2, 3))], 1, -1).astype(np.float64)


def _pattern(patches: np.ndarray) -> tuple[list[float], float]:
    """The noise that leaves as much fine pattern in the median patch of each brightness as the picture has."""
    if len(patches) < 40:
        raise Refused("no_still_patch", f"only {len(patches)} patches of {PATCH} px stand still")
    u = np.linspace(-1, 1, PATCH)
    y, x = (axis.ravel() for axis in np.meshgrid(u, u, indexing="ij"))
    shapes = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
    smooth = shapes @ np.linalg.pinv(shapes)
    flat = patches.reshape(-1, PATCH**2, 3)
    surface = np.einsum("ij,njc->nic", smooth, flat).clip(0, 255)
    level = (flat @ LUMA).mean(1)
    groups = _by_brightness(level, level, 5)

    def measure(colour: np.ndarray) -> Measured:
        rest = colour @ LUMA - (colour @ LUMA) @ smooth
        spread = (rest**2).sum(1) / (PATCH**2 - shapes.shape[1])
        rest = rest[spread <= np.median(spread)].reshape(-1, PATCH, PATCH)
        near = (rest[:, :, 1:] * rest[:, :, :-1]).mean() / (rest**2).mean()
        return np.array([np.median(spread[g]) for g in groups]), float(near)

    def trial(profile: CameraProfile) -> Measured:
        light = geom.srgb_to_linear(surface.reshape(-1, PATCH, 3) / 255)
        return measure(_noisy(light, profile, 0).reshape(flat.shape).astype(np.float64))

    weight = np.stack([_sensitivity(surface[g].reshape(-1, 3)).mean(0) for g in groups])
    return _match(measure(flat), trial, weight)


# --- both -------------------------------------------------------------------------------------------


def _match(want: Measured, trial: Callable[[CameraProfile], Measured], weight: np.ndarray) -> tuple[list[float], float]:
    """Noise and grain size with which the trial measures what the clip does. `weight` (groups, 2): `_sensitivity`."""
    noise, corr = np.array([1e-4, 1e-6]), 0.0
    for _ in range(6):
        have = trial(CameraProfile(noise=noise.tolist(), noise_corr_px=corr))
        noise = _solve(weight, weight @ noise * np.sqrt((want[0] + ROUNDING) / (have[0] + ROUNDING)))
        corr = _grain_size(want[1] - have[1] + (np.exp(-0.25 / corr**2) if corr else 0.0))
    return noise.tolist(), corr


def _noisy(light: np.ndarray, profile: CameraProfile, seed: int) -> np.ndarray:
    return np.round(profile.to_display(light + look.noise(light, profile, seed)) * 255).astype(np.uint8)


def _by_brightness(level: np.ndarray, sample: np.ndarray, count: int) -> list[np.ndarray]:
    """Masks over `level` that split the `sample` into parts of the same size."""
    group = np.digitize(level, np.quantile(sample, np.linspace(0, 1, count + 1)[1:-1]))
    return [group == i for i in range(count)]


def _sensitivity(colour: np.ndarray) -> np.ndarray:
    """(N, 2) how much variance of brightness, in levels^2, a = 1 and b = 1 cause at each colour (N, 3)."""
    slope = np.interp(colour, LEVELS, SLOPE) * LUMA
    return np.stack([(slope**2 * np.interp(colour, LEVELS, CODES)).sum(-1), (slope**2).sum(-1)], -1)


def _solve(weight: np.ndarray, variance: np.ndarray) -> np.ndarray:
    """(a, b), not negative, with the smallest error relative to the variance and that of rounding."""
    scale, size = np.array([1e-4, 1e-6]), variance + ROUNDING
    return nnls(weight * scale / size[:, None], variance / size)[0] * scale


def _grain_size(near: float) -> float:
    """Sigma of the blur that makes neighbours of white noise so alike."""
    return 0.0 if near <= 0.05 else float(min(0.5 / np.sqrt(-np.log(min(near, 0.99))), WIDEST))
