"""The camera's character as far as things at rest show it: noise, blur, focus, and whether the codec holds still areas."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np

from ..contract import CameraProfile, Masks
from .background import Rest, grow, spread, union
from .edges import CLEAN, Edge, colour_blur, of_things
from .focus import Focus
from .grain import grain


def profile(
    film: np.ndarray,
    masks: Masks,
    rest: Rest,
    focus_from: Callable[[list[tuple[int, str, Edge]]], Focus | None] | None = None,
) -> tuple[CameraProfile, dict[str, Any]]:
    """The profile, and how it was found. Exposure and white balance are 1 because the plate defines them. The curve
    stays sRGB and the vignette 0: one clip of one scene cannot tell either from its light. `focus_from` turns the edges
    of the things at rest (row of the film, thing, edge) into a lens; without it everything is equally sharp."""
    longest = max(rest.start, rest.end, key=len)
    still = ~grow(union(masks, "driver", frames=longest).any(0), 12)
    middle = [window[len(window) // 2] for window in (rest.start, rest.end)]
    resting = {f: ~grow(~shown, 3) for f, shown in zip(middle, union(masks, "dynamic", frames=middle))}
    noise = grain(film, still, longest, resting)
    found = edges_at_rest(film, masks, rest)
    psf = blur_of([e for _, _, e in found]) or 0.0
    made = CameraProfile(psf_px=psf, noise=noise.noise, noise_corr_px=noise.corr_px, noise_frozen=noise.frozen)
    row = dict(zip(("start", "end"), middle))
    if focus_from and (lens := focus_from([(row[state], name, e) for state, name, e in found])):
        made = replace(made, psf_px=lens.psf_px, focus_m=lens.focus_m, aperture_m=lens.aperture_m)
    if chroma := chroma_of(film, rest, found):
        made = replace(made, chroma_px=round(float(np.median(chroma)), 2))
    return made, {
        "chroma_from_edges": len(chroma),  # 0: chroma_px stays 0 because no edge shows it
        "pixels_held_by_codec": round(noise.held, 3),
        "psf_of_things_alone": round(psf, 3),
        "psf_from_edges": sum(e.error < CLEAN for _, _, e in found),
        "edges_px": [[name, state, round(e.sigma, 2), round(e.error, 3)] for state, name, e in found],
    }


def edges_at_rest(film: np.ndarray, masks: Masks, rest: Rest) -> list[tuple[str, str, Edge]]:
    """(state, thing, edge) of the dynamic things before and after they move."""
    found, pictures = [], stills(film, rest)
    for state, window in (("start", rest.start), ("end", rest.end)):
        middle = window[len(window) // 2]
        names = masks.ids("dynamic", "driver", "static")
        shown = {name: np.unpackbits(masks.bits[name][middle], axis=-1, count=masks.size[0]) > 0 for name in names}
        found += [(state, name, e) for name, edges in of_things(pictures[state], shown).items() for e in edges]
    return found


def stills(film: np.ndarray, rest: Rest) -> dict[str, np.ndarray]:
    """The mean picture before and after the things move, in levels."""
    windows = {"start": rest.start, "end": rest.end}
    return {
        state: np.mean([film[f] for f in spread(window, 16)], 0, dtype=np.float32) for state, window in windows.items()
    }


def chroma_of(film: np.ndarray, rest: Rest, found: list[tuple[str, str, Edge]]) -> list[float]:
    """By how much (gaussian sigma, px) the colour of every clean edge is wider than its brightness."""
    pictures = stills(film, rest)
    blurs = [colour_blur(pictures[state], edge) for state, _, edge in found]
    return [sigma for sigma, error in filter(None, blurs) if error < CLEAN]


def blur_of(edges: list[Edge]) -> float | None:
    """The mean of the middle half of all clean edges, each counted by its length."""
    clean = sorted((e.sigma, e.length) for e in edges if e.error < CLEAN)
    if not clean:
        return None
    sigma, length = np.array(clean).T
    ends = np.cumsum(length) / length.sum()
    weight = np.clip(np.minimum(ends, 0.75) - np.maximum(ends - length / length.sum(), 0.25), 0, None)
    return float(sigma @ weight / weight.sum())
