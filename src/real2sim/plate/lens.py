"""The camera's character as far as things at rest show it: noise, blur, and whether the codec holds still areas."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..contract import CameraProfile, Masks
from .background import Rest, grow, spread, union
from .edges import Edge, of_things
from .grain import grain

CLEAN = 0.06  # an edge counts when the fitted step misses the picture by less than this share of its height


def profile(film: np.ndarray, masks: Masks, rest: Rest) -> tuple[CameraProfile, dict[str, Any]]:
    """The profile, and how it was found. Exposure and white balance are 1 because the plate defines them. The curve
    stays sRGB and the vignette 0: one clip of one scene cannot tell either from its light."""
    longest = max(rest.start, rest.end, key=len)
    still = ~grow(union(masks, "driver", frames=longest).any(0), 12)
    middle = [window[len(window) // 2] for window in (rest.start, rest.end)]
    resting = {f: ~grow(~shown, 3) for f, shown in zip(middle, union(masks, "dynamic", frames=middle))}
    noise = grain(film, still, longest, resting)
    found = edges_at_rest(film, masks, rest)
    psf = blur_of([e for _, _, e in found])
    made = CameraProfile(
        psf_px=psf or 0.0, noise=noise.noise, noise_corr_px=noise.corr_px, noise_frozen=noise.frozen, vignette=[0.0] * 3
    )
    return made, {
        "pixels_held_by_codec": round(noise.held, 3),
        "psf_from_edges": sum(e.error < CLEAN for _, _, e in found),
        "edges_px": [[name, state, round(e.sigma, 2), round(e.error, 3)] for state, name, e in found],
    }


def edges_at_rest(film: np.ndarray, masks: Masks, rest: Rest) -> list[tuple[str, str, Edge]]:
    """(state, thing, edge) of the dynamic things before and after they move."""
    found = []
    for state, window in (("start", rest.start), ("end", rest.end)):
        picture = np.mean([film[f] for f in spread(window, 16)], 0, dtype=np.float32)
        middle = window[len(window) // 2]
        names = masks.ids("dynamic", "driver", "static")
        shown = {name: np.unpackbits(masks.bits[name][middle], axis=-1, count=masks.size[0]) > 0 for name in names}
        found += [(state, name, e) for name, edges in of_things(picture, shown).items() for e in edges]
    return found


def blur_of(edges: list[Edge]) -> float | None:
    """The mean of the middle half of all clean edges, each counted by its length."""
    clean = sorted((e.sigma, e.length) for e in edges if e.error < CLEAN)
    if not clean:
        return None
    sigma, length = np.array(clean).T
    ends = np.cumsum(length) / length.sum()
    weight = np.clip(np.minimum(ends, 0.75) - np.maximum(ends - length / length.sum(), 0.25), 0, None)
    return float(sigma @ weight / weight.sum())
