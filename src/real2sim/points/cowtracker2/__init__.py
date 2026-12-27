"""CoWTracker2: follows places through a clip by comparing the features of a pretrained image model where it thinks they are.

Z. Lai, T. Monnier, A. Vedaldi, arXiv 2612.37752 (December 2026), Meta and the University of Oxford.
**Not for commercial use**: code and weights are under the FAIR Noncommercial Research License, and the weights hold a frozen image
model of Meta, DINOv3 ViT-L/16. Neither is part of this package; `image.py` fetches both from their makers into a container.
Without that permission take `robotracker`.
"""

from __future__ import annotations

import numpy as np

from ..network import Run

TERMS = (
    "FAIR Noncommercial Research License: these tracks and whatever is made from them are for noncommercial research only, and"
    " a publication has to acknowledge CoWTracker2 (arXiv 2612.37752)"
)
SIZE = (640, 384)  # (width, height) of the pictures it was trained on
OWN = 0.29  # px of these pictures it is off in general, see `trust.py`
WINDOW = 100  # pictures at a time; with the ones it remembers they fit on a card of 24 GB
ROOM = 48 * 3840  # points x pictures its head takes in one call, the makers' own bound
NEAR = 28.0  # px: places are followed together with a grid of helpers up to this far around them


def load() -> Run:
    import torch
    from cowtracker2 import CoWTracker2
    from cowtracker2.support import shared_lattice

    from .image import WEIGHTS

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CoWTracker2.from_pretrained(WEIGHTS, device=device)
    model.window_len = model.window_stride = WINDOW
    model.autocast_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    @torch.inference_mode()
    def run(clip: np.ndarray, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pictures = torch.from_numpy(clip).to(device).permute(0, 3, 1, 2).float()[None] / 255
        wanted = torch.as_tensor(places - 0.5, dtype=torch.float32, device=device)  # the middle of its first pixel is 0
        helpers = shared_lattice(wanted, SIZE[1], SIZE[0], NEAR)
        at_once = len(clip) if len(clip) <= WINDOW else WINDOW + 1 + model.window_memory
        calls = together(places - 0.5, helpers.cpu().numpy(), ROOM // at_once)
        groups = [(torch.from_numpy(index).to(device), keep) for index, keep in calls]
        found = model.track_clip(pictures, torch.cat([wanted, helpers])[None], None, groups)
        path, seen = (found[key][0, :, : len(places)].cpu().numpy() for key in ("track", "vis"))
        return path + 0.5, seen

    return run


def together(places: np.ndarray, helpers: np.ndarray, most: int) -> list[tuple[np.ndarray, int]]:
    """Which points go through the head in one call: places that lie together, then the helpers around them, `most` in all.
    An index counts through the places and on through the helpers; the number says how many of its first are places."""
    calls, left = [], [np.arange(len(places))]
    while left:
        part = left.pop()
        away = np.abs(helpers[:, None] - places[part][None]).max(-1).min(1)
        beside = np.flatnonzero(away <= NEAR)
        if len(part) + len(beside) <= most or len(part) == 1:
            calls.append((np.concatenate([part, len(places) + beside]), len(part)))
        else:
            side = np.ptp(places[part], axis=0).argmax()
            left += np.array_split(part[np.argsort(places[part, side])], 2)
    return calls
