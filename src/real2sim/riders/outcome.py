"""From the nodes of the small run back to the riders that one sees."""

from __future__ import annotations

import numpy as np

from .model import Handles
from .seen import Bodies

HIDDEN, OPENS = (
    0.25,
    0.003,
)  # a folded bag is drawn so much smaller behind its lid, and grows to its size in so many seconds


def bodies(x: np.ndarray, handles: Handles, rider: str) -> Bodies:
    """Each body from the three nodes that show how it is turned. `x`: (N, 3), node k in row k - 1."""
    made = {}
    for name, nodes in handles.axes[rider].items():
        middle, ahead, left = x[nodes - 1].astype(np.float64)
        u = ahead - middle
        u /= np.linalg.norm(u)
        v = left - middle - ((left - middle) @ u) * u
        v /= np.linalg.norm(v)
        made[name] = np.stack([u, v, np.cross(u, v)], 1), middle
    return made


def cloths(x: np.ndarray, handles: Handles, t: float, fire: float) -> dict[str, np.ndarray]:
    """Corners of the belts and bags. Until the gas comes a bag lies in front of its lid in the run; one sees nothing of it: it is drawn small,
    behind the lid, and comes out in the first milliseconds."""
    made = {}
    for name, nodes in handles.cloth.items():
        its = x[nodes - 1].astype(np.float64)
        if name.startswith("bag"):
            share = HIDDEN + (1 - HIDDEN) * float(np.clip((t - fire) / OPENS, 0, 1))
            mouth = its[: len(its)].mean(0) if share == 1 else _root(its)
            its = mouth + share * (its - mouth)
        made[name] = its
    return made


def _root(x: np.ndarray) -> np.ndarray:
    return x.mean(0)
