"""Simulation against video in named distances, for what is more than a rigid pose: how deep something sinks over time, an
outline at equal depth, followed points on a surface.

A search needs no more than `Distances` of a clip. Only the functions of the caller look into a run, so a run can be
whatever they understand.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..contract import Refused
from .motion import softened

FAR = 100.0  # sigmas: where a run shows nothing, and all of a run that blew up


@dataclass(frozen=True)
class Distance:
    """`sigma` is how far off the two may be though every number is right: what the measurement and the model leave open."""

    shown: Callable[[Any], np.ndarray]  # what a run shows, in the shape of `measured`; NaN where it never gets
    measured: np.ndarray  # (N, ...), N samples in time or in depth; NaN where the video does not say; 0 if `shown` is a
    # distance already
    sigma: float | np.ndarray


class Distances:
    """Every distance counts the same, and as one measurement however many samples it has: an error of the model lasts. A
    sample that is far off counts by its size, not by its square."""

    def __init__(self, named: Mapping[str, Distance]) -> None:
        self.named = dict(named)
        self.there = {name: np.isfinite(d.measured) for name, d in named.items()}
        sizes = [int(there.sum()) for there in self.there.values()]
        if not all(sizes):
            raise Refused("not_measured", f"{list(named)[sizes.index(0)]}: the video says nothing about it")
        self.size = sum(sizes)  # of a row of residuals
        # variance of each residual when its distance is off by one sigma all the time
        self.lasting = np.full(self.size, 1 / len(sizes))
        of = np.repeat(np.arange(len(sizes)), sizes)
        self.parts = {name: of == k for k, name in enumerate(named)}

    def errors(self, runs: Sequence[Any | None]) -> dict[str, np.ndarray]:
        """Per distance (R, N, ...), shown minus measured; NaN where the video does not say."""
        found = {}
        for name, d in self.named.items():
            far = np.broadcast_to(FAR * d.sigma, d.measured.shape)
            off = np.stack([far if run is None else self._shown(name, run) - d.measured for run in runs])
            off = np.clip(np.where(np.isfinite(off), off, far), -far, far)
            found[name] = np.where(self.there[name], off, np.nan)
        return found

    def _shown(self, name: str, run: Any) -> np.ndarray:
        shown, shape = np.asarray(self.named[name].shown(run)), self.named[name].measured.shape
        if shown.shape != shape:
            raise ValueError(f"{name}: a run shows {shown.shape}, the video {shape}")
        return shown

    def residuals(self, runs: Sequence[Any | None]) -> np.ndarray:
        """(R, M): the sum of squares of a row is the loss, 1 when everything is off by one sigma."""
        rows = []
        for name, off in self.errors(runs).items():
            there, axes = self.there[name], tuple(range(2, off.ndim))
            r = off / self.named[name].sigma
            count = np.maximum(there.sum(tuple(range(1, there.ndim)), keepdims=True), 1)
            r = softened(r, np.nansum(r**2, axes, keepdims=True) / count)
            rows.append(r[:, there] / np.sqrt(there.sum() * len(self.named)))
        return np.concatenate(rows, -1)

    def table(self, runs: Sequence[Any | None]) -> dict[str, float]:
        """Rms of each distance over the runs, in its own unit."""
        return {name: float(f"{np.sqrt(np.nanmean(off**2)):.3g}") for name, off in self.errors(runs).items()}

    def misses(self, runs: Sequence[Any | None], windows: int = 8) -> dict[str, list[float | None]]:
        """The mean of shown minus measured in equal parts of the samples, None where the video does not say."""
        found = {}
        for name, off in self.errors(runs).items():
            parts = [p[np.isfinite(p)] for p in np.array_split(off, min(windows, off.shape[1]), 1)]
            found[name] = [float(f"{p.mean():.3g}") if len(p) else None for p in parts]
        return found
