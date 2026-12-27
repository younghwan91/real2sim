"""A film against the two real takes of its scene, by the benchmark's own code (image.py), which is called and not changed.

Its evaluator takes all 198 films at once. So its parts are called here, in its order and with its settings: `generate_mask` on the film,
`load_view`, `compute_view_metrics`, then `IQTable` on the table it would have written. What goes in, for one view:

- Masks of what moves, in the film and in the takes: pixels more than 10 grey levels off their own running mean. How far film and take 1
  overlap over the whole 5 seconds (`spatial`), frame by frame (`spatiotemporal`), and weighted with how long a pixel moves
  (`weighted_spatial`).
- The mean squared error of the colours, at 960 x 540 (`mse`).
- The same four between the two takes: the spread of reality. An overlap is divided by its spread, the spread of the error is divided by
  the error, and each is cut off at 1. The score of a view is the mean of the four, that of a scene the mean of its three views.

So a film is compared with take 1 alone, and take 2 says how close is close enough. A view stands for itself and gets the number it has
in the full evaluation. For a scene with a view missing the benchmark has no score.

What the benchmark computes holds curves of the second take. They stay in here: `scores` hands out five numbers for a view, nothing else.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import benchmark, films
from .benchmark import ASKED, FPS, Takes

PARTS = {
    "score": "final_arithmetic",
    "spatial": "spatial_iou_v1_score",
    "spatiotemporal": "spatiotemporal_iou_v1_score",
    "weighted_spatial": "weighted_spatial_iou_v1_score",
    "mse": "v1_mse_score",
}
Metrics = dict[str, Any]  # of one film and view, as the benchmark names them; never to be printed or kept, see above


def one_view(scene: str, view: str, hand_in: Callable[[str, Path], dict[str, Path]]) -> tuple[dict[str, Metrics], bool]:
    """The metrics of the films that `hand_in(name, folder)` puts there and of the two that know nothing, `frozen` and `looped`; and
    whether the takes are those of Physics-IQ Verified."""
    with benchmark.sealed() as folder:
        takes = benchmark.fetch(scene, view, folder)
        made = hand_in(takes.name, folder) | films.baselines(takes.shown, takes.name, folder)
        return measure(takes, made, folder), takes.verified


def measure(takes: Takes, made: dict[str, Path], folder: Path) -> dict[str, Metrics]:
    """Every film against the same takes, which are read once: that takes longer than all the rest."""
    from physiq.calculate_and_write_metrics_to_csv import (
        ViewPaths,
        compute_view_metrics,
        load_and_resize_video,
        load_view,
    )

    frames, found = None, {}
    for name, film in made.items():
        mask = _mask(film, folder / f"{name}-mask")
        if frames is None:
            paths = takes.first, takes.second, film, takes.first_mask, takes.second_mask, mask
            frames = load_view(ViewPaths(*map(str, paths)), 0, ASKED, ASKED)
        else:  # what `load_view` does with a film
            size = frames.real_v1.shape[2], frames.real_v1.shape[1]
            frames.generated = frames.mask_generated = None  # the pictures of one view fill 6 GB
            frames.generated = load_and_resize_video(str(film), 0, ASKED, size)
            frames.mask_generated = load_and_resize_video(str(mask), 0, ASKED, size, normalize=False)[..., 0] > 127
        found[name] = compute_view_metrics(frames)
    return found


def _mask(film: Path, folder: Path) -> Path:
    from physiq.binary_mask_generator import generate_mask, mask_name
    from physiq.utils import video_properties

    fps, frames, _, _ = video_properties(film)
    if abs(fps - FPS) > 0.01 or frames != ASKED:
        raise ValueError(f"{film.name} has {frames} frames at {fps:g} a second; the benchmark wants {ASKED} at {FPS}")
    generate_mask(film, folder / film.name, is_real=False)
    return folder / mask_name(film.name, fps, is_real=False)


def scores(views: dict[str, Metrics]) -> dict[str, dict[str, float]]:
    """{view: PARTS} of one film. The benchmark's table wants three views: a missing one is lent the numbers of another, and what comes
    out for it is left away."""
    import pandas as pd
    from physiq.calculate_iq_score_stable import IQTable, clip

    lent, names = next(iter(views.values())), [name.removeprefix("perspective-") for name in IQTable.views]
    row = {f"{key}_perspective-{name}": value for name in names for key, value in views.get(name, lent).items()}
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "scene.csv"  # through a file as there: reading it rounds the numbers of single frames
        pd.DataFrame([{"scenario": "scene.mp4"} | row]).to_csv(path, index=False)
        found = clip(IQTable.from_csv(str(path)).compute_scores_scenario_by_view())
    return {
        name: {part: float(found[column].iloc[n]) for part, column in PARTS.items()}
        for n, name in enumerate(names)
        if name in views
    }
