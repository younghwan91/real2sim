"""`iq.film`: a drawing in the form the benchmark takes. `iq.score`: what the benchmark's own code says about it. `iq.published`: the proof
that this code gives the scores that others have published."""

from __future__ import annotations

import shutil
from functools import partial
from pathlib import Path

import numpy as np

from ..contract import Clip, Frames, Job, Refused, Report, Runtime, module

THERE = Runtime(where="modal", image="iq", cpu=2, memory_gb=10, timeout_s=400)  # a view takes 9 GB and 40 s and more
SAME = 1e-3  # how far a film that knows nothing may be from its published score; they came out within 5e-4


@module("iq.film", inputs={"frames": Frames}, outputs={"film": Clip})
def film(job: Job) -> None:
    """The five seconds that are asked for, as the video file that a contestant hands in."""
    from . import films
    from .benchmark import ASKED, FPS

    frames = job.load("frames")
    path = films.cut(frames, job.scratch / "film.mp4")
    source = {"drawn_by": frames.renderer, "mode": frames.mode}
    job.save("film", Clip(path, frames.size, np.arange(ASKED) / FPS, source=source))


@module(
    "iq.score",
    inputs={"left": Clip, "center": Clip, "right": Clip},
    optional=("left", "center", "right"),
    outputs={"report": Report},
    params={"scene": "weight-on-pillow", "against": None},
    runtime=THERE,
)
def score(job: Job) -> None:
    """The Physics-IQ score of a film for each view that is given, beside those of a picture held still and of the input in a loop. With
    all three views there is a score of the scene. `official.py` says what goes in.

    `against` is why the film is no fair entry, as `entry.look` found it: [] when it is one, None when nobody has looked.
    """
    from . import benchmark, official, published

    scene, against = job.params["scene"], job.params["against"]
    given = {view: job.load(view) for view in benchmark.VIEWS if view in job.inputs}
    if not given:
        raise Refused("no_film", "it needs the film of one view at least")
    if wrong := [view for view, clip in given.items() if len(clip) != benchmark.ASKED or clip.first_frame]:
        raise Refused("other_form", f"{' and '.join(wrong)}: hand in frames 90 to 239 alone, as `iq.film` cuts them")
    found = {view: official.one_view(scene, view, partial(_hand_in, clip.video)) for view, clip in given.items()}
    verified = all(same for _, same in found.values())
    ours, frozen, looped = (
        official.scores({view: metrics[kind] for view, (metrics, _) in found.items()})
        for kind in ("ours", "frozen", "looped")
    )
    known = published.SCORES.get(scene) if verified else None
    if known and (off := max(abs(frozen[view]["score"] - known[view]["frozen"]) for view in given)) > SAME:
        raise Refused("other_scorer", f"a picture held still is {off:.4f} from its published score, so trust no other")

    metrics: dict[str, float | None] = {"verified_files": float(verified)}
    metrics["fair_entry"] = None if against is None else float(not against)
    for view, parts in ours.items():
        metrics |= {f"{scene}/{view}/{part}": value for part, value in parts.items()}
        metrics |= {f"{scene}/{view}/frozen": frozen[view]["score"], f"{scene}/{view}/looped": looped[view]["score"]}
    whole = len(given) == len(benchmark.VIEWS)
    metrics[f"{scene}/score"] = float(np.mean([parts["score"] for parts in ours.values()])) if whole else None
    job.save("report", Report(metrics, notes=_notes(list(given), verified, against)))


def _hand_in(video: Path, name: str, folder: Path) -> dict[str, Path]:
    (folder / "ours").mkdir()
    return {"ours": Path(shutil.copy2(video, folder / "ours" / name))}


def _notes(views: list[str], verified: bool, against: list[str] | None) -> list[str]:
    from .image import COMMIT

    notes = [f"scored by physics-IQ-benchmark at commit {COMMIT[:7]}"]
    if not verified:
        notes.append("the first films of a scene that was cleaned for Physics-IQ Verified: no published score fits")
    if len(views) < 3:
        notes.append(f"{' and '.join(views)} only: the benchmark has no score for a scene with a view missing")
    if against is None:
        notes.append("nobody has looked whether this is a fair entry")
    return notes + [f"no fair entry: {why}" for why in against or ()]


@module(
    "iq.published",
    inputs={},
    outputs={"report": Report},
    params={"scene": "weight-on-pillow", "views": ["left", "center", "right"], "runs": ["laplace_1"]},
    runtime=THERE,
)
def as_published(job: Job) -> None:
    """The films that `runs` of Laplace handed in and the two that know nothing, scored here, and how far that is from the published
    scores. Gates only when the takes are those that the published scores were made with.

    Laplace's table was made from copies that went once more through OpenCV and H.264, which makes them 2 to 3 grey levels darker: the
    films themselves come out 0.003 to 0.008 higher.
    """
    from . import official, published

    scene, runs = job.params["scene"], job.params["runs"]
    metrics: dict[str, float | None] = {"verified_files": 1.0}
    gates = []
    for view in job.params["views"]:
        found, verified = official.one_view(
            scene, view, lambda name, folder: {run: published.film(run, name, folder) for run in runs}
        )
        for kind, its in found.items():
            here = official.scores({view: its})[view]["score"]
            off = here - published.SCORES[scene][view][kind]
            metrics |= {f"{scene}/{view}/{kind}": here, f"{scene}/{view}/{kind}_off": off}
            far, limit = abs(off), 0.01 if kind in runs else SAME
            gates.append({"name": f"{view}/{kind}", "value": far, "limit": limit, "op": "<=", "passed": far <= limit})
        if not verified:
            metrics["verified_files"] = 0.0
    same = metrics["verified_files"] == 1.0
    notes = [] if same else ["the first films of a scene that was cleaned before the published scores were made"]
    job.save("report", Report(metrics, gates if same else [], notes=notes))
