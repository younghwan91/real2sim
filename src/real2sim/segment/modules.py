"""`segment.track`: which pixels show which object, in every frame of the clip.

SAM 2.1 (Meta, Apache-2.0, open weights; versions in `image.py`) finds and follows the objects, from prompts that need no
person (`prompts.py`). Objects never overlap: a pixel belongs to the one with the highest score.
"""

from __future__ import annotations

import time

import numpy as np

from ..contract import Clip, Job, Masks, ObjectInfo, Runtime, module


@module(
    "segment.track",
    inputs={"clip": Clip},
    outputs={"masks": Masks},
    params={"objects": None},  # the recipe's list; an entry may have `prompt = {frame = 0, box = [x0, y0, x1, y1]}`
    runtime=Runtime(where="modal", image="segment", gpu="T4", cpu=4, memory_gb=16, timeout_s=600),
    reads=("id", "label", "role", "prompt"),
)
def track(job: Job) -> None:
    from . import prompts, sam
    from .edges import outlines

    clip, objects = job.load("clip"), job.params["objects"]
    if not objects:
        raise ValueError("segment.track needs `objects`: a list of {id, label, role} in the recipe")
    frames = clip.read()
    found = prompts.find(frames, objects)
    started = time.perf_counter()
    scores = sam.track(clip.read(size=(sam.SIDE, sam.SIDE)), clip.size, found)
    job.note(sam_seconds=round(time.perf_counter() - started, 1))
    labels = outlines(frames, [scores[thing["id"]] for thing in objects])
    masks = {thing["id"]: labels == i for i, thing in enumerate(objects, 1)}
    infos = [ObjectInfo(thing["id"], thing["label"], thing["role"], "owner") for thing in objects]
    bits = {name: Masks.pack(mask) for name, mask in masks.items()}
    job.save("masks", Masks(infos, clip.size, np.arange(len(frames)), bits))
    job.note(seen_in_frames={name: _shown(mask) for name, mask in masks.items()})


def _shown(mask: np.ndarray) -> str:
    """The frames in which an object is seen, e.g. "0-111"."""
    seen = np.flatnonzero(mask.any(axis=(1, 2)))
    runs = np.split(seen, np.flatnonzero(np.diff(seen) > 1) + 1) if len(seen) else []
    return ", ".join(f"{run[0]}-{run[-1]}" for run in runs)
