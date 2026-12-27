"""`strong.sam31.track`: which pixels show which object, in every frame of the clip. In a recipe it takes the place of
`segment.track` by the change of that one word.

SAM 3.1 follows all objects at once and understands words, so an object may be asked for by name: `prompt = {frame = 0, words =
"kettlebell"}`. Short names of things work best. Left and right do not work ("left pillow" found the right one), and two things of
one name have to be told apart by a `box` or a `point`. Everything else is as in `segment.track`: the prompts that need no
person, the outline, the refusals.

On synthetic clips with known masks it is as good as SAM 2.1 for things at rest (mean IoU 0.985 both), a little worse for a thin
stick and for what is smeared by motion. On the first soft clip it drew the edge of white cloth before a grey wall half as ragged,
and found more of a flap of that cloth.

Licence: SAM License for the code and the weights, which are given out by hand (`strong/makers.py`).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ...contract import Clip, Job, Masks, ObjectInfo, Refused, Runtime, module
from ...segment import prompts
from ...segment.edges import outlines
from . import model

AS_A_WHOLE = 0.6  # share of a thing that must have changed for it to be what moves


@module(
    "strong.sam31.track",
    inputs={"clip": Clip},
    outputs={"masks": Masks},
    # the recipe's list; an entry may have `prompt = {frame = 0, box = [x0, y0, x1, y1]}`, or a `point = [x, y]`, or `words`
    params={"objects": None},
    runtime=Runtime(where="modal", image="strong.sam31", gpu="L40S", cpu=8, memory_gb=48, timeout_s=600),
    uses=("segment", "strong"),
    reads=("id", "label", "role", "prompt"),
)
def track(job: Job) -> None:
    clip, objects = job.load("clip"), job.params["objects"]
    if not objects:
        raise ValueError("strong.sam31.track needs `objects`: a list of {id, label, role} in the recipe")
    frames, network = clip.read(), model.load()
    asked = ask(network, frames, objects)
    started = time.perf_counter()
    scores = model.track(network, clip.read(size=(model.SIDE, model.SIDE)), clip.size, asked)
    job.note(sam_seconds=round(time.perf_counter() - started, 1))
    labels = outlines(frames, [scores[thing["id"]] for thing in objects], threads=8)
    masks = {thing["id"]: labels == i for i, thing in enumerate(objects, 1)}
    infos = [ObjectInfo(thing["id"], thing["label"], thing["role"], "owner") for thing in objects]
    job.save("masks", Masks(infos, clip.size, np.arange(len(frames)), {i: Masks.pack(m) for i, m in masks.items()}))
    job.note(pixels_at_most={name: int(mask.sum((1, 2)).max()) for name, mask in masks.items()})


def ask(network: Any, frames: np.ndarray, objects: list[dict[str, Any]]) -> dict[str, prompts.Prompt]:
    """One prompt per object. What is asked for by words is looked up in its frame. What moves first is known by its motion, and
    then by its name: what the words of its label fit and what changed as a whole."""
    named = {
        o["id"]: _by_words(network, frames, o["id"], o["prompt"]) for o in objects if "words" in o.get("prompt", {})
    }
    boxed = {name: {"prompt": {"frame": prompt.frame, "box": _box(prompt.changed)}} for name, prompt in named.items()}
    asked = {}
    for name, choices in prompts.find(frames, [thing | boxed.get(thing["id"], {}) for thing in objects]).items():
        label = next(thing["label"] for thing in objects if thing["id"] == name)
        moves = name not in named and choices[0].changed is not None
        asked[name] = _what_moves(network, frames, choices, short(label)) if moves else named.get(name, choices[0])
    return asked


def short(label: str) -> str:
    """The thing's own name, without what a label says about its place: "pointed stick, held by tape" -> "pointed stick"."""
    for mark in (",", " on ", " with ", " that ", " held "):
        label = label.split(mark)[0]
    return label


def _by_words(network: Any, frames: np.ndarray, name: str, prompt: dict[str, Any]) -> prompts.Prompt:
    if not set(prompt) <= {"frame", "words"}:
        raise ValueError(f"{name}: a prompt has words, a box or a point, one of them; not {prompt}")
    frame, words = prompt.get("frame", 0), prompt["words"]
    if not 0 <= frame < len(frames):
        raise ValueError(f"{name}: there is no frame {frame}, the clip has {len(frames)}")
    masks, sure = model.named(network, np.asarray(frames[frame]), words)
    good = int((sure > model.SURE).sum())
    if good != 1:
        much = f"{good} things are" if good else "nothing is"
        raise Refused("no_prompt", f"{name}: {much} called {words!r} in frame {frame}; give a box or a point")
    return prompts.Prompt(frame, changed=masks[0])


def _box(mask: np.ndarray) -> tuple[float, ...]:
    rows, cols = np.nonzero(mask)
    return float(cols.min()), float(rows.min()), float(cols.max() + 1), float(rows.max() + 1)


def _what_moves(network: Any, frames: np.ndarray, choices: list[prompts.Prompt], words: str) -> prompts.Prompt:
    """In the one of its frames that shows most of it."""
    best = prompts.Prompt(choices[0].frame, changed=np.zeros_like(choices[0].changed))
    for choice in choices:
        masks, _ = model.named(network, np.asarray(frames[choice.frame]), words)
        whole = [mask for mask in masks if (mask & choice.changed).sum() > AS_A_WHOLE * mask.sum()]
        if whole and np.any(whole, 0).sum() > best.changed.sum():
            best = prompts.Prompt(choice.frame, changed=np.any(whole, 0))
    # Where its name says nothing, a click on the place that changed most.
    return best if best.changed.any() else prompts.Prompt(choices[0].frame, points=choices[0].points[:1])
