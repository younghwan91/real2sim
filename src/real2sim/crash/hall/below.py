"""The steps of `crash.hall.below`: how a camera in the hall's pit sees a car, through the glass of the floor."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ...contract import Appearance, Camera, CameraProfile, Impact, Refused, Structure
from ...plate.edges import measure
from ...plate.lens import blur_of
from . import before, cover, plate, response, room
from .passing import Passing

PASSES = 21  # pictures before the first touch that are laid over each other
AFTER = 0.025, 12  # s after it, and so many pictures: the car's floor still goes on as one piece, and slows down little
CLEAR = 0.3  # of the light has to come through a place of the glass, or nobody can tell what is behind it
Numbers = Sequence[Sequence[float]]


@dataclass
class Facts:
    """What the recipe tells about the film."""

    hall: str
    gone: Sequence[str] = ()  # names of parts that the model has and the filmed car does not show
    gain: Sequence[float] = (1.0, 1.0, 1.0)  # what this camera makes of light, colour by colour
    ropes: Sequence[Numbers] = ()  # places [x, y] along each thing before the glass that runs the car's way
    letters: Numbers = ()  # boxes [x0, y0, x1, y1] with lines that a player burnt into the film
    apart: Numbers = ()  # and with something that stands still for a while only
    empty: Numbers = ()  # [first, last + 1, x0, y0, x1, y1]: pictures and boxes with the hall and without the car
    edges: Numbers = ()  # [picture, x0, y0, x1, y1]: straight edges on the car that run its way


def look(
    film: np.ndarray,
    camera: Camera,
    structure: Structure,
    impact: Impact,
    above: Appearance,
    facts: Facts,
    folder: Path,
) -> tuple[Appearance, dict[str, Any]]:
    """The look of the same hall for this camera, and what to note about it. `above`: its look for one of the same make over the floor; `folder`:
    named `textures`, for the lamps' pictures and the room."""
    table = room.read(facts.hall)
    if "pit" not in table:
        raise Refused("no_pit", f"the table of {facts.hall} knows no lamps below the floor")
    touch = int(np.searchsorted(camera.t, impact.touch_s.value)) - 1  # the last picture before it
    profile = _profile(film, above.camera, facts, np.linspace(0, touch, 7).astype(int)[1:-1])
    last = int(np.searchsorted(camera.t, impact.touch_s.value + AFTER[0])) - 1
    frames = {*_some(0, touch, PASSES), *_some(touch, last, AFTER[1] + 1)}
    light = {f: np.maximum(profile.to_linear(film[f] / 255), 0).astype(np.float32) for f in sorted(frames)}
    passing = Passing(camera, structure, impact, cover.Hull.of(structure, facts.gone), light)
    front = before.layer(film, passing, profile, facts.ropes, facts.letters, facts.apart)
    light, count = _behind(film, front, profile, facts)
    shutil.copytree(above.textures, folder, dirs_exist_ok=True)
    lamp = room.panel(table["pit"], room.frame(impact.obstacle.T_world))
    shines, picture = room.as_light(lamp)
    np.save(folder / shines.picture, picture.astype(np.float32))
    room.store([*room.load(folder / room.FILE), lamp], folder / room.FILE)
    made = Appearance(above.materials, [*above.lights, shines], profile, light, count, folder, front=front)
    haze = np.median(front[front[..., 3] < 0.1][:, :3], 0) if (front[..., 3] < 0.1).any() else np.zeros(3)
    return made, {
        "followed_m": round(max(passing.gone.values()), 3),
        "limit": np.round(profile.limit, 3).tolist(),
        "softness_px": round(profile.psf_px, 2),
        "dirty": round(float((front[..., 3] > 0.2).mean()), 4),
        "haze": np.round(haze, 4).tolist(),
        "seen_behind": round(float((count > 0).mean()), 4),
    }


def _some(first: int, last: int, most: int) -> list[int]:
    """Whole numbers from the first to the last, evenly, at most so many."""
    return np.unique(np.linspace(first, last, min(last - first + 1, most)).round().astype(int)).tolist()


def _profile(film: np.ndarray, like: CameraProfile, facts: Facts, pictures: Sequence[int]) -> CameraProfile:
    """What this camera does to light. Its curve, its noise and most of its colours are those of another one of the same make, its white is its
    own, and the red things under the car say how much red it adds, in some `pictures`."""
    letters = before.inside(facts.letters, film.shape[1:3])
    file, some = replace(like, limit=[], colors=[]), np.asarray(film[:: max(len(film) // 8, 1)])[:, ~letters]
    bright = some[..., 1] >= 0.98 * np.percentile(some[..., 1], 99.9)
    full = file.to_linear(np.median(some[bright], 0) / 255)
    haze = before.haze(before.darkest(film, file), letters)
    clear = np.concatenate([np.maximum(file.to_linear(film[f] / 255) - haze, 0)[~letters] for f in pictures])
    limit, colors = response.reddened(like.colors or np.eye(3).tolist(), full, clear)
    lines = [(film[int(f)].astype(np.float32), np.array(ends, float).reshape(2, 2)) for f, *ends in facts.edges]
    soft = blur_of([edge for edge in (measure(picture, *line) for picture, line in lines) if edge])
    return replace(like, gain=[float(g) for g in facts.gain], limit=limit, colors=colors, psf_px=soft or 0.0, gain_t=[])


def _behind(film: np.ndarray, front: np.ndarray, camera: CameraProfile, facts: Facts) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 3) the hall behind the glass and the car, and (H, W) in how many pictures it was seen. Where it never was, it goes on as it is
    beside."""
    light, count = np.zeros(front.shape[:2] + (3,), np.float32), np.zeros(front.shape[:2], int)
    for first, end, x0, y0, x1, y1 in facts.empty:
        box = np.s_[y0:y1, x0:x1]
        levels = np.median(np.asarray(film[first:end, y0:y1, x0:x1]), 0)
        clear = 1 - front[box][..., 3:]
        seen = np.maximum(camera.to_linear(levels / 255) - front[box][..., :3], 0) / np.maximum(clear, CLEAR)
        light[box], count[box] = seen, np.where(clear[..., 0] > CLEAR, end - first, 0)
    count[before.inside(facts.letters, count.shape)] = 0
    return (plate.continued_coarsely(light, count == 0) if count.any() else light), count
