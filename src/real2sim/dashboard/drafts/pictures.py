"""One picture of what a step has made, all in one manner: the film stands back, and what the step has found stands out of it.

Masks: the things as filmed. Places and motions: solid bodies in the colours of the things, drawn where they were measured or computed.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ...contract import TYPES, Appearance, Assets, Camera, Clip, Frames, Masks, Poses, Rollout, mesh
from ...evaluate import drawn

SHADES = 12  # steps of light on one body
TO_LAMP = np.array([-0.5, -0.7, 0.8]) / np.linalg.norm([-0.5, -0.7, 0.8])  # over the left shoulder of the camera
PLAIN = np.array([200.0, 200.0, 200.0])  # a thing whose colour nobody knows
LOOKS = 40  # at most so many frames are looked at to find the moment in which most is going on

Record = dict[str, Any]


class Made:
    """The artifacts of a run as seen from one step: its own first, then those of the steps before it, then the others."""

    def __init__(self, folder: Path, record: Record, step: str) -> None:
        self.steps, self.places = record["steps"], {}
        self.own = [f"{step}.{output}" for output in self.steps[step]["outputs"]]
        before, waiting = [], deque([step])
        while waiting:
            for ref in self.steps[waiting.popleft()]["inputs"].values():
                before.append(ref)
                waiting.extend({ref.partition(".")[0]} & set(self.steps))
        others = [f"{name}.{output}" for name, row in self.steps.items() for output in row.get("outputs") or ()]
        for ref in [*self.own, *before, *others]:
            self.places.setdefault(self._kind(ref), folder / "artifacts" / ref)

    def _kind(self, ref: str) -> str:
        """`masks.masks`: what the step says it is; `clip`, `clip.clip`: an input of the recipe is named after its type."""
        step, _, output = ref.partition(".")
        return self.steps[step]["outputs"][output]["type"] if step in self.steps else output or step

    def load(self, kind: type) -> Any:
        return TYPES[kind.TYPE].load(self.places[kind.TYPE])


def kind(row: Record) -> str | None:
    """Which picture a finished step has; None: there is nothing to see."""
    made = {its["type"] for its in (row.get("outputs") or {}).values()}
    return next((kind for kind in DRAWN if kind in made), None)


def draw(folder: Path, record: Record, step: str) -> np.ndarray:
    """(H, W, 3) uint8 of a step that has a `kind`."""
    return DRAWN[kind(record["steps"][step])](Made(folder, record, step))


def _film(made: Made) -> np.ndarray:
    return made.load(Clip).read(0, 1)[0]


def _found(made: Made) -> np.ndarray:
    clip, masks = made.load(Clip), made.load(Masks)
    rows = np.unique(np.linspace(0, len(masks.frames) - 1, LOOKS).astype(int))
    seen = {i: _unpacked(masks, i, rows) for i in masks.ids()}
    row = _moment(np.stack([_middles(seen[i]) for i in masks.ids("dynamic") or masks.ids()]))
    frame = int(masks.frames[rows[row]])
    things = np.stack([mask[row] for mask in seen.values()])
    film = clip.read(frame, frame + 1)[0]
    shown = np.where(things.any(0)[..., None], film, _back(film)).astype(np.uint8)
    for thing in things:
        edge, _ = cv2.findContours(thing.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        shown = cv2.drawContours(shown.copy(), edge, -1, (255, 255, 255), _line(film), cv2.LINE_AA)
    return shown


def _placed(made: Made) -> np.ndarray:
    """Measured places. The step that finds the camera shows how all began, any other one the moment in which most is going on."""
    poses, assets = made.load(Poses), made.load(Assets)
    names = [a.id for a in _solid(assets) if a.id in poses.pos]
    row = 0 if made.places[Camera.TYPE].name in made.own else _moment(_ways(assets, poses.pos))
    at = {i: (poses.pos[i][row], poses.quat[i][row]) for i in names if np.isfinite(poses.pos[i][row]).all()}
    return _bodies(made, assets, at, int(poses.frames[row]))


def _computed(made: Made) -> np.ndarray:
    rollout, assets, clip = made.load(Rollout), made.load(Assets), made.load(Clip)
    frame = int(np.abs(clip.t - _half_way(rollout, assets)).argmin())
    names = [a.id for a in _solid(assets) if a.id in rollout.pos]
    return _bodies(made, assets, {i: rollout.at(i, clip.t[frame]) for i in names}, frame)


def _empty(made: Made) -> np.ndarray:
    look = made.load(Appearance)
    return np.rint(255 * look.camera.to_display(look.plate)).astype(np.uint8)


def _drawn(made: Made) -> np.ndarray:
    frames = made.load(Frames)
    frame = int(np.abs(frames.t - _half_way(made.load(Rollout), made.load(Assets))).argmin())
    return frames.read(frame, frame + 1)[0]


# The first one of these that a step makes is its picture.
DRAWN = {
    Frames.TYPE: _drawn,
    Rollout.TYPE: _computed,
    Appearance.TYPE: _empty,
    Poses.TYPE: _placed,
    Masks.TYPE: _found,
    Clip.TYPE: _film,
}


def _solid(assets: Assets) -> list[Any]:
    return [a for a in assets.items if a.role not in ("background", "drawn") and not a.soft]


def _half_way(rollout: Rollout, assets: Assets) -> float:
    """The clip time in which most is going on."""
    return float(rollout.t[_moment(_ways(assets, rollout.pos))])


def _ways(assets: Assets, pos: dict[str, np.ndarray]) -> np.ndarray:
    """(I, F, 3) m: where everything is that something else sets in motion."""
    return np.stack([pos[a.id] for a in assets.items if a.role == "dynamic" and a.id in pos])


def _bodies(made: Made, assets: Assets, at: dict[str, tuple[np.ndarray, np.ndarray]], frame: int) -> np.ndarray:
    """Solid bodies over the film that stands back, lit from the left."""
    clip, camera, paint = made.load(Clip), made.load(Camera), _colours(made)
    film = clip.read(frame, frame + 1)[0]
    things, tints = [], [np.zeros(3)]
    for i, (pos, quat) in at.items():
        body = mesh.read_obj(assets.visual_path(i)).moved(pos, quat)
        corners = body.vertices[body.faces]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        light = np.clip(normal @ TO_LAMP / np.maximum(np.linalg.norm(normal, axis=1), 1e-12), 0, 1)
        things.append((body.vertices, body.faces, len(tints) + np.rint(light * (SHADES - 1)).astype(int)))
        tints += [paint.get(i, PLAIN) * (0.45 + 0.75 * s / (SHADES - 1)) for s in range(SHADES)]
    numbers = drawn.show(things, camera, fine=2)
    bodies = np.clip(np.array(tints), 0, 255).astype(np.float32)[numbers]
    size = film.shape[1::-1]
    cover = cv2.resize((numbers > 0).astype(np.float32), size, interpolation=cv2.INTER_AREA)[..., None]
    colour = cv2.resize(bodies, size, interpolation=cv2.INTER_AREA)
    return np.rint(_back(film) * (1 - cover) + colour).astype(np.uint8)


def _colours(made: Made) -> dict[str, np.ndarray]:
    """The usual colour of every thing in the first frame that shows it."""
    if Masks.TYPE not in made.places:
        return {}
    clip, masks, colours = made.load(Clip), made.load(Masks), {}
    for i in masks.ids():
        rows = np.flatnonzero(masks.bits[i].any((1, 2)))
        if len(rows):
            frame = int(masks.frames[rows[0]])
            film = clip.read(frame, frame + 1)[0]
            colours[i] = np.maximum(np.median(film[_unpacked(masks, i, rows[:1])[0]], 0), 40)
    return colours


def _unpacked(masks: Masks, object_id: str, rows: np.ndarray) -> np.ndarray:
    return np.unpackbits(masks.bits[object_id][rows], axis=-1, count=masks.size[0]).astype(bool)


def _middles(mask: np.ndarray) -> np.ndarray:
    """(M, 2) px: the middle of a mask in every frame, NaN where it is empty."""
    area = mask.sum((1, 2))
    rows, columns = (np.arange(n) for n in mask.shape[1:])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.stack([mask.sum(1) @ columns / area, mask.sum(2) @ rows / area], -1)


def _moment(places: np.ndarray) -> int:
    """The row in which the things, (I, F, 2 or 3), are half way between where they begin and where they end up."""
    known = np.isfinite(places).all(-1)
    first = places[np.arange(len(places)), known.argmax(1)][:, None]
    way = np.linalg.norm(np.where(known[..., None], places, first) - first, axis=-1).sum(0)
    return int(np.argmax(np.nan_to_num(way) >= np.nanmax(way) / 2))


def _back(film: np.ndarray) -> np.ndarray:
    """The film, dark and nearly without colour."""
    grey = film.mean(-1, keepdims=True)
    return 0.3 * (0.4 * film + 0.6 * grey)


def _line(film: np.ndarray) -> int:
    return max(1, round(film.shape[0] / 360))
