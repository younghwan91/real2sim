"""`geometry.start`: a first camera from one still picture, without any box in it. `geometry.refine`: the same camera
after what the straight lines and the round rims of the picture say.

`geometry.start` asks Memor 1.0, `geometry.start_pi4` asks pi4; nothing else differs. On six real pictures whose cameras
are known, Memor's focal length was off by 3.9 % (rms) and pi4's by 8.2 %. Both tend to see a wider lens than there is,
so tell `focal_px` whenever the camera, or a paper about the clip, names the lens: that is worth more than either model.

Licences: Memor 1.0 has the FAIR Noncommercial Research License v1, which binds its results as well, and its weights are
given out by hand; pi4 has CC BY-NC 4.0 for code and weights. Both go along with every camera made here as its `terms`.
Whoever needs a commercial use can put MapAnything's Apache-2.0 checkpoint in their place, whose focal length was 10 to
19 % off on four of these pictures.
"""

from __future__ import annotations

import contextlib
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import astuple, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..contract import Camera, Clip, Job, Masks, Refused, Runtime, module
from ..register import still
from ..register.fit import Picture
from . import lines, pi4, refine, rounds, scale, start

GUESSED = 0.3  # relative sigma of a first focal length: beyond it the model knows nothing about this picture
OPEN = 0.08  # the same that lines and rims must reach by themselves, or else the picture leaves the lens open
STEEP = np.radians(2.5)  # sigma of the pitch, with all that is known
FEW = 6  # lines
SURE = 3.0  # sigmas: a first camera that is further off than this was wrong about itself, or the picture is misread
MEMOR = (
    "Memor 1.0, FAIR Noncommercial Research License v1: results for noncommercial research only, publications name it"
)
PI4 = "pi4, CC BY-NC 4.0: no commercial use, and its authors must be named"


Look = Callable[[np.ndarray], start.Points]  # a picture (H, W, 3) uint8 in, its point map out

START = {
    "inputs": {"clip": Clip, "masks": Masks},
    "optional": ("masks",),
    "outputs": {"camera": Camera},
    "params": {
        # What makes metres of the lengths, see `scale.py`: the `size_m` of a thing in the recipe's list that has a
        # mask, or the distance `m` between two picture points `px` on the support, or, with `round`, at the sides of a
        # round thing.
        "objects": [],
        "known": [],  # {px = [[x, y], [x, y]], m = 0.155, sigma = 0.02, round = true}; `sigma` is relative
        "frame": 0,  # the picture that is looked at: one in which everything stands still
        "focal_px": None,  # [value, sigma] on the working grid, when the lens is known
    },
    "reads": ("id", "kind", "size_m", "size_sigma"),
}


@module(
    "geometry.start",
    **START,
    runtime=Runtime(where="modal", image="strong.memor", gpu="L40S", cpu=4, memory_gb=48, timeout_s=300),
    uses=("register", "strong"),
)
def first(job: Job) -> None:
    """A guess: `residual_px` is None, and the notes hold every number with its sigma. `Camera.points` holds, beside
    what the contract asks for, `sigma` (4,): of the focal length (relative), pitch, roll (rad) and height (relative,
    once the camera is metric), see `start.Sigma`. A confidence below 0.1 means: not to be used.
    """
    from ..strong.memor import model as memor

    loaded = memor.load()

    def look(picture: np.ndarray) -> start.Points:
        said = memor.look(loaded, [picture])[0]
        return start.Points(said.xyz.astype(float), said.confidence.astype(float), said.K)

    _start(job, look, MEMOR)


@module(
    "geometry.start_pi4",
    **START,
    runtime=Runtime(where="modal", image="geometry", gpu="L4", cpu=2, memory_gb=16, timeout_s=300),
    uses=("register",),
)
def first_by_pi4(job: Job) -> None:
    loaded = pi4.load()
    _start(job, lambda picture: pi4.look(loaded, picture, Path(tempfile.mkdtemp(dir=job.scratch))), PI4)


def _start(job: Job, look: Look, terms: str) -> None:
    clip, masks, asked = job.load("clip"), job.load("masks"), job.params
    if clip.static_camera is False:
        raise Refused("moving_camera", "one still camera is needed")
    picture = clip.read(asked["frame"], asked["frame"] + 1)[0]
    answers = [look(seen) for seen in start.looks(picture)]
    seen = _seen(masks, asked["frame"])
    camera, points, notes = guess(answers, clip, seen, asked["objects"], asked["known"], asked["focal_px"])
    _save(job, camera, points)
    job.note(terms=terms, **notes)


def guess(
    answers: list[start.Points], clip: Clip, seen: dict[str, np.ndarray], objects: Sequence[dict] = (),
    known: Sequence[dict] = (), focal_px: Sequence[float] | None = None,
) -> tuple[Camera, dict[str, np.ndarray], dict[str, Any]]:  # fmt: skip
    """The camera, what goes into `Camera.points`, and the notes. `answers`: of the model to the `start.looks` at a
    picture; `seen` maps the named things to (H, W) bool."""
    points, size = answers[0], tuple(clip.size)
    middle = tuple(round(x * start.MIDDLE) for x in size)
    focals = [start.focal(p, shown) for p, shown in zip(answers, (size, size, middle, middle), strict=True)]
    if focal_px:
        points = start.through(points, size, start.lens(focal_px[0], size))
    small = _small(seen, points)
    plane, on = start.support(start.planes(points, np.any([*small.values()], 0)), points, small)
    camera = start.camera(plane, focal_px[0] if focal_px else focals[0], size, clip.t)
    sigma = start.given(camera, focal_px[1] / focal_px[0]) if focal_px else start.sigma(camera, focals)
    camera, xyz, factors = scale.in_metres(camera, points.xyz, seen, on, objects, known)
    notes = _numbers(camera, sigma) | {
        "on_support": on, "focal_px_of_each_look": np.round(focals, 1).tolist(), "factors_to_metres": factors
    }  # fmt: skip
    return camera, {"xyz": xyz, "confidence": points.confidence, "sigma": np.array(astuple(sigma))}, notes


@module(
    "geometry.refine",
    inputs={"clip": Clip, "camera": Camera, "masks": Masks},
    optional=("masks",),
    outputs={"camera": Camera},
    params={
        "objects": [],  # as in `geometry.start`
        "known": [],
        "still": None,  # frames [first, stop) in which nothing moves; None: found from the masks, else frame 0
        "focal_px": None,  # [value, sigma] on the working grid, when the lens is known
    },
    runtime=Runtime(cpu=2, memory_gb=4, timeout_s=300),
    uses=("register",),
    reads=START["reads"],
)
def refined(job: Job) -> None:
    """`camera` is that of `geometry.start` with its points; the new one has the same depths on its own lines of sight.
    Refused is every picture whose lines leave the camera open: then the first one is all there is."""
    clip, masks, old = job.load("clip"), job.load("masks"), job.load("camera")
    with np.load(old.points) if old.points else contextlib.nullcontext({}) as file:
        if "sigma" not in file:
            raise Refused("no_points", "the camera must come from geometry.start, with its point map")
        points, unsure = start.Points(file["xyz"].astype(float), file["confidence"].astype(float)), file["sigma"]
    frames = job.params["still"] or (still.quiet(clip, masks) if masks else [0, 1])
    photo, seen = still.median(clip, *frames), _seen(masks, frames[0])
    first = np.array([np.log(old.K[0, 0]), *_tilt(old)])
    if job.params["focal_px"]:
        first, unsure = _told(points, old, *job.params["focal_px"])
    if unsure[0] > GUESSED:
        raise Refused(
            "no_start", f"the first focal length is known to {unsure[0]:.0%} only; give `focal_px` if you know it"
        )
    evidence = _evidence(photo, points, old, seen)
    if len(evidence.ends) < FEW:
        raise Refused("no_lines", f"only {len(evidence.ends)} straight lines in the picture")
    answer, rims = _answer(evidence, first, unsure[:3], job.seed)
    # Before the lens is asked for: whoever is told that it is open may go on with the first camera.
    if answer.apart > SURE:
        raise Refused(
            "first_is_off",
            f"the lines say {np.exp(answer.x[0]):.0f} px and {np.degrees(answer.x[3]):.1f} degrees of pitch, "
            f"{answer.apart:.1f} sigmas from the first camera's {np.exp(first[0]):.0f} and {np.degrees(first[1]):.1f}",
        )
    lens_known = answer.alone[0] <= OPEN or (job.params["focal_px"] and answer.sigma[0] <= OPEN)
    if not lens_known or answer.sigma[3] > STEEP:
        raise Refused(
            "lens_open",
            f"the lines alone tell the focal length to {answer.alone[0]:.0%}; with the first camera "
            f"{np.exp(answer.x[0]):.0f} px +- {answer.sigma[0]:.0%}, pitch {np.degrees(answer.x[3]):.1f} +- "
            f"{np.degrees(answer.sigma[3]):.1f} degrees. Give "
            "`focal_px` if you know the lens, or go on with the first camera",
        )
    camera, points, factors = _turned(answer, points, old, seen, job.params["objects"], job.params["known"])
    if old.metric and factors and abs(np.log(np.median(factors))) > SURE * unsure[3]:
        raise Refused(
            "first_is_off", f"the known sizes ask for lengths {np.median(factors):.2f} times those of the first camera"
        )
    down = answer.x[3]
    height = float(np.hypot(0.03, answer.sigma[3] / (np.sin(down) * np.cos(down))))
    sigma = start.Sigma(*answer.sigma[[0, 3, 4]], height)
    _save(job, camera, points | {"sigma": np.array(astuple(sigma))})
    job.note(
        **_numbers(camera, sigma), principal_px=np.round(answer.x[1:3], 1).tolist(), residual_px=answer.residual_px,
        table_yaw_deg=round(float(np.degrees(answer.x[5])), 2), lines=answer.used, rims=rims, still=list(frames),
        factors_to_metres=factors, first_focal_px=round(float(np.exp(first[0])), 1),
        first_pitch_roll_deg=np.round(np.degrees(first[1:]), 2).tolist(),
    )  # fmt: skip


def _told(points: start.Points, old: Camera, focal: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """Log focal length, pitch and roll, and their sigmas, when the lens is known: the depths of the point map stay, and
    on the right lines of sight they give another tilt."""
    on = _table(points, old)
    seen = start.through(points, tuple(old.size), start.lens(focal, tuple(old.size)))
    up = start.fitted(seen.xyz[on], seen.confidence[on])[0]
    sigmas = start.given(old, sigma / focal)
    return np.array([np.log(focal), np.arcsin(-up[2]), np.arctan2(-up[0], -up[1])]), np.array(astuple(sigmas))


def _table(points: start.Points, camera: Camera) -> np.ndarray:
    """(h, w) bool: the points on the support."""
    up, height, far = camera.T()[2, :3], camera.T()[2, 3], np.linalg.norm(points.xyz, axis=-1)
    return points.ok & (np.abs(points.xyz @ up + height) < start.THICK * far)


def _evidence(photo: np.ndarray, points: start.Points, old: Camera, seen: dict[str, np.ndarray]) -> refine.Evidence:
    """The lines and rims of the photo, and where each line lies."""
    size = tuple(old.size)
    ends = lines.find(cv2.resize(photo, size, interpolation=cv2.INTER_AREA), size)
    up, height = old.T()[2, :3], old.T()[2, 3]
    normal, far = start.normals(points.xyz), np.linalg.norm(points.xyz, axis=-1)
    support = (np.abs(points.xyz @ up + height) < 2 * start.THICK * far) & (normal @ up > start.FACING) & points.ok
    # the point map runs over at the edge of a table, so the support is a few pixels of its raster too small
    wide = 2 * round(0.02 * size[0]) + 1
    table = cv2.dilate(
        cv2.resize(support.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST), np.ones((wide, wide))
    )
    thing = np.any([*seen.values()], 0) if seen else np.zeros(size[::-1], bool)
    thing = cv2.dilate(thing.astype(np.uint8), np.ones((9, 9)))
    along = ends[:, :1] + np.linspace(0.02, 0.98, 9)[None, :, None] * (ends[:, 1:] - ends[:, :1])
    x, y = np.clip(along.astype(int), 0, np.array(size) - 1).T
    place = np.where(thing[y, x].mean(0) > 0.5, refine.ON_THING, refine.ELSEWHERE)
    place[(place == refine.ELSEWHERE) & (table[y, x].mean(0) > 0.8)] = refine.ON_SUPPORT
    return refine.Evidence(size, ends, place, rounds.rims(points.xyz, normal, up, height, Picture(photo, size), size))


def _answer(seen: refine.Evidence, first: np.ndarray, sigma: np.ndarray, seed: int) -> tuple[refine.Answer, int]:
    """The refined camera and how many rims had a say. A rim that leans or is no circle pulls the camera as hard as a
    good one, so rims count only as long as they agree with the lines."""
    alone = refine.Fit(replace(seen, rims=[]), first, sigma).run(np.random.default_rng(seed))
    answer, rims = alone, len(seen.rims)
    if rims:
        answer = refine.Fit(seen, first, sigma).run(np.random.default_rng(seed))
        if np.any(np.abs(answer.x - alone.x)[[0, 3, 4]] > 2 * np.hypot(answer.sigma, alone.sigma)[[0, 3, 4]]):
            answer, rims = alone, 0
    if len(answer.others) > 0.1 * (len(answer.others) + len(answer.cameras)):
        a, b = np.exp(answer.x[0]), np.exp(answer.others[:, 0].mean())
        raise Refused("ambiguous", f"two cameras fit equally well, with focal lengths of {a:.0f} and {b:.0f} px")
    return answer, rims


def _turned(
    answer: refine.Answer, points: start.Points, old: Camera, seen: dict[str, np.ndarray], objects: list[dict],
    known: list[dict],
) -> tuple[Camera, dict[str, np.ndarray], list[float]]:  # fmt: skip
    """The new camera, and the point map with its old depths on the new lines of sight."""
    size, x = tuple(old.size), answer.x
    f, center = np.exp(x[0]), x[1:3]
    K = np.array([[f, 0, center[0]], [0, f, center[1]], [0, 0, 1.0]])
    on, xyz = _table(points, old), start.through(points, size, K).xyz
    T = np.eye(4)
    T[:3, :3] = start.camera_axes(x[3], x[4])
    T[2, 3] = float(np.median(-xyz[on] @ T[2, :3]))
    camera = Camera(size, K, T, old.t, metric=old.metric, scale_sigma=old.scale_sigma, scale_anchor=old.scale_anchor,
                    residual_px=answer.residual_px)  # fmt: skip
    now = start.Points(xyz, points.confidence)
    stand = start.standing(start.Plane(T[2, :3], T[2, 3], on), now, _small(seen, now))
    camera, xyz, factors = scale.in_metres(camera, xyz, seen, stand, objects, known)
    return camera, {"xyz": xyz, "confidence": points.confidence}, factors


def _save(job: Job, camera: Camera, points: dict[str, np.ndarray]) -> None:
    kinds, file = {"xyz": np.float32, "confidence": np.float16, "sigma": np.float64}, job.scratch / "points.npz"
    np.savez_compressed(file, **{k: v.astype(kinds[k]) for k, v in points.items()})
    job.save("camera", replace(camera, points=file))


def _tilt(camera: Camera) -> tuple[float, float]:
    up = camera.T()[2]
    return float(np.arcsin(-up[2])), float(np.arctan2(-up[0], -up[1]))


def _numbers(camera: Camera, sigma: start.Sigma) -> dict[str, Any]:
    f, height, (pitch, roll) = camera.K[0, 0], camera.T()[2, 3], _tilt(camera)
    return {
        "focal_px": [round(float(f), 1), round(float(f * sigma.focal), 1)],
        "pitch_deg": np.round(np.degrees([pitch, sigma.pitch]), 2).tolist(),
        "roll_deg": np.round(np.degrees([roll, sigma.roll]), 2).tolist(),
        "height": [round(float(height), 4), round(float(height * sigma.height), 4) if camera.metric else None],
    }


def _small(seen: dict[str, np.ndarray], points: start.Points) -> dict[str, np.ndarray]:
    raster = points.confidence.shape[::-1]
    return {i: cv2.resize(m.astype(np.float32), raster, interpolation=cv2.INTER_AREA) > 0.5 for i, m in seen.items()}


def _seen(masks: Masks | None, frame: int) -> dict[str, np.ndarray]:
    if masks is None:
        return {}
    row = np.flatnonzero(masks.frames == frame)
    if not len(row):
        raise Refused("no_mask", f"frame {frame} has no masks")
    shown = {i: masks.mask(i)[row[0]] for i in masks.ids()}
    return {i: m for i, m in shown.items() if m.any()}
