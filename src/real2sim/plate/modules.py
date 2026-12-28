"""`plate.build`: the first plate and the camera's character. `plate.regain`: the same plate in the colours of another take.
`plate.look`: the numbers of the look check list."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ..contract import (
    Appearance,
    Assets,
    Camera,
    CameraProfile,
    Clip,
    Job,
    Masks,
    Poses,
    Refused,
    Report,
    Runtime,
    geom,
    module,
)

DRIFT = 0.03  # share by which the exposure may move before the look has to know it frame by frame
COLORS = {"p3": geom.P3_TO_SRGB, "srgb": []}


@module(
    "plate.build",
    inputs={"clip": Clip, "masks": Masks, "poses": Poses, "camera": Camera, "assets": Assets},
    outputs={"appearance": Appearance},
    optional=("poses", "camera", "assets"),
    params={
        "first": 60,  # so many frames at the start and at the end, or as many as are at rest, give the plate
        "last": 25,
        "shutter_s": None,  # used when neither `poses` nor `clip` knows it
        "readout_s": None,
        "leave_out": None,  # [[x0, y0, x1, y1], ...] px: where something without a mask is, or its shadow
        "colors": "p3",  # the numbers of plate, paint and lamps, see `CameraProfile.colors`; "srgb": those of the file
    },
    runtime=Runtime(cpu=2, memory_gb=6),
)
def build(job: Job) -> None:
    """The scene without things: the end of the clip, filled from its start, or the one of the two that shows none. With `camera`
    and `assets` the shadows and the glow of the things at rest are evened out of the table, else they are still in it. Beside it
    the noise, blur, focus and shutter of the camera; no materials and no lights."""
    from .background import background, largest
    from .edges import Edge
    from .focus import Focus, focus
    from .lens import profile
    from .table import table_of, wall_of

    clip, masks, p = job.load("clip"), job.load("masks"), job.params
    timing, source = _timing(job.load("poses"), clip, p)
    if p["colors"] not in COLORS:
        raise Refused("unknown_colors", f"`colors` is one of {', '.join(COLORS)}, not {p['colors']!r}")
    film = clip.read()
    scene = {name: job.load(name) for name in ("camera", "assets")}
    known = all(part is not None for part in scene.values())
    table = table_of(**scene, poses=job.load("poses")) if known else None
    # Soft things stay where they are: the wall behind them is shaded in every frame, and the light on the table is found with the lamps
    stays = known and any(a.soft for a in scene["assets"].items)
    wall = wall_of(**scene, table=table) if stays else None
    made = background(film, masks, p["first"], p["last"], None if stays else table, wall, p["leave_out"] or ())
    lens: dict[str, Any] = {}

    def focus_from(resting: list[tuple[int, str, Edge]]) -> Focus | None:
        timed = [(name, float(clip.t[row]), edge) for row, name, edge in resting]
        shown = np.clip(geom.linear_to_srgb(made.light), 0, 1) * 255
        found, rows = focus(shown, timed, scene["camera"], scene["assets"], job.load("poses"))
        lens.update(focus_edges=rows, focus_scatter=round(found.scatter, 3) if found else None)
        return found

    camera, found = profile(film, masks, made.rest, focus_from if known else None)
    camera = replace(camera, colors=COLORS[p["colors"]], **timing)
    if np.abs(made.gain - 1).max() > DRIFT:
        camera = replace(camera, gain_t=[[round(float(g), 5)] * 3 for g in made.gain])
    job.save("appearance", Appearance({}, [], camera, _scene_light(made.light, camera), made.count))
    job.note(
        at_rest=[[window.start, window.stop] for window in (made.rest.start, made.rest.end)],
        exposure_drift=round(float(made.gain[-1] / made.gain[0]), 4),
        never_seen=round(float((made.count == 0).mean()), 4),
        seen_in_fewer_than_5_frames=round(float((made.count < 5).mean()), 4),
        largest_hardly_seen=largest(made.count < 5),
        timing_from=source,
        **found,
        **lens,
    )


def _scene_light(recorded: np.ndarray, camera: CameraProfile) -> np.ndarray:
    """The way back through `CameraProfile.recorded`."""
    return (recorded @ np.linalg.inv(camera.colors).T).astype(np.float32) if camera.colors else recorded


def _timing(poses: Poses | None, clip: Clip, params: dict[str, Any]) -> tuple[dict[str, float], dict[str, str]]:
    """Shutter and readout from whoever knows them, and who that was."""
    values, sources = {}, {}
    for name, field in (("shutter_s", "exposure_s"), ("readout_s", "readout_s")):
        known = {"poses": getattr(poses, field, None), "clip": getattr(clip, field), "recipe": params[name]}
        knows = [source for source, value in known.items() if value is not None]
        if not knows:
            raise Refused("no_shutter", "name poses that know exposure and readout, or give shutter_s and readout_s")
        sources[name], values[name] = knows[0], float(known[knows[0]])
    return values, sources


@module(
    "plate.regain",
    inputs={"clip": Clip, "masks": Masks, "appearance": Appearance},
    outputs={"appearance": Appearance},
    params={"frames": None},  # [first, last + 1] in which nothing has moved yet; None: the clip ends before that
    runtime=Runtime(cpu=1, memory_gb=4),
)
def regain(job: Job) -> None:
    """The white balance of a camera changes from take to take: the plate and the gain, multiplied by three factors that
    the start of the other take shows. Nothing else changes, and no other frame of that take is read."""
    from .gains import colour_gains

    clip, masks, look = job.load("clip"), job.load("masks"), job.load("appearance")
    if look.plate is None:
        raise Refused("no_plate", "`appearance` has no plate")
    frames = range(*(job.params["frames"] or (0, len(clip))))
    if not 0 <= frames.start < frames.stop <= len(clip):
        raise Refused("no_such_frames", f"the clip has {len(clip)} frames, not {frames.start} to {frames.stop - 1}")
    gains, cells = colour_gains(clip.read(frames.start, frames.stop), masks, look, frames)
    camera = replace(look.camera, gain=[float(old * new) for old, new in zip(look.camera.gain, gains)])
    job.save("appearance", replace(look, plate=(look.plate * gains).astype(look.plate.dtype), camera=camera))
    job.note(gains=[round(float(g), 4) for g in gains], cells=cells)


@module(
    "plate.look",
    inputs={"clip": Clip, "masks": Masks},
    outputs={"report": Report},
    params={"places": None},  # where to look, see `checks`
    runtime=Runtime(cpu=2, memory_gb=6),
)
def look(job: Job) -> None:
    """The numbers of the look check list for a film by itself. A drawn film is measured with the same `checks`."""
    from .background import union
    from .checks import one_film

    clip, masks = job.load("clip"), job.load("masks")
    if not job.params["places"]:
        raise Refused("no_places", "the param `places` says where on this clip to look, see recipes/plate.toml")
    things = dict(zip(masks.frames.tolist(), union(masks, "dynamic")))
    job.save("report", Report(one_film(dict(enumerate(clip.read())), things, job.params["places"])))
