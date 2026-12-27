"""`plate.build`: the first plate and the camera's character. `plate.regain`: the same plate in the colours of another take."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..contract import Appearance, Assets, Camera, Clip, Job, Masks, Poses, Refused, Runtime, module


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
    },
    runtime=Runtime(cpu=2, memory_gb=6),
)
def build(job: Job) -> None:
    """The scene without things: the end of the clip, filled from its start. The shadows and reflections of the things
    at rest are still in it. Beside it the noise, blur and shutter of the camera; no materials and no lights."""
    from .background import background, largest
    from .lens import profile

    clip, masks, p = job.load("clip"), job.load("masks"), job.params
    timing, source = _timing(job.load("poses"), clip, p)
    film = clip.read()
    made = background(film, masks, p["first"], p["last"])
    camera, found = profile(film, masks, made.rest)
    job.save("appearance", Appearance({}, [], replace(camera, **timing), made.light, made.count))
    job.note(
        at_rest=[[window.start, window.stop] for window in (made.rest.start, made.rest.end)],
        exposure_drift=round(float(made.gain[-1] / made.gain[0]), 4),
        never_seen=round(float((made.count == 0).mean()), 4),
        seen_in_fewer_than_5_frames=round(float((made.count < 5).mean()), 4),
        largest_hardly_seen=largest(made.count < 5),
        timing_from=source,
        **found,
    )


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
    gains, cells = colour_gains(clip.read(frames.start, frames.stop), masks, look.plate, frames)
    camera = replace(look.camera, gain=[float(old * new) for old, new in zip(look.camera.gain, gains)])
    job.save("appearance", replace(look, plate=(look.plate * gains).astype(look.plate.dtype), camera=camera))
    job.note(gains=[round(float(g), 4) for g in gains], cells=cells)
