"""`ingest.clip`: the part of the video that is used, on the working grid, with a clock and a camera that were checked."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..contract import Clip, Job, Refused, module


@module(
    "ingest.clip",
    inputs={"clip": Clip},
    outputs={"clip": Clip},
    params={
        "start_s": 0.0,
        "duration_s": None,  # None: to the end. 2.7 s at 30 frames per second are 81 frames
        "height": 720,  # the shorter side of the working grid; a smaller video keeps its size
        "exposure_s": None,  # what is known about the camera; None keeps what the clip says
        "readout_s": None,
        "view": None,
    },
)
def clip(job: Job) -> None:
    from ..contract import media
    from . import checks

    given, want = job.load("clip"), job.params
    times, even = checks.steady_times(given.t)  # of the whole clip, so that a part of it runs on the same clock
    part = checks.segment(times, want["start_s"], want["duration_s"])
    if part is None:
        raise Refused("clip_too_short", f"{want['duration_s']} s from {want['start_s']} s on; it has {times[-1]:.2f} s")
    first, stop = part
    video = media.probe(given.video)
    known = {name: want[name] for name in ("exposure_s", "readout_s", "view") if want[name] is not None}
    cut = dataclasses.replace(
        given,
        size=checks.working_size(video["width"], video["height"], want["height"]),
        t=times[first:stop] - times[first],
        first_frame=given.first_frame + first,
        **known,
    )
    # From here on only the part itself is looked at: of a held-out clip the rest is nobody's business.
    frames = cut.read()
    again = checks.repeated(frames)
    if len(again) > max(2, 0.02 * len(frames)):
        raise Refused(
            "repeated_frames", f"{len(again)} of {len(frames)} frames repeat the one before, first {again[:5]}"
        )
    motion = checks.camera_motion(frames, np.unique(np.linspace(1, len(frames) - 1, 12).astype(int)))
    if np.nanmax(motion, initial=0) > 0.5:
        raise Refused("moving_camera", f"the background moves by {np.nanmax(motion):.1f} px; put the camera on a stand")
    cut.static_camera = None if np.isnan(motion).any() else True
    job.save("clip", cut)
    job.note(
        frames=len(frames), even_clock=even, repeated_frames=again, camera_moves_px=round(float(np.max(motion)), 2)
    )
