"""`ingest.clip`: the part of the video that is used, on the working grid, with a clock and a camera that were checked."""

from __future__ import annotations

import dataclasses

import numpy as np

from ..contract import Clip, Job, Refused, module

STILL = 0.5  # px by which the background of a camera on a stand may seem to move
TOLD = 3.0  # px up to which somebody may say why it seems to move though the camera stands: a hand cannot be explained away


@module(
    "ingest.clip",
    inputs={"clip": Clip},
    outputs={"clip": Clip},
    params={
        "rate_hz": None,  # pictures a second when they were taken, for a file that plays slower than life; None: as it plays
        "start_s": 0.0,
        "duration_s": None,  # None: to the end. 2.7 s at 30 frames per second are 81 frames
        "height": 720,  # the shorter side of the working grid; a smaller video keeps its size
        "enlarge": False,  # or is brought to that size, too, for a recipe whose numbers in px were read off a larger film of the same view
        "exposure_s": None,  # what is known about the camera; None keeps what the clip says
        "readout_s": None,
        "view": None,
        # [[x0, y0, x1, y1], ...] on the working grid: things that cannot move. The camera is then checked on them alone, for a
        # clip in which nearly everything else moves. A box needs edges in two directions.
        "still_in": None,
        # Why the camera stands although something still seems to move by a pixel or two, in words: "the holder shakes when it lets go".
        # Whoever writes this has looked. It goes into the notes beside what was measured.
        "still_because": None,
        # The step that finds out whether the camera stands, in words, for a film that a car fills and that nobody may look into. Here it stays open
        "still_by": None,
    },
)
def clip(job: Job) -> None:
    from ..contract import media
    from . import checks

    given, want = job.load("clip"), job.params
    if want["rate_hz"]:
        times, even = np.arange(len(given.t)) / want["rate_hz"], True
    else:
        times, even = checks.steady_times(given.t)  # of the whole clip, so that a part of it runs on the same clock
    part = checks.segment(times, want["start_s"], want["duration_s"])
    if part is None:
        raise Refused("clip_too_short", f"{want['duration_s']} s from {want['start_s']} s on; it has {times[-1]:.2f} s")
    first, stop = part
    video = media.probe(given.video)
    known = {name: want[name] for name in ("exposure_s", "readout_s", "view") if want[name] is not None}
    cut = dataclasses.replace(
        given,
        size=checks.working_size(video["width"], video["height"], want["height"], want["enlarge"]),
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
    job.note(frames=len(frames), even_clock=even, repeated_frames=again)
    if want["still_by"]:
        job.note(camera_checked_by=want["still_by"])
    else:
        cut.static_camera = _stands(job, frames)
    job.save("clip", cut)


def _stands(job: Job, frames: np.ndarray) -> bool | None:
    """Whether the camera stands; None: nothing in the pictures tells. One that moves is refused."""
    from . import checks

    boxes, why, (height, width) = job.params["still_in"], job.params["still_because"], frames.shape[1:3]
    if any(not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height) for x0, y0, x1, y1 in boxes or ()):
        raise ValueError(f"still_in: {boxes} do not all lie in the picture of {width} x {height} px")
    picks = np.unique(np.linspace(1, len(frames) - 1, 12).astype(int))
    motion = checks.motion_in(frames, picks, boxes) if boxes else checks.camera_motion(frames, picks)
    if boxes and np.isnan(motion).any():
        raise Refused("nothing_to_hold", "a box of `still_in` shows no edges in two directions; take a corner")
    moves = float(np.nanmax(motion, initial=0))
    if moves > (TOLD if why else STILL):
        raise Refused("moving_camera", f"the background moves by {moves:.1f} px; put the camera on a stand")
    if moves > STILL:
        job.note(camera_stands_because=why)
    job.note(camera_moves_px=round(float(np.max(motion)), 2))
    return None if np.isnan(motion).any() else True
