"""`track.poses`: where every body is in every frame of a clip."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from ..contract import Assets, Camera, Clip, Job, Masks, Poses, Refused, Runtime, module
from .shot import Shutter
from .solve import solve

CORES = 8


@module(
    "track.poses",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"poses": Poses},
    params={
        "still": None,  # [first, stop) frames in which nothing has moved yet; None: where the start poses do not change
        "rest": None,  # [first, stop) frames after everything has come to rest; None: the same
        "driver": None,  # [first, stop) frames in which the driver turns evenly and touches nothing; None: `still`
        "exposure_s": None,  # how long the shutter was open, and how much later the last row was read than the first:
        "readout_s": None,  # both have to be known, from here or from the clip; None: what the clip says
    },
    runtime=Runtime(where="modal", cpu=CORES, memory_gb=8, timeout_s=900),
    uses=("register",),  # its fit of a known body to a picture
)
def poses(job: Job) -> None:
    """The input `poses` tells where the bodies stand in the first frame and, if it can, where they lie in the last."""
    for library in ("OMP", "OPENBLAS", "MKL"):  # read when numpy is loaded, so it takes a new process
        os.environ[f"{library}_NUM_THREADS"] = "1"
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as alone:
        out, notes = alone.submit(_solve, job.inputs, job.params).result()
    job.save("poses", out)
    job.note(**notes)


def _solve(inputs: dict[str, Path], params: dict[str, Any]) -> tuple[Poses, dict[str, Any]]:
    kinds = {"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses}
    clip, masks, camera, assets, start = (kind.load(inputs[name]) for name, kind in kinds.items())
    workers = min(CORES, len(os.sched_getaffinity(0)))
    still, rest, driver = (params[k] and (params[k][0], params[k][1] - 1) for k in ("still", "rest", "driver"))
    shutter = shutter_of(clip, params["exposure_s"], params["readout_s"])
    out, notes = solve(
        clip, masks, camera, assets, start, shutter, still=still, resting=rest, driver=driver, workers=workers
    )
    return out, {"shutter": "given, not measured"} | notes


def shutter_of(clip: Clip, exposure_s: float | None, readout_s: float | None) -> Shutter:
    """The two times as given, else as the clip has them. They cannot be guessed: a wrong one shifts and turns whatever moves."""
    times = [
        own if given is None else given for given, own in ((exposure_s, clip.exposure_s), (readout_s, clip.readout_s))
    ]
    if None in times:
        raise Refused(
            "no_shutter", "exposure_s and readout_s are neither in the clip nor given, and they are not measured here"
        )
    return Shutter(*map(float, times))
