"""`shapes.dress`: the turning stick as it looks close by, with its tape, for the renderer."""

from __future__ import annotations

from ..contract import Assets, Camera, Clip, Job, Masks, Poses, Runtime, module


@module(
    "shapes.dress",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"assets": Assets},
    params={
        "thing": "stick",  # what gets a new look: a stick that turns about a vertical axis
        "disc": "disc",  # the background object it lies on
        "rests": True,  # the bare wood touches the disc somewhere; False: its height is what its edges alone say
        "rounding_mm": None,  # of the wood's long edges; None: as on the asset's mesh
        "still": None,  # [[first, end], ...]: frames in which nothing else moves; None: all
        "step": 3,  # every how many frames one is read
        "tape": [],  # the strips that hold it, mm in the frame that turns with it, see `tape.sheet`; none: bare wood
        "pieces": [],  # wood that lies beside it: name, along, y, z, width, height, rounding, all mm
        "creases_mm": 0.25,  # how deep the tape is creased where it does not stick to the disc
        "per_mm": 10,  # texels
        "check": None,  # {frames = [...], window = [x0, y0, x1, y1]}: draw it there and note how many pixels are off
    },
    runtime=Runtime(where="modal", cpu=8, memory_gb=16, timeout_s=600),
)
def dress(job: Job) -> None:
    """Changes `visual`, `texture` and the mesh files of one asset. Its frame, collision shape, volume, inertia and surface stay, and
    so do all other assets."""
    from .dress import dressed

    job.save("assets", dressed(job))
