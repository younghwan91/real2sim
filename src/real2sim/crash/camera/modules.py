"""`crash.camera.solve`: the camera of a crash test and all that an engine is told, from the pictures before the first touch."""

from __future__ import annotations

from ...contract import Camera, Clip, Impact, Job, Runtime, Structure, module


@module(
    "crash.camera.solve",
    inputs={"clip": Clip, "structure": Structure},
    outputs={"camera": Camera, "impact": Impact},
    params={
        "free": [0, 18],  # first and last picture in which the car certainly touches nothing yet; no other is looked at
        "letters": [],  # boxes [x0, y0, x1, y1] px of what is written into the pictures
        # Where the camera was measured to stand, m: before the wall, beside the car's way (to its right; below 0: to its left), above the
        # floor, and how well; and its focal length in px, to a sixth
        "stands": {"from_wall": 1.65, "beside": 6.19, "above": 1.48, "sigma": 0.04, "f_px": 1900.0},
        # The sheet on the face of the wall, m: its width and height, its lower edge above the floor, its thickness; and how deep the wall is
        "wall": {"width": 2.143, "height": 1.225, "above": 0.153, "sheet": 0.019, "depth": 0.5},
        "friction": 0.6,  # these three are only handed on
        "load": [],  # what the car carries beyond its model: { name, kg, place = [x, y, z] in its own frame }
        "end_s": None,  # s after the first touch; None: to the end of the clip
    },
    uses=("softshape",),
    runtime=Runtime(cpu=2.0, memory_gb=8.0, timeout_s=1800),
)
def solve(job: Job) -> None:
    from . import solve as inner
    from .film import Film
    from .outside import body_of

    clip, want = job.load("clip"), job.params
    first, last = want["free"]
    film = Film(clip.read(first, last + 1), clip.t[first : last + 1] - clip.t[last], tuple(map(tuple, want["letters"])))
    found = inner.find(film, body_of(job.load("structure")), inner.Stands(**want["stands"]), want["wall"])
    job.save("camera", inner.camera(found, clip.t))
    job.save("impact", inner.impact(found, clip.t, last, want))
    doubts = inner.doubts(found)
    trust = "no: " + "; ".join(doubts) if doubts else "yes: everything that can be tested agrees"
    job.note(trust=trust, **inner.numbers(found))
