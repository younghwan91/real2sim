"""`crash.camera.solve`: the camera of a crash test and all that an engine is told, from the pictures before the first touch.
`crash.camera.beside`: another camera that filmed the same crash, in the same world."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...contract import Camera, Clip, Impact, Job, Refused, Runtime, Structure, module

if TYPE_CHECKING:
    from .film import Film


@module(
    "crash.camera.solve",
    inputs={"clip": Clip, "structure": Structure},
    outputs={"camera": Camera, "impact": Impact},
    params={
        # The first and the last picture in which the car certainly touches nothing yet, no other is looked at; None: all of the clip
        "free": [0, 18],
        "letters": [],  # boxes [x0, y0, x1, y1] px of what is written into the pictures
        # The next two are measurements of one test, so they have no defaults.
        # Where the camera was measured to stand, m: { from_wall, beside = to the right of the car's way, below 0 to its left, above = over the
        # floor, sigma = of the last two }, and { f_px = its focal length, to a sixth }
        "stands": None,
        # The sheet on the face of the wall, m: { width, height, above = its lower edge over the floor, sheet = its thickness, depth = of the wall }
        "wall": None,
        "askew": 0.0,  # rad, by how much the car's way is turned to its left from where its nose points
        "strict": False,  # True: a result that does not trust itself is no result, for a run that nobody watches
        "friction": 0.6,  # these four are only handed on
        "load": [],  # what the car carries beyond its model: { name, kg, place = [x, y, z] in its own frame }
        "end_s": None,  # s after the first touch; None: to the end of the clip
        "change": {},  # an experiment, as in `Impact.change`
    },
    uses=("softshape",),
    runtime=Runtime(cpu=2.0, memory_gb=8.0, timeout_s=1800),
)
def solve(job: Job) -> None:
    from . import solve as inner
    from .outside import body_of

    clip, want = job.load("clip"), job.params
    _told(want, "stands", "wall")
    film, last = _film(clip, want)
    stands = inner.Stands(**want["stands"], askew=want["askew"])
    found = inner.find(film, body_of(job.load("structure")), stands, want["wall"])
    job.save("camera", inner.camera(found, clip.t))
    job.save("impact", inner.impact(found, clip.t, last, want))
    job.note(trust=_trust(inner.doubts(found), want["strict"]), **inner.numbers(found))


@module(
    "crash.camera.beside",
    inputs={"clip": Clip, "structure": Structure, "impact": Impact},
    outputs={"camera": Camera},
    params={
        "free": [0, 18],  # as above, for this film; its clock is that of the first one
        "letters": [],
        # { place = where the camera was measured to stand, at = what lies in the middle of its picture, each [m before the wall, m to the right of
        # the car's way, m above the floor], sigma = m, of the place, f_px = its focal length, to a sixth, turn = degrees by which the picture
        # is turned: 180 for a camera under a glass floor that has the car's right side up }
        "stands": None,
        "strict": False,
        "coloured": [],  # patterns for the names of parts that this film shows in a colour of their own; none: the painted ones
    },
    uses=("softshape",),
    runtime=Runtime(cpu=2.0, memory_gb=8.0, timeout_s=1800),
)
def beside(job: Job) -> None:
    from . import beside as inner
    from .outside import body_of

    clip, car, impact, want = job.load("clip"), job.load("structure"), job.load("impact"), job.params
    _told(want, "stands")
    film, last = _film(clip, want)
    body = body_of(car, want["coloured"])
    found = inner.find(film, body, car, impact, float(clip.t[last]), inner.Stands(**want["stands"]))
    job.save("camera", inner.camera(found, clip.t))
    job.note(trust=_trust(inner.doubts(found, impact), want["strict"]), **inner.numbers(found))


def _film(clip: Clip, want: dict) -> tuple[Film, int]:
    """The pictures that may be looked at, and the number of the last one."""
    from .film import Film

    first, last = want["free"] or (0, len(clip) - 1)
    pictures, letters = clip.read(first, last + 1), tuple(map(tuple, want["letters"]))
    return Film(pictures, clip.t[first : last + 1] - clip.t[last], letters), last


def _told(want: dict, *names: str) -> None:
    if missing := [name for name in names if not want[name]]:
        raise Refused("not_told", f"the recipe has to give {' and '.join(missing)} of this test")


def _trust(doubts: list[str], strict: bool) -> str:
    if doubts and strict:
        raise Refused("doubtful", "; ".join(doubts))
    return "no: " + "; ".join(doubts) if doubts else "yes: everything that can be tested agrees"
