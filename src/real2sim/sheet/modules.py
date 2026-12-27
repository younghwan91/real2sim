"""A thin sheet that a hand lays down. `sheet.place`: the sheet and what holds it as things of the scene. `sheet.scene`: the scene of the
sheet alone, with what stands still around it. `sheet.roll`: one run of it. `sheet.join`: two runs of one clip as one."""

from __future__ import annotations

from ..contract import Assets, Camera, Clip, Job, Params, Poses, Refused, Rollout, Runtime, Scene, module


@module(
    "sheet.place",
    inputs={"clip": Clip, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"assets": Assets, "poses": Poses},
    params={
        "colour_at": None,  # [x, y] px, a place on the sheet in the first picture
        "holder": None,  # [x0, y0, x1, y1] px, the lower end of what holds the sheet, in the first picture
        "jaws": None,  # [x0, x1, y] px, between which columns it holds the sheet and down to which row, there
        "axis": None,  # [[x, y], [x, y]] px, a place low on it and one high on it, there
        "below": None,  # id of the thing on which the sheet is laid
        "still_until": 0,  # the last frame in which nothing has moved
        "flat_until": None,  # the last frame in which nothing but an even wall lies behind the edges of the sheet
        "last": None,  # the last frame of the measured way, before any sign that the sheet touches
        "touch": None,  # the frame, with its fraction, in which it first touches: it tells the distance
        "readout_s": None,  # None: what the clip says
        # What is drawn of the holder above the last picture before the touch. bar: a black bar, for a film that is judged as a
        # prediction. film: photographed later, at `handle_at` = {frame, tip = [x, y] px, size = how much larger it is there}
        "handle": "bar",
        "handle_at": None,
        "thickness_m": 3.2e-4,
        "material": "card",
        "surface": "paper",
        "cell_m": 0.009,
        "fine_m": 0.002,
    },
    runtime=Runtime(cpu=2, memory_gb=3, timeout_s=300),
)
def place(job: Job) -> None:
    from .place import found

    needed = ("colour_at", "holder", "jaws", "axis", "below", "flat_until", "last", "touch")
    if lacking := [name for name in needed if job.params[name] is None]:
        raise Refused("not_said", f"the recipe has to say {', '.join(lacking)}")
    given = (job.load(name) for name in ("clip", "camera", "assets", "poses"))
    assets, poses, notes = found(*given, job.scratch, job.params)
    job.save("assets", assets)
    job.save("poses", poses)
    job.note(**notes)


@module(
    "sheet.scene",
    inputs={"camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"scene": Scene},
    params={
        "t0": 0.0,
        # [first, last] frames in which the hand goes down evenly and nothing has touched: from the last pose on it goes on like this
        "even": None,
        "seconds": None,  # how long it lasts; None: until the clip ends
        "record_hz": 480.0,
        "soft_hz": 60.0,
    },
    uses=("scene",),
)
def scene(job: Job) -> None:
    from .hand import scene as build

    made, notes = build(job.load("camera"), job.load("assets"), job.load("poses"), job.scratch, **job.params)
    job.save("scene", made)
    job.note(**notes)


@module(
    "sheet.roll",
    inputs={"scene": Scene, "params": Params},
    outputs={"rollout": Rollout},
    runtime=Runtime(cpu=1, memory_gb=2, timeout_s=300),
    uses=("engines.mujoco",),
)
def roll(job: Job) -> None:
    """A hand that lays the sheet down needs `/drivers/<id>:leads` among the params. Without it, it goes its way like a machine."""
    from .shell import load

    made = load(job.load("scene"), job.load("params")).run([{}])[0]
    if made is None:
        raise Refused("blew_up", "the simulation left the finite numbers")
    job.save("rollout", made)
    push = {i: float(abs(force).max()) for i, force in made.driver_force.items()}
    job.note(overlap_mm=round(1e3 * float(made.overlap.max()), 3), smallest_squeeze=round(float(made.squeeze.min()), 4),
             first_touch_s=made.contacts[0]["t"] if made.contacts else None, largest_push_n=push)  # fmt: skip


@module("sheet.join", inputs={"rollout": Rollout, "other": Rollout}, outputs={"rollout": Rollout}, uses=("scene",))
def join(job: Job) -> None:
    """Two parts of a picture whose things never touch, simulated apart. What stands still may be in both."""
    from .hand import joined

    job.save("rollout", joined(job.load("rollout"), job.load("other")))
