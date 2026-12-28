"""`crash.mock`: a course by a formula, for whoever cannot wait for an engine. `crash.staged`, `crash.draw` and `crash.filmed` make the film of
such a course, whose truth is then known."""

from __future__ import annotations

from ..contract import Camera, Clip, Course, Frames, Impact, Job, Refused, Runtime, Structure, module

MADE_UP = "made up by a formula, not computed by an engine: no result"


@module(
    "crash.mock",
    inputs={"structure": Structure, "impact": Impact},
    outputs={"course": Course},
    params={
        "begin_s": -0.024,  # before the first touch
        "rows_hz": 1000.0,  # rows of `Course.t` a second, as many as the film has pictures
        "strain_hz": 100.0,
    },
    runtime=Runtime(cpu=1.0, memory_gb=4.0),
)
def mock(job: Job) -> None:
    import numpy as np

    from .mock import course

    impact, want = job.load("impact"), job.params
    rows = np.arange(round((impact.end_s - want["begin_s"]) * want["rows_hz"]) + 1) / want["rows_hz"] + want["begin_s"]
    marks = np.arange(round(impact.end_s * want["strain_hz"]) + 1) / want["strain_hz"]
    made = course(job.load("structure"), impact, np.round(rows, 9), marks)
    made.terms = made.origin = MADE_UP
    job.save("course", made)
    job.note(terms=MADE_UP, **made.settings)


@module(
    "crash.placed",
    inputs={"course": Course, "structure": Structure, "impact": Impact, "within": Course},
    optional=("within",),
    outputs={"course": Course},
    runtime=Runtime(cpu=1.0, memory_gb=6.0),
)
def place(job: Job) -> None:
    """A course that an engine has computed before, in the world of this film. That of another car, obstacle or speed is refused. For the course
    of those who ride in a car `within` is that of the car, as it was before it was placed."""
    from .published import placed

    made, fit = placed(*(job.load(name) for name in job.module.inputs))
    job.save("course", made)
    job.note(origin=made.origin, **{name: round(value, 3) for name, value in fit.items()})
    if made.terms:
        job.note(terms=made.terms)


@module(
    "crash.staged",
    inputs={"structure": Structure},
    outputs={"camera": Camera, "impact": Impact},
    params={
        "size": [1536, 1024],
        "pictures": 120,
        "rate_hz": 1000.0,
        "speed": 15.65,  # m/s, 35 miles an hour
        "touch_s": 0.0213,  # on the clock of the film: between two pictures
        "wall_m": [0.5, 2.143, 1.378],  # depth, width, height
    },
)
def staged(job: Job) -> None:
    from . import drawn

    want = job.params
    camera = drawn.camera(tuple(want["size"]), want["pictures"], want["rate_hz"])
    end = float(camera.t[-1]) - want["touch_s"]
    job.save("camera", camera)
    job.save("impact", drawn.impact(job.load("structure"), want["speed"], want["touch_s"], end, want["wall_m"]))


@module(
    "crash.draw",
    inputs={"structure": Structure, "course": Course, "impact": Impact, "camera": Camera},
    outputs={"frames": Frames},
    params={
        "pick": None,  # only these pictures of the clip, [0, 95, 150]; None: all
        "fine": 2,  # places in a pixel, across and down; 5 for a film that is measured, which takes three times as long
    },
    runtime=Runtime(cpu=2.0, memory_gb=8.0, timeout_s=1800),
)
def draw(job: Job) -> None:
    """Plain colours in a hall, in a second a picture and without a graphics card: for drawn films and a quick look. A course may end
    before the film does, and then the pictures do."""
    import time

    from ..contract import media
    from .drawing import Drawing

    camera, impact, course = (job.load(name) for name in ("camera", "impact", "course"))
    times = camera.t if job.params["pick"] is None else camera.t[sorted(set(job.params["pick"]))]
    times = times[impact.since(times) <= course.t[-1]]
    if not len(times):
        raise Refused(
            "course_too_short",
            f"it ends {course.t[-1]:.3f} s after the touch, before the first picture that is asked for",
        )
    images, began = job.scratch / "images", time.perf_counter()
    images.mkdir()
    drawing = Drawing(job.load("structure"), course, impact, camera, job.params["fine"])
    for k, t in enumerate(times):
        media.write_image(images / f"{k:06d}.png", drawing.at(float(impact.since(t))))
    drawing.canvas.close()
    each = (time.perf_counter() - began) / len(times)
    job.save(
        "frames",
        Frames(
            images,
            camera.size,
            times,
            "full",
            renderer="crash.drawing@1",
            seconds_per_frame=each,
            about=[course.origin] if course.origin else [],
        ),
    )


@module(
    "crash.filmed",
    inputs={"frames": Frames},
    outputs={"clip": Clip},
    params={"stored_hz": 10.0, "noise": 1.5},  # as laboratories store them, slower than life; grey levels
)
def filmed(job: Job) -> None:
    """Drawn pictures as a video file, with the grain of a camera."""
    import numpy as np

    from ..contract import media

    frames, chance = job.load("frames"), np.random.default_rng(job.seed)
    count, hz = len(frames.t), job.params["stored_hz"]

    def pictures():
        for k in range(count):
            grain = chance.normal(0, job.params["noise"], (*frames.size[::-1], 1))
            yield np.clip(frames.read(k, k + 1)[0] + grain, 0, 255).round().astype(np.uint8)

    media.write_video(job.scratch / "film.mp4", pictures(), hz)
    job.save(
        "clip", Clip(job.scratch / "film.mp4", frames.size, np.arange(count) / hz, source={"drawn_by": frames.renderer})
    )
