"""`riders.build`: two test dummies as they sat before the touch, their belts and their folded airbags. `riders.run`: where a computed crash takes
them, by a second, small run in the cabin that the first one moved. `riders.skin` and `riders.dress`: what a picture needs of them."""

from __future__ import annotations

from ..contract import Appearance, Archive, Course, Job, Refused, Runtime, Skin, Structure, module

STEP, EVERY, SAMPLE = 3e-6, 1e-3, 1e-4  # s: of the engine, between two pictures, between two samples of a history


@module(
    "riders.build",
    inputs={"structure": Structure},
    outputs={"riders": Structure, "folded": Archive},
    params={
        "seated": {},  # for "driver" and "passenger" what `seating.Seated` asks, but for the hands: measured before the test
        "late": [
            0.0,
            0.0,
            0.15,
        ],  # share of the time after which each pair of walls of the press closes: other ones, another folding of the same bag
        "ranks": 4,  # processes
    },
    uses=("car", "engines.courant"),
    runtime=Runtime(where="modal", image="engines.courant", cpu=4, memory_gb=4, timeout_s=1800),
)
def build(job: Job) -> None:
    import json

    import numpy as np

    from . import SOURCE, outcome, seen
    from .crew import crew, steering_wheel
    from .numbers import Numbers
    from .press import fold

    car, numbers, seated = job.load("structure"), Numbers(), job.params["seated"]
    members = crew(car, seated, numbers)
    ranks, late = job.params["ranks"], job.params["late"]
    folded = {m.name: fold(m.bag, numbers, job.scratch / m.name, ranks, late) for m in members}
    parts = seen.parts(members, steering_wheel(car))
    places = outcome.at_rest(parts, members, folded)
    job.save("riders", seen.structure(parts, places, members, SOURCE))
    kept = job.scratch / "folded.npz"
    np.savez(kept, seated=json.dumps(seated), **folded)
    job.save("folded", Archive(file=kept))
    job.note(folded_mm={name: (1e3 * np.ptp(x, axis=0)).round().tolist() for name, x in folded.items()})


@module(
    "riders.run",
    inputs={"structure": Structure, "course": Course, "riders": Structure, "folded": Archive},
    outputs={"course": Course},
    params={
        "ranks": 8,  # processes
        "hours": 0.8,  # it refuses when it is not done by then
        "end_s": None,  # s after the touch; None: as long as the course of the car goes
    },
    uses=("car", "engines.courant"),
    runtime=Runtime(where="modal", image="engines.courant", cpu=8, memory_gb=8, timeout_s=3600),
)
def run(job: Job) -> None:
    import json

    import numpy as np

    from ..engines.courant import RELEASE, solve
    from ..engines.courant.deck import RUN
    from . import outcome, records, seen
    from .compose import compose
    from .crew import crew, steering_wheel
    from .numbers import Numbers

    car, course, riders = (job.load(name) for name in ("structure", "course", "riders"))
    if not course.told:
        raise Refused(
            "untold", "the course does not say what its engine was told: how fast the car came, and where it stood"
        )
    if course.car != car.digest():
        raise Refused("other_car", "the course is of another car or another mesh")
    impact = course.impact  # the car's own, so that both courses are of one crash
    numbers, folder, ranks = Numbers(), job.scratch, job.params["ranks"]
    with np.load(job.load("folded").file) as kept:
        seated, folded = json.loads(str(kept["seated"])), {name: kept[name] for name in kept.files if name != "seated"}
    members, end = crew(car, seated, numbers), min(job.params["end_s"] or impact.end_s, float(course.t[-1]))
    made = compose(members, folded, car, course, impact, numbers, end)
    (folder / f"{RUN}_0000.rad").write_text(made.text)
    solve.start(folder, ranks)
    solve.orders(folder, 1, end, 0.0, EVERY, SAMPLE, STEP)
    if said := solve.go(folder, 1, ranks, 3600 * job.params["hours"]):
        raise Refused("engine_stopped", said[-600:])
    went, taken = records.went(folder, made.handles, end), records.histories(folder)
    ride = outcome.outcome(
        seen.parts(members, steering_wheel(car)), riders.nodes.astype(float), members, made, went, impact, course
    )
    ride.engine, ride.settings = f"opencourant@{RELEASE}", numbers.plain() | {"fires_s": round(made.fire, 5)}
    ride.settings["vents"] = records.vented(taken, made.handles)
    ride.signals = records.signals(taken, went, made.handles)
    ride.car, ride.told, ride.terms = riders.digest(), course.told, course.terms
    ride.origin = f"computed in the cabin of: {course.origin or course.engine}"
    job.save("course", ride)
    job.note(
        terms=ride.terms, fires_ms=round(1e3 * made.fire, 1), stands_off_mm=round(1e3 * made.stands_off(impact), 1),
        cabin_off_mm={name: [count, round(1e3 * most, 1), round(1e3 * all_, 1)] for name, (count, most, all_) in made.loose.items()},
        held_up=records.at_the_touch(taken, made.handles), lost_corners=outcome.lost(members, made.handles.cloth, went),
        **records.summary(taken, made.handles), **records.on_the_car(taken, made, went, course.t),
    )  # fmt: skip


@module(
    "riders.skin",
    inputs={"riders": Structure, "course": Course},
    outputs={"skin": Skin},
    runtime=Runtime(cpu=1.0, memory_gb=4.0),
    uses=("car", "engines.courant"),
)
def skin(job: Job) -> None:
    from .seen import skin as made

    job.save("skin", made(job.load("riders"), job.load("course")))


@module(
    "riders.dress",
    inputs={"appearance": Appearance},
    outputs={"appearance": Appearance},
    params={
        "colors": {}
    },  # paint -> [r, g, b] as a screen shows it in white light, where the film has it otherwise than the photographs
    runtime=Runtime(cpu=1.0, memory_gb=4.0),
)
def dress(job: Job) -> None:
    from .paint import PAINTS

    colors = job.params["colors"]
    if unknown := set(colors) - set(PAINTS):
        raise Refused("no_such_paint", f"{', '.join(sorted(unknown))}; there are {', '.join(PAINTS)}")
    appearance = job.load("appearance")
    appearance.materials |= {f"riders/{name}": paint.material(colors.get(name)) for name, paint in PAINTS.items()}
    job.save("appearance", appearance)
