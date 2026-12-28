"""How near a computed crash comes to the real one, by the limits of `gates-crash.toml`."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...contract import (
    Appearance,
    Archive,
    Camera,
    Clip,
    Course,
    Impact,
    Job,
    Refused,
    Report,
    Runtime,
    Structure,
    Tracks,
    module,
)

if TYPE_CHECKING:
    from .rules import Rules


@module(
    "crash.exam.watch",
    inputs={"clip": Clip, "impact": Impact},
    outputs={"tracks": Tracks},
    params={"clear_s": 0.001},  # so long before the touch, and the sigma of it, the targets are looked for
    runtime=Runtime(cpu=2.0, memory_gb=6.0, timeout_s=1800),
)
def watch(job: Job) -> None:
    """The round targets of the film, each found by itself in the last picture before the touch and followed to both ends. Nothing computed is looked at."""
    import numpy as np

    from . import targets

    clip, impact = job.load("clip"), job.load("impact")
    if impact.touch_s is None:
        raise Refused("no_touch", "nobody has found the first touch in this film")
    until = impact.touch_s.value - 2 * impact.touch_s.sigma - job.params["clear_s"]
    start = int(np.searchsorted(clip.t, until, side="right")) - 1
    if start < 2:
        raise Refused("no_run_up", "the film shows no two pictures of the car before the touch")
    grey = np.array([0.299, 0.587, 0.114], np.float32)
    pictures = clip.read()
    read = lambda k: pictures[k].astype(np.float32) @ grey
    found = targets.find(read(start))
    if not found:
        raise Refused("no_target", "no round target in four quarters is seen in the picture before the touch")
    rows = targets.follow(read, len(clip), start, found)
    uv = np.array([[(np.nan, np.nan) if c is None else (c.x, c.y) for c in row] for row in rows])
    times, beside = targets.SAID
    sigma = np.array([[np.nan if c is None else np.hypot(times * c.sigma, beside) for c in row] for row in rows])
    uv[~np.isfinite(sigma)] = np.nan
    run_up = np.nanmax(uv[: start + 1], axis=0) - np.nanmin(uv[: start + 1], axis=0)
    seen = np.isfinite(sigma)
    job.save("tracks", Tracks(
        size=clip.size, objects=["target"], frames=np.arange(len(clip)), t=clip.t, uv=uv, visible=seen, sigma=sigma,
        object=np.zeros(len(found), int), start=np.full(len(found), start), moves=np.linalg.norm(run_up, axis=1) > 1.0,
    ))  # fmt: skip
    job.note(targets=len(found), start=start, seen_share=round(float(seen.mean()), 3))


COMPARED = {
    "clip": Clip,
    "camera": Camera,
    "structure": Structure,
    "impact": Impact,
    "course": Course,
    "tracks": Tracks,
    "before": Report,
}


@module(
    "crash.exam.score",
    inputs={**COMPARED, "channels": Archive, "second": Archive, "appearance": Appearance},
    optional=("second", "before", "appearance"),
    outputs={"report": Report},
    params={
        "file": "gates-crash.toml",
        "sha256": "",
        "gates": ["film", "crash", "lab", "run"],
        "course": "A",
        "remark": "",
    },
    runtime=Runtime(cpu=2.0, memory_gb=8.0),
    uses=("evaluate",),
)
def score(job: Job) -> None:
    """A computed course against the film, the laboratory's channels and its tape measure, line by line.

    `file` and its `sha256` name the limits, `gates` the sets of them. `channels` is the zip of the test, `second` that of another car in the same
    test, `appearance` the hall without the car, for the outline of the whole car. `course` is "A" for the car as published and "B" for the one
    with fitted steel; of B the report says for every line what the fit could know. `before` is the last report of this exam, whatever it said:
    every course that was ever scored stays in the list, each with its settings and with `remark`. A course by a formula gets numbers and no
    verdict."""
    from .rules import Rules

    _compare(job, "5677", Rules.read(job.params["file"]), job.params["gates"])


@module(
    "crash.exam.unseal",
    inputs=COMPARED,
    outputs={"report": Report},
    params={
        "file": "gates-crash.toml",
        "sha256": "",
        "course": "",  # "A" or "B"
        "trigger_picture": 0,  # as the caption of picture 1 says it
        "most_m": 0.0,  # the largest static crush in the record: `python -m real2sim.crash.exam.sealed crush RECORD`
        "remark": "",
    },
    runtime=Runtime(cpu=2.0, memory_gb=8.0),
    uses=("evaluate",),
)
def unseal(job: Job) -> None:
    """The one score of a course on the sealed test, by the six lines of `[[sealed]]`. `clip` and `tracks` are of the whole film, `camera` and `impact` of the copy
    that `crash.exam.cut` made, or they are refused. `before` is the last report of `crash.exam.score`: a course that was not scored there with the
    same settings is refused, and so is a second score."""
    from dataclasses import replace

    from . import run, sealed, verdict
    from .rules import Rules, admitted, made

    p, rules = job.params, Rules.read(job.params["file"])
    sealed.admit(job.load("impact"), admitted(p["file"]))
    course = job.load("course")
    verdict.counts(course, run.made_share(course), made(p["file"]))
    camera = job.load("camera")
    if len(camera.t) != p["trigger_picture"] - 2:
        raise Refused(
            "saw_too_much",
            f"the camera knows {len(camera.t)} pictures; the copy ends two before picture {p['trigger_picture']}",
        )
    if not p["most_m"] > 0:
        raise Refused("no_crush", "the largest static crush of the record is not given")
    _compare(
        job, "6059", replace(rules, trigger_picture=p["trigger_picture"], most_m=p["most_m"], six_m=()), ["sealed"]
    )


def _compare(job: Job, test: str, rules: Rules, sets: list[str]) -> None:
    import functools
    from dataclasses import replace

    from ...contract import media
    from ...evaluate import gates
    from . import outline, sheet, verdict
    from . import score as work
    from .rules import beside_b, every_line, fit, made

    want, clip, course = job.params, job.load("clip"), job.load("course")
    lines = gates.read(want["file"], want["sha256"], sets)
    clocked = {line["metric"]: line["clock"] for line in every_line(want["file"]) if "clock" in line}
    lines = [
        {"clock": clocked.get(line["metric"], 0.0)} | line for line in lines
    ]  # the sealed ones are lines from above
    car, impact, tracks = (job.load(name) for name in ("structure", "impact", "tracks"))
    verdict.fits(course, car)
    before = job.load("before") if "before" in job.inputs else None
    earlier = verdict.history(before.notes if before else [])
    this = verdict.entry(course, test, want["course"], want["remark"])
    if test == "6059":
        verdict.once(earlier, this)
    camera = replace(job.load("camera"), t=clip.t)  # it stands still, whichever pictures it was found on
    channels, second = (job.load(name).file if name in job.inputs else None for name in ("channels", "second"))
    given = work.Given(car, course, impact, camera, tracks, channels, rules)
    given.check()
    touch = impact.touch_s
    clocks = [work.at(given, touch.value + by * touch.sigma) for by in (0, -1, 1)]
    folds = any(line["metric"] == "film/bonnet_rms_mm" for line in lines)
    picture = functools.cache(lambda k: clip.read(k, k + 1)[0])  # the three clocks ask for the same ones
    edges = [outline.compare(given, its.seen, picture) if folds else outline.Edges() for its in clocks]
    alike = work.always(given)
    numbers = [its.numbers | edge.numbers | alike for its, edge in zip(clocks, edges)]
    empty = job.load("appearance") if "appearance" in job.inputs else None
    numbers[0] |= outline.whole(given, clocks[0].seen, picture, empty)
    sigmas = work.sigmas(given, list(zip(clocks, numbers)))
    judged = verdict.judge(lines, *numbers, touch.sigma, rules.touch_sigma_s, sigmas)
    here, knew = clocks[0], verdict.words(fit(want["file"])) if want["course"] == "B" else {}
    records, beside = work.others(given, here, second)

    metrics = numbers[0] | {"film/touch_ms": here.touch * 1e3, "film/touch_sigma_ms": touch.sigma * 1e3}
    metrics |= {"film/scale_sigma_share": camera.scale_sigma}
    metrics |= {f"sigma/{name}": x for name, x in sigmas.items()}
    metrics |= {f"real/{name}": x for name, x in work.measured(given, here).items()}
    metrics |= {f"{who}/{name}": x for who, its in beside.items() for name, x in its.items()}
    share, limits = metrics["run/made_share"], made(want["file"])
    why_not = verdict.no_course(course, share, limits)
    said = f"{why_not}: numbers, and no verdict" if why_not else verdict.counted(judged)
    with_it = (
        [f"it has made {share:.1%} of the energy that it began with"] if share and share > limits["told_from"] else []
    )
    notes = [
        f"{said}: {want['file']}, sha256 {want['sha256']}",
        *with_it,
        *([f"fitted steel: {beside_b(want['file'])}"] if want["course"] == "B" else []),
        *verdict.told(judged, beside, knew),
        *verdict.listed(earlier, this | {"verdict": said}),
        "the makers of the car model compared it with this test themselves: it is an exam for the engine and for us, not for the model",
        *(f"not compared: {why}" for why in here.seen.left_out),
    ]
    metrics = {name: None if x is None else float(x) for name, x in metrics.items()}
    job.save("report", Report(metrics, [] if why_not else [its.gate for its in judged], notes=notes))
    shown = sheet.draw(given, here, records, edges[0], judged, clip, knew, why_not)
    media.write_image(job.outputs["report"] / "exam.png", shown)
    job.note(engine=course.engine, verdict=said, **({"terms": course.terms} if course.terms else {}))


@module(
    "crash.exam.steel",
    inputs={
        "clip": Clip,
        "camera": Camera,
        "structure": Structure,
        "impact": Impact,
        "tracks": Tracks,
        "report": Report,
        "strongest": Course,
        "middle": Course,
        "softest": Course,
    },
    outputs={"report": Report},
    params={"file": "gates-crash.toml", "sha256": ""},
    runtime=Runtime(cpu=2.0, memory_gb=12.0),
    uses=("evaluate",),
)
def steel(job: Job) -> None:
    """The factor on the strength of the steel for course B, by the procedure of `[fit]`: `strongest`, `middle` and `softest` are the courses at its
    `courses`, the first of them course A, and `report` is the score of A. Refuses where the procedure says that there is no B."""
    from dataclasses import replace

    from ...evaluate import gates
    from . import places, verdict
    from . import steel as work
    from .rules import Rules, beside_b, fit

    file, rule = job.params["file"], fit(job.params["file"])
    gates.read(file, job.params["sha256"], ["film"])
    work.allowed(job.load("report"), rule["makers_most"])
    clip, car, impact, tracks = (job.load(name) for name in ("clip", "structure", "impact", "tracks"))
    if impact.touch_s is None:
        raise Refused("no_touch", "nobody has found the first touch in this film")
    camera, courses = (
        replace(job.load("camera"), t=clip.t),
        [job.load(name) for name in ("strongest", "middle", "softest")],
    )
    alike = lambda course: (course.engine, {name: x for name, x in course.settings.items() if name != "change"})
    for its in courses:
        verdict.fits(its, car)
    if any(alike(its) != alike(courses[0]) for its in courses):
        raise Refused("other_settings", "the three courses differ in more than their steel")
    change, factors = rule["number"]["change"], rule["number"]["courses"]
    for course, factor in zip(courses, factors):
        had = verdict.told_to(course).get("change")
        if had != {change: factor} and (had != {} or factor != 1.0):
            raise Refused("other_steel", f"the engine was told {had}, and not {change} = {factor}")
    seen = [places.follow(car, course, impact, camera, tracks, impact.touch_s.value) for course in courses]
    found = work.find(seen, factors, Rules.read(file), rule["grows_least"], rule["smooth_most"])
    metrics = {"factor": found.factor} | {f"foretold/film/{name}": x for name, x in found.foretold.items()}
    metrics |= {f"tried/{factor}": x for factor, x in zip(factors, found.tried)}
    said = f"course B: {change} = {found.factor}. One course at this factor, whatever it scores, and no second round"
    job.save(
        "report",
        Report(
            metrics,
            notes=[said, beside_b(file), f"read: {', '.join(rule['reads'])}, and nothing else that was measured"],
        ),
    )
    job.note(factor=found.factor)


@module("crash.exam.first", inputs={"clip": Clip}, outputs={"report": Report}, params={"test": "6059"})  # or "7145"
def first(job: Job) -> None:
    """Picture 1 of a sealed film and nothing else, as `picture-1.png` in the report's folder: for its caption, which names the day and the picture of
    the trigger ("T0: 21"), and for where the pole stands."""
    from ...contract import media
    from . import sealed

    clip = job.load("clip")
    day = sealed.DAYS[job.params["test"]]
    said = f"read the caption of picture-1.png. The day has to be {day}: if it is another one, there is no sealed test"
    job.save("report", Report({"opened_pictures": 1.0}, notes=[said, "opened for this: picture 1, counted from 1"]))
    media.write_image(job.outputs["report"] / "picture-1.png", sealed.first_picture(clip.video, clip.size))


@module(
    "crash.exam.cut",
    inputs={"clip": Clip},
    outputs={"clip": Clip},
    params={"day": "", "trigger_picture": 0},  # as the caption of picture 1 says them; pictures count from 1
    uses=("fall",),
)
def cut(job: Job) -> None:
    """The sealed film up to the second picture before the trigger, as a film of its own: all that camera, place, speed and touch may be found on."""
    import dataclasses

    from ...fall.cut import cut as copy
    from . import sealed

    clip, trigger = job.load("clip"), job.params["trigger_picture"]
    if job.params["day"] != (day := sealed.DAYS["6059"]):
        raise Refused("other_film", f"the caption says {job.params['day'] or 'nothing'}, the crash was on {day}")
    last = trigger - 2  # counted from 1
    if last < 2 or trigger > len(clip) or clip.first_frame:
        raise Refused("no_run_up", f"the trigger is picture {trigger} of {len(clip)}")
    video = copy(clip.video, last - 1, job.scratch / "before.mp4")
    source = {**clip.source, "cut_after_picture": last}
    job.save("clip", dataclasses.replace(clip, video=video, t=clip.t[:last], holdout=False, source=source))
    job.note(pictures=last)


@module(
    "crash.exam.admit",
    inputs={"impact": Impact},
    outputs={"impact": Impact},
    params={"file": "gates-crash.toml", "sha256": ""},
    uses=("evaluate",),
)
def admit(job: Job) -> None:
    """The impact that the camera found in the copy of the sealed film, as it came, if its speed is that of the record. For the engine, which computes for hours."""
    from ...evaluate import gates
    from . import sealed
    from .rules import admitted

    impact, file = job.load("impact"), job.params["file"]
    gates.read(file, job.params["sha256"], ["sealed"])
    off = sealed.admit(impact, admitted(file))
    job.save("impact", impact)
    job.note(speed_kmh=round(impact.speed.value * 3.6, 2), off_share=round(off, 4))


@module(
    "crash.exam.pole",
    inputs={
        "structure": Structure,
        "course": Course,
        "channels": Archive,
        "wall": Archive,
        "other": Archive,
        "before": Report,
        "nearer": Course,
        "farther": Course,
    },
    optional=("nearer", "farther"),
    outputs={"report": Report},
    params={
        "file": "gates-crash-pole.toml",
        "sha256": "",
        "course": "",  # "A" or "B"
        "door_m": [],  # how far the left door was pushed back, above and below: `python -m real2sim.crash.exam.sealed door RECORD`
        "remark": "",
    },
    runtime=Runtime(cpu=2.0, memory_gb=6.0),
    uses=("evaluate",),
)
def into_pole(job: Job) -> None:
    """The one score of a course on the sealed test with a pole: is it worth more than a guess without computing? `channels` are those of that test,
    `wall` those of test 5677, which the guess is made of, `other` those of test 7144, another car against the same pole. `before` is the last report
    of `crash.exam.score`: a course that was not scored there with the same settings is refused, and so is a second score. `nearer` and `farther` are the
    two neighbours, with the pole nearer to the car's middle and farther from it: told, and never counted."""
    from ...contract import media
    from ...evaluate import gates
    from . import after, pole, run, sheet, verdict
    from .rules import made as may_make

    want, car, course = job.params, job.load("structure"), job.load("course")
    verdict.fits(course, car)
    lines = [line | {"clock": 1.0} for line in gates.read(want["file"], want["sha256"], ["pole"])]
    if len(want["door_m"]) != 2:
        raise Refused("no_door", "nobody says how far the left door was pushed back by the record")
    this = verdict.entry(course, "7145", want["course"], want["remark"])
    earlier = verdict.history(job.load("before").notes)
    verdict.once(earlier, this)
    rules, opened = pole.Rules.read(want["file"]), pole.opened(want["file"])
    # all that can be wrong with a course is found before the sealed channels are opened
    place, turned = opened["pole_left_mm"], opened["turned_deg"]
    courses = {place[0]: course}
    for name, mm in zip(("nearer", "farther"), opened["beside_mm"]):
        if name in job.inputs:
            courses[mm] = job.load(name)
    computed, pushed = {}, {}
    for mm, its in courses.items():
        verdict.fits(its, car)
        verdict.alike(its, course)
        verdict.counts(its, run.made_share(its), may_make())
        pole.told_right(its, car, mm, turned[0])
        computed[mm], pushed[mm] = pole.computed(its, car, rules), after.nearer(car, its, pole.DOOR, pole.ENDS)
        if computed[mm].agrees < 0:
            raise Refused(
                "other_side", "the car turns to one side by its sensors ahead and to the other by those across"
            )
    made = computed[place[0]]
    channels, others = job.load("channels").file, job.load("other").file
    guess = pole.guessed(job.load("wall").file, rules)
    real = [pole.measured(channels, touch, rules) for touch in (0.0, -rules.clock_s, rules.clock_s)]
    score = lambda truth, its, back: pole.compare(truth.sums, its.sums, guess, rules) | pole.door(door_m, back, rules)
    door_m = want["door_m"]
    numbers = [score(truth, made, pushed[place[0]]) for truth in real]
    near = {mm: score(real[0], its, pushed[mm]) for mm, its in computed.items() if its is not made}
    judged = verdict.judge(lines, *numbers, rules.clock_s, rules.clock_s, {})
    other = pole.measured(others, 0.0, rules)
    beside = score(real[0], other, rules.other_door_m)
    said, off = verdict.counted(judged), pole.guess_off(numbers[0])
    hangs = pole.neighbours(numbers[0], near, opened["apart_most"])
    notes = [
        f"{said}: {want['file']}, sha256 {want['sha256']}",
        *(
            line + (f"; the guess is {off[name]} off" if (name := its.line["metric"]) in off else "") + hangs[name]
            for line, its in zip(verdict.told(judged, {"other": beside}, {}), judged)
        ),
        "every number is how wrong the computed crash is over how wrong the guess is, which knows test 5677 against a wall and computes nothing",
        f"by picture 1 of the sealed film the pole passes the front axle {place[0]} mm (sigma {place[1]}) to the left of the car's middle, and the car is turned by {turned[0]} degrees (sigma {turned[1]}). The engine was told the same",
        *verdict.listed(earlier, this | {"verdict": said}),
        *pole.names(channels, rules),
        f"the car turns alike by its sensors ahead and across: {real[0].agrees:.2f} of 1 for the real one, {made.agrees:.2f} for the computed one",
    ]
    metrics = numbers[0] | {
        f"other/{name.removeprefix('pole/')}": x for name, x in beside.items() if "guess" not in name
    }
    metrics |= {f"pole/door_{end}_mm": x and x * 1e3 for end, x in zip(("upper", "lower"), pushed[place[0]])}
    metrics |= {
        f"at_{mm}/{name.removeprefix('pole/')}": x
        for mm, its in near.items()
        for name, x in its.items()
        if "guess" not in name
    }
    job.save("report", Report(metrics, [its.gate for its in judged], notes=notes))
    shown = pole.curves({"real": real[0].sums, "computed": made.sums, "guess": guess, "other": other.sums}, rules)
    image = sheet.draw_curves(
        "A computed crash into a pole beside the real one",
        f"{course.origin or course.engine}; {said}",
        shown,
        judged,
        off,
        beside,
        list(near.values()),
        1e3 * rules.span_s[1],
    )
    media.write_image(job.outputs["report"] / "exam.png", image)
    job.note(engine=course.engine, verdict=said, **({"terms": course.terms} if course.terms else {}))
