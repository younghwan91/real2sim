"""The numbers that decide whether we may say the simulation is right, and the side-by-side video."""

from __future__ import annotations

from ..contract import (
    Appearance,
    Assets,
    Camera,
    Clip,
    Course,
    Frames,
    Impact,
    Job,
    Masks,
    Params,
    Poses,
    Refused,
    Report,
    Rollout,
    Runtime,
    Scene,
    Tracks,
    media,
    module,
)


@module(
    "evaluate.compare",
    inputs={"clip": Clip, "frames": Frames},
    outputs={"report": Report},
    params={"crop": [], "swap": False, "debug": False, "crf": 14, "sheet": [], "show": True, "event": [], "credit": ""},
    runtime=Runtime(cpu=4),
)
def compare(job: Job) -> None:
    """Real on the left, simulated on the right (`swap` turns them), each on the clip's own grid, one encoder for both.

    `crop` is x, y, width and height of the part of the picture that is shown, the same on both sides; empty: all of it.
    `debug` writes the clip's frame number into the corner of both panes. `sheet` lists frames of the clip: `sheet.png`
    in the report's folder shows them, real above simulated.

    That video is for judges and tools. `show.mp4` beside it is for people (`show = false` leaves it out): titles,
    both sides in real time, then the `event`, its first and its last frame, five times slower, then as one picture
    with a line that travels across it, the recording on its left. An empty `event` is the whole clip. `credit` says
    in the footer whose video it is.
    """
    from . import show, video

    clip, frames = job.load("clip"), job.load("frames")
    if crop := job.params["crop"]:
        clip, frames = video.Cut(clip, crop), video.Cut(frames, crop)
    path = job.scratch / "compare.mp4"
    pictures = video.side_by_side(clip, frames, job.params["swap"], job.params["debug"])
    media.write_video(path, pictures, clip.fps, job.params["crf"])
    metrics = {
        "frames": len(frames.t),
        "plate_share": frames.plate_share,
        "relit_share": frames.relit_share,
        "render_seconds_per_frame": frames.seconds_per_frame,
    } | dict(zip(("crop_x", "crop_y", "crop_width", "crop_height"), map(float, crop)))
    order = ("simulated", "real") if job.params["swap"] else ("real", "simulated")
    notes = [
        f"compare.mp4: {order[0]} on the left, {order[1]} on the right; drawn by {frames.renderer} ({frames.mode})",
        *frames.about,
    ]
    if crop:
        notes.append(
            f"both sides show columns {crop[0]} to {crop[0] + crop[2] - 1} and rows {crop[1]} to {crop[1] + crop[3] - 1}, and nothing else"
        )
    if job.params["show"]:
        for_people, rate, said = show.film(clip, frames, job.params["event"], job.params["credit"])
        notes.append(f"show.mp4: {said}")
    job.save("report", Report(metrics, compare=path, notes=notes))
    folder = job.outputs["report"]
    if job.params["show"]:
        media.write_video(folder / "show.mp4", for_people, rate, show.CRF)
    if job.params["sheet"]:
        media.write_image(folder / "sheet.png", video.sheet(clip, frames, job.params["sheet"]))


@module(
    "evaluate.views",
    inputs={
        "impact": Impact,
        "course": Course,
        "right": Clip,
        "right_drawn": Frames,
        "below": Clip,
        "below_drawn": Frames,
        "steel": Frames,
    },
    outputs={"report": Report},
    optional=("below", "below_drawn", "steel"),
    params={
        "crops": {},  # camera -> x, y, width and height of what is shown of it, on both sides: without what is written into the film
        "clear": {},  # camera -> the same for all that may be shown, where one picture has a page for itself; none: the crop
        "event": [],  # [first, last] pictures that are shown slowly, those after them five times faster; empty: all that were drawn
        "sheet": [],  # pictures that `<camera>.png` shows, real above simulated
        "credit": "",  # whose film and whose car it is
        "opened": "the steel below the outer panels",  # what one sees in the pictures of `steel`
        "about": [],  # sentences for the last page, beside those that came with the pictures
    },
    runtime=Runtime(cpu=4),
    uses=("crash", "render"),  # what is made up says so in their words, and the strain has their colours
)
def views(job: Job) -> None:
    """`show.mp4`, the film for people of a crash that several cameras saw. `steel` is the drawing of the camera `right` with the outer panels
    faded out."""
    from ..crash.modules import MADE_UP
    from ..render.plain import SCALE
    from . import video
    from . import views as shown
    from .page import WIDTH, unknown, width

    want, impact, course, steel = job.params, job.load("impact"), job.load("course"), job.load("steel")
    if impact.touch_s is None:
        raise Refused("no_clock", "nobody has measured when the first touch was in this film")
    credit = " ".join(want["credit"].split())
    if letters := unknown(credit):
        raise Refused("bad_credit", f"the font that comes with OpenCV has no {' '.join(letters)}")
    if (wide := width(credit, shown.SMALL)) > WIDTH - 40:
        raise Refused("bad_credit", f"it is {wide} px long and a page has {WIDTH - 40}: shorten it")
    seen, filmed = {}, shown.REAL
    for name, words in (("right", "seen from the right"), ("below", "seen from below, through the glass floor")):
        clip, drawn = job.load(name), job.load(f"{name}_drawn")
        if (clip is None) != (drawn is None):
            raise Refused(
                "half_a_pair", f"of the camera {name} only the {'drawing' if clip is None else 'film'} is there"
            )
        if clip is not None:
            seen[name] = shown.view(words, clip, drawn, want["crops"].get(name, []), want["event"])
            filmed = shown.DRAWN if "drawn_by" in clip.source else filmed
    first, clear = want["crops"].get("right", []), want["clear"].get("right", [])
    alone = shown.view("seen from the right", job.load("right"), job.load("right_drawn"),
                       shown.grown(first, clear, WIDTH / shown.HIGH), want["event"])  # fmt: skip
    if steel is not None and first:
        steel = video.Cut(steel, shown.grown(first, clear, (shown.LEGEND - shown.EDGE) / shown.HIGH))
    about = list(dict.fromkeys(line for one in seen.values() for line in one.frames.about)) + want["about"]
    title = shown.MADE_UP if course.made_up or MADE_UP in about else shown.COMPUTED
    if letters := unknown("".join([*about, want["opened"]])):
        raise Refused("bad_words", f"the font that comes with OpenCV has no {' '.join(letters)}")
    film = shown.Film(
        list(seen.values()), alone, steel, impact.touch_s.value, filmed, title, want["opened"], credit, SCALE, about
    )
    path = job.scratch / "show.mp4"
    media.write_video(path, film.pages(), shown.RATE, 17)
    metrics = {f"{name}/frames": len(one.t) for name, one in seen.items()}
    notes = [f"show.mp4: left {filmed.lower()}, right {course.engine}", *about]
    job.save("report", Report(metrics, compare=path, notes=notes))
    for name, one in seen.items():
        last = video.same_moments(one.clip, one.frames)[-1]
        if there := [number for number in want["sheet"] if number <= last]:  # a course may end before the film
            media.write_image(job.outputs["report"] / f"{name}.png", video.sheet(one.clip, one.frames, there))


@module(
    "evaluate.film",
    inputs={"frames": Frames, "clip": Clip},
    outputs={"clip": Clip},
    params={"crf": 14},
    runtime=Runtime(cpu=4),
)
def film(job: Job) -> None:
    """The render as a clip with the clock and the size of the real one, so that whatever reads a video can read a
    render."""
    import dataclasses

    from . import video

    clip, frames = job.load("clip"), job.load("frames")
    if len(video.same_moments(clip, frames)) < len(clip):
        raise Refused(
            "part_of_clip", "every frame of the clip has to be drawn: later steps count frames from its start"
        )
    path = job.scratch / "film.mp4"
    media.write_video(path, (frames.read(k, k + 1)[0] for k in range(len(clip))), clip.fps, job.params["crf"])
    source = {"drawn_by": frames.renderer, "mode": frames.mode}
    job.save("clip", dataclasses.replace(clip, video=path, first_frame=0, source=source))


@module(
    "evaluate.physics",
    inputs={
        "rollout": Rollout,
        "poses": Poses,
        "camera": Camera,
        "assets": Assets,
        "other_poses": Poses,
        "other_camera": Camera,
        "scene": Scene,
        "params": Params,
        "prior": Params,
    },
    optional=("other_poses", "other_camera", "scene", "params", "prior"),
    outputs={"report": Report},
    params={"engine": "mujoco", "scattered_runs": 32, "floor_mm": 0.1, "floor_deg": 0.1, "rest_limit": 0.04},
    runtime=Runtime(cpu=4),
    uses=("engines.{engine}",),
)
def physics(job: Job) -> None:
    """The rollout against the tracked `poses` of the take it simulates, and beside it what the same numbers say about
    things whose worth is known: `still`, a scene that never moves; `other_take`, a second real take (`other_poses`,
    through `other_camera` when it has one of its own); and, run here from `scene`, `first_guess`, the unfitted
    `prior`, and `wrong_friction`, the fitted `params` with every friction times 1.5.

    `scattered` says whether a pass was luck: the share of `scattered_runs` with the fitted `params` that end right
    when every body starts elsewhere by its measuring error and no less than the floor. Right is the same arrangement,
    and resting places within `rest_limit`, the limit of the clip's gate file."""
    import numpy as np

    from ..contract import load_engine
    from . import motion as see
    from . import physics as score

    rollout, poses, camera, assets = (job.load(name) for name in ("rollout", "poses", "camera", "assets"))
    if not (camera.metric and assets.metric and poses.metric):
        raise Refused("no_scale", "camera, assets and poses must be in metres: friction and time mean nothing without")

    def film(source: Rollout | Poses, through: Camera = camera) -> see.Motion:
        motion = see.film(source, assets, through, poses.frames, poses.t)
        if gaps := see.untracked(motion):
            missed = ", ".join(f"{body} between frames {a} and {b}" for body, (a, b) in gaps.items())
            raise Refused(
                "not_tracked", f"no pose while it begins to move: {missed}. A score needs the poses of a tracker"
            )
        return motion

    real, sim = film(poses), film(rollout)
    others, notes = {"still": see.standing_still(real)}, []
    if other := job.load("other_poses"):
        others["other_take"] = film(other, job.load("other_camera") or camera)
    scene, prior, params, engine = job.load("scene"), job.load("prior"), job.load("params"), job.params["engine"]
    for name, values in {"first_guess": prior, "wrong_friction": params}.items():
        if scene is None or values is None:
            notes.append(f"{name} is not scored: that needs scene and {'prior' if name == 'first_guess' else 'params'}")
            continue
        wrong = score.wrong_friction(values) if name == "wrong_friction" else {}
        made = load_engine(engine, scene, values).run([wrong])[0]
        if made is None:
            notes.append(f"{name} is not scored: {engine} blew up on it")
        else:
            others[name] = film(made)

    metrics = {}
    if scene is not None and params is not None:
        floor = job.params["floor_mm"] * 1e-3, np.radians(job.params["floor_deg"])
        starts, sigma = score.scattered_starts(poses, real, params, job.params["scattered_runs"], floor, job.seed)
        runs = load_engine(engine, score.until_rest(scene, real), params).run(starts)
        limit = job.params["rest_limit"]
        ends = [run is not None and score.ends_right(real, film(run), limit) for run in runs]
        metrics["scattered/ends_right_share"] = float(np.mean(ends))
        notes.insert(0, score.luck(score.ends_right(real, sim, limit), ends, sigma, floor))

    drivers = [a.id for a in assets.items if a.role == "driver"]
    metrics |= score.compare(real, sim) | score.alone(rollout, sim, drivers, see.starts(real) > 2)
    for name, other in others.items():
        metrics |= {f"{name}/{key}": value for key, value in score.compare(real, other).items()}
    shown = {"simulated": sim, "real": real} | {name: m for name, m in others.items() if name != "still"}
    notes = [f"simulated by {rollout.engine}", *notes, *score.table(shown), *score.first_state(sim, real)]
    job.save("report", Report(metrics, notes=notes))


@module(
    "evaluate.preflight",
    inputs={"rollout": Rollout, "camera": Camera, "assets": Assets},
    outputs={"report": Report},
)
def preflight(job: Job) -> None:
    """Whether a prediction is whole enough to be scored, asked before one of the few exams is spent on it. Nothing of
    the take is read, only the prediction itself.

    Refuses a rollout that ends before the clip, a driver that passes without touching a body, and bodies that move
    before it arrives. Without a driver there is no contact to wait for, and the report says so."""
    import numpy as np

    from . import motion as see
    from . import physics as score

    rollout, camera, assets = (job.load(name) for name in ("rollout", "camera", "assets"))
    if rollout.t[0] > camera.t[0] or rollout.t[-1] < camera.t[-1]:
        spans = [f"{t[0]:.2f} to {t[-1]:.2f} s" for t in (rollout.t, camera.t)]
        raise Refused("rollout_too_short", f"it covers {spans[0]} of a clip from {spans[1]}")
    sim = see.film(rollout, assets, camera, np.arange(len(camera.t)), camera.t)
    drivers = [a.id for a in assets.items if a.role == "driver"]
    found = score.alone(rollout, sim, drivers)
    contact, pixels, degrees = (found[name] for name in ("contact_frame", "before_contact_px", "before_contact_deg"))
    if drivers and contact is None:
        raise Refused("driver_touches_nothing", f"{' and '.join(drivers)} passes without touching a body that can move")
    if drivers and (pixels > score.MOVED[0] or degrees > score.MOVED[1]):
        moved = f"{pixels:.1f} px at 640 px width and {degrees:.1f} deg"
        raise Refused("moves_before_contact", f"{moved} before the driver arrives in frame {contact:.1f}")
    first = (
        f"the driver touches the first body in frame {contact:.1f}"
        if drivers
        else "no driver, so no contact to wait for"
    )
    job.save("report", Report(found, notes=[f"predicted by {rollout.engine}", first, *score.outcome(sim)]))


@module(
    "evaluate.bends",
    inputs={
        "rollout": Rollout,
        "clip": Clip,
        "masks": Masks,
        "poses": Poses,
        "camera": Camera,
        "assets": Assets,
        "tracks": Tracks,
        "scene": Scene,
        "params": Params,
        "left_clip": Clip,
        "left_camera": Camera,
        "right_clip": Clip,
        "right_camera": Camera,
    },
    optional=("tracks", "scene", "params", "left_clip", "left_camera", "right_clip", "right_camera"),
    outputs={"report": Report},
    params={
        "file": "gates-weight-on-pillow.toml",
        "engine": "mujoco",
        "settings": {},
        "thing": "",
        "again": True,
        "hands": [],
        "controls": "enough",
        "force_film": [0.46, 0.66, 0.75],
        "left_window": [125, 470, 870, 700],
        "right_window": [0, 560, 300, 716],
    },
    runtime=Runtime(cpu=8, timeout_s=1800),
    uses=("engines.{engine}",),
)
def bends(job: Job) -> None:
    """A soft thing under a weight that a hand lets down, against the film: `rollout` is the run that is drawn, `poses` and `tracks` are
    what a tracker found in the film. The numbers are those of the gate `file`, and what they mean stands there.

    With `scene` and `params` the engine runs `again`, loaded with `settings`: with other shares in the strap, because nobody knows what the
    hand carries at the end, until the weight is as deep as in the film. Shares that an earlier call has found shorten that search as
    `hands`. Without all that the drawn run is compared as far as it goes.

    `controls` are runs with twice and half the stiffness and without a cover, each of which has to break a line. "enough": one run each with
    the hand of `params`, and more only if that breaks no line that the drawn run keeps. "all": always at equal depth too, five
    or six runs each, and the count of broken lines is whole. "": none.

    `force_film` is a second reading of the film, made after the bands of `force_curve_off` were frozen: the pillow's force over the one at
    the end at the same three heights. It decides nothing and stands beside the line.

    `thing` names the soft thing; empty: the one that the weight touches first. The windows are x0, y0, x1, y1 around its front
    cord in the two side views."""
    from ..contract import load_engine
    from . import bends as at
    from . import gates
    from .audit_bends import is_result

    given, p = {name: job.load(name) for name in job.inputs}, job.params
    rollout, clip, camera, assets, scene = (given.get(n) for n in ("rollout", "clip", "camera", "assets", "scene"))
    rules, notes = at.Rules.read(p["file"]), []
    if not (camera.metric and assets.metric and given["poses"].metric):
        raise Refused("no_scale", "camera, assets and poses must be in metres: a weight means nothing without")
    if scene is not None and not (honest := is_result(scene, rollout, assets)).kept:
        raise Refused("no_result", honest.said)
    if scene is not None and (strange := sorted(set(rollout.soft) - set(scene.soft))):
        said = f"the scene does not know {', '.join(strange)}: of a run that was joined from two parts, score each part"
        raise Refused("other_scene", said)
    weight, thing, rope = at.who(rollout, scene, p["thing"])
    film = at.Film(rules, clip, given["masks"], given["poses"], camera, thing, weight, given.get("tracks"))
    look = at.Look(assets, camera, film.columns, thing, weight, rope)
    scorer = at.Scorer(film, look, given.get("tracks"), rollout.surface(assets, thing, float(rollout.t[0])))
    params = given.get("params")
    load = None
    if params is not None:
        load = params.get(f"/objects/{weight}:density") * assets.get(weight).volume * at.G

    def seen(made: Rollout | None) -> at.Run | None:
        return None if made is None else at.Run(made, film, look, load)

    drawn_run = seen(rollout)
    metrics = at.judged(film, drawn_run, scene)
    metrics["strap_share_end"] = drawn_run.share
    matched, share = drawn_run, None
    again = p["again"] and scene is not None and params is not None and rope is not None
    if again:
        engine = load_engine(p["engine"], scene, params, **p["settings"])

        def hands(change: dict[str, float]):
            return lambda let_go: [seen(r) for r in engine.run([change | {f"/ropes/{rope}:let_go": s} for s in let_go])]

        share, best, tried = at.with_hand(film, hands({}), rules.let_go, p["hands"])
        matched = best or drawn_run
        notes += [
            f"strap below {r.share:.2f} of the weight at the end: {r.depth / film.depth:.0%} of the film's depth"
            for r in tried
            if r.share is not None
        ]
    else:
        notes.append("the engine did not run again: the drawn run stands in for the one that is as deep as the film")
    metrics["strap_share_needed"] = share
    if share is not None and not min(rules.let_go) <= share <= max(rules.let_go):
        notes.append(
            f"the needed share, {share:.2f}, lies outside of the runs made for it, {min(rules.let_go):g} to {max(rules.let_go):g}: a straight line "
            "carried on, good for a yes or no and no number to quote"
        )
    metrics |= scorer.shapes(matched) | at.pauses(film)
    metrics |= {f"fit/{name}": value for name, value in scorer.early(drawn_run).items()}
    if load is not None and abs(matched.depth / film.depth - 1) <= at.SAME_DEPTH:
        metrics |= at.force_curve(matched, load / at.G)
        metrics |= at.force_beside(metrics, p["force_film"], rules)
    if scene is not None:
        metrics |= at.sound(rollout, assets, scene, rules, float(clip.t[rules.fit_until]))
    for side in ("left", "right"):
        if f"{side}_clip" in given and f"{side}_camera" in given:
            view = look.through(given[f"{side}_camera"], p[f"{side}_window"][2])
            found = at.side_view(film, matched, view, given[f"{side}_clip"], p[f"{side}_window"])
            metrics |= {f"{side}_view_{name}": value for name, value in found.items()}

    if again and p["controls"]:
        lines = gates.lines(p["file"], "physics")
        values = {name: q.value for name, q in params.values.items()}
        own = params.values.get(f"/ropes/{rope}:let_go")
        own = own.value if own else next(r.let_go for r in scene.ropes if r.id == rope)
        asked = {line["metric"].partition("/")[2] for line in lines}
        kept = (asked & set(metrics)) - set(at.breaks(lines, metrics))
        for name, stiffness, cover in (("stiffer", 2.0, 1.0), ("softer", 0.5, 1.0), ("no_cover", 1.0, 0.0)):
            others = hands(at.scaled(scene, values, stiffness, cover))
            judged_run = others([own])[0]
            wrong = {} if judged_run is None else at.judged(film, judged_run, scene)
            broken, whole = at.breaks(lines, wrong), p["controls"] == "all"
            if whole or not kept & set(broken):
                wrong["strap_share_needed"], best, _ = at.with_hand(film, others, rules.let_go)
                wrong |= scorer.shapes(best) | at.force_curve(best, load / at.G) if best is not None else {}
                broken, whole = at.breaks(lines, wrong), True
            more = [line for line in broken if line in kept]
            metrics |= {f"{name}/{key}": value for key, value in wrong.items() if key in asked}
            metrics |= {f"{name}_breaks": float(len(broken)), f"{name}_breaks_of_the_kept": float(len(more))}
            notes.append(
                f"{name}: breaks {', '.join(broken) or 'nothing'}{'' if whole else ', and was not asked further'}; of the lines that the drawn "
                f"run keeps: {', '.join(more) or 'none, so this control says nothing'}"
            )
    known = [line for which in ("physics", "inside", "fitted") for line in gates.lines(p["file"], which)]
    notes = [
        f"simulated by {rollout.engine}",
        *at.said(film, drawn_run, matched, metrics),
        at.who_may_know(known, metrics, rules.fit_until),
        *notes,
    ]
    job.save("report", Report({k: None if v is None else float(v) for k, v in metrics.items()}, notes=notes))
    media.write_image(job.outputs["report"] / "bends.png", at.sheet(film, matched))


@module(
    "evaluate.cloth",
    inputs={
        "clip": Clip,
        "frames": Frames,
        "masks": Masks,
        "camera": Camera,
        "assets": Assets,
        "poses": Poses,
        "rollout": Rollout,
        "scene": Scene,
    },
    optional=("scene",),
    outputs={"report": Report},
    params={"file": "gates-weight-on-pillow-2.toml", "thing": ""},
    runtime=Runtime(cpu=2),
)
def cloth(job: Job) -> None:
    """The look of a pillow under a weight: the drawn `frames` beside the `clip`, for the slot `look` of the summary. `rollout` is the motion
    that was drawn. What the numbers mean stands in the gate `file`.

    A drawing that ends early is compared with the film at the same depth. What needs a frame that was not drawn is not measured: the
    start needs one of the still frames, the shadow before the contact those just before it. The pictures show the whole frame or
    just the crop."""
    from . import bends as at
    from . import cloth as look_at
    from . import video
    from .audit_bends import is_result

    clip, frames, masks, camera, assets, poses, rollout = (
        job.load(name) for name in ("clip", "frames", "masks", "camera", "assets", "poses", "rollout")
    )
    rules, scene = at.Rules.read(job.params["file"]), job.load("scene")
    if scene is not None and not (honest := is_result(scene, rollout, assets)).kept:
        raise Refused("no_result", honest.said)
    weight, thing, rope = at.who(rollout, scene, job.params["thing"])
    film = at.Film(rules, clip, masks, poses, camera, thing, weight)
    run = at.Run(rollout, film, at.Look(assets, camera, film.columns, thing, weight, rope))
    number = video.moments_of(clip, frames, rules.crop)
    real, drawn, around = look_at.moments(film, run, masks, clip, frames, number)
    table = look_at.table_top(assets.support, film)
    seen = film.start_seen(masks, [i for i in (thing, weight, rope) if i])
    metrics = look_at.compare(real, drawn, rules, table, seen)
    notes = [f"drawn by {frames.renderer} ({frames.mode}), frames {number[0]} to {number[-1]} of the clip"]
    if around:
        t = clip.t[number[-1]]
        deeper = float(
            run.sunk[(run.rollout.t > t - rules.end_s) & (run.rollout.t <= t)].mean() / film.sunk[around].mean() - 1
        )
        metrics["end_deeper_share"] = deeper
        notes.append(
            f"the end of the drawing is held against frames {around[0]} to {around[-1]} of the film, in which the weight is "
            + (
                "as deep"
                if abs(deeper) < 0.02
                else f"nearest in depth: the drawing is {abs(deeper):.0%} {'deeper' if deeper > 0 else 'less deep'}"
            )
        )
    job.save("report", Report(metrics, notes=notes))
    if around:
        media.write_image(job.outputs["report"] / "cloth.png", look_at.picture(real.end, drawn.end))


@module(
    "evaluate.speed",
    inputs={"scene": Scene, "params": Params},
    outputs={"report": Report},
    params={"engine": "mujoco", "repeats": 5},
    runtime=Runtime(cpu=2),
    uses=("engines.{engine}", "engines.mujoco"),
)
def speed(job: Job) -> None:
    """How many seconds of the scene the engine computes in a second, loading included, and MuJoCo on the same machine
    beside it, if it takes the scene.

    Give it the unfitted `params`: values fitted for one engine are refused by every other."""
    from .speed import machine, one_scene

    scene, params, asked = job.load("scene"), job.load("params"), job.params["engine"]
    metrics, notes = {}, [f"{scene.duration:.1f} s of the scene, one run at a time, on {machine()}"]
    for name in dict.fromkeys([asked, "mujoco"]):
        try:
            engine, load, run = one_scene(name, scene, params, job.params["repeats"])
        except Refused as said:
            if name == asked:
                raise
            notes.append(f"{name} is not beside it: {said}")
            continue
        prefix = "" if name == asked else "mujoco/"
        metrics |= {
            f"{prefix}real_time_factor": scene.duration / (load + run),
            f"{prefix}load_seconds": load,
            f"{prefix}run_seconds": run,
        }
        notes.append(f"{engine}: {1e3 * load:.0f} ms to load, {1e3 * run:.0f} ms to run")
    job.save("report", Report(metrics, notes=notes))


@module(
    "evaluate.audit",
    inputs={
        "scene": Scene,
        "params": Params,
        "rollout": Rollout,
        "camera": Camera,
        "assets": Assets,
        "poses": Poses,
        "fitted": Params,
        "clip": Clip,
        "masks": Masks,
        "frames": Frames,
        "tracked": Poses,
        "appearance": Appearance,
        "regained": Appearance,
        "dressed": Assets,
    },
    optional=("poses", "fitted", "clip", "masks", "frames", "tracked", "appearance", "regained", "dressed"),
    outputs={"report": Report},
    params={
        "engine": "mujoco",
        "settings": {},
        "take": "fitted",
        "driver_frames": None,
        "exam": 0,
        "rope_frames": None,
        "fit_until": None,
        "file": "gates-weight-on-pillow-2.toml",
        "declared": [],
    },
    runtime=Runtime(cpu=4),
    uses=("engines.{engine}",),
)
def audit(job: Job) -> None:
    """Whether `rollout` and `frames` were simulated and drawn, and not taken from the video. Refuses `short_cut` when
    a check fails; a check whose inputs are missing is left out, and the report says so.

    The engine runs again as it ships. `settings` are for a rollout that was made with others; the report names them.

    `scene`, `params`, `poses`, `clip`, `masks` and `frames` belong to the take of the rollout. `tracked` is what the
    real clip's tracker finds in the drawn frames (`evaluate.film`). `appearance` was made from the main take,
    `regained` has the colour gains of this one; `assets` are the simulated things, `dressed` the drawn ones. A take
    that is `predicted` may only use numbers that hold for every take: `fitted` is the fit's own `params`.
    `driver_frames` are the first and last frame that show how the driver moves; `exam` counts the scores of a
    held-out take.

    For a soft thing under a weight on a rope: `rope_frames` are the first and last frame that show how the hand lets it
    down, `fit_until` is the last frame that the fit may have seen, `file` the gate file with the clip's crop.
    `declared` are inputs that were read from the film against the rule and by somebody's decision; the report lists
    them, and hands that are led by what they lay down."""
    import numpy as np

    from ..contract import load_engine, placed
    from . import audit as look_for
    from . import audit_bends as soft
    from . import motion as see
    from . import video

    have, p = {name: job.load(name) for name in job.inputs}, job.params
    if p["take"] not in ("fitted", "predicted"):
        raise Refused("unknown_take", f"take is fitted or predicted, not {p['take']!r}")
    scene, params, rollout, camera, assets = (have[n] for n in ("scene", "params", "rollout", "camera", "assets"))
    clock, number = camera.t, np.arange(len(camera.t))

    def film(source: Rollout | Poses) -> see.Motion:
        return see.film(source, assets, camera, number, clock)

    def run(what: Scene) -> Rollout | None:
        return load_engine(p["engine"], what, params, **p["settings"]).run([{}])[0]

    real = film(have["poses"]) if "poses" in have else None
    falls = real is not None and see.starts(real).min() < len(clock)
    drawn_with = have.get("regained", have.get("appearance"))
    effective = placed(scene, {name: q.value for name, q in params.values.items()})
    numbers = {name: name in have for name in have} | {
        "driver_frames": bool(p["driver_frames"]),
        "poses of a fall": falls,
    }

    checks = {
        "result": ((), lambda: soft.is_result(scene, rollout, assets)),
        "engine": ((), lambda: look_for.run_again(rollout, run(scene), p["engine"])),
        "scene.xml": ((), lambda: look_for.only_geometry(scene)),
        "start": ((), lambda: look_for.stands_by_itself(
            scene, run, film, real, lambda parked, made: soft.swings_freely(parked, made, params, assets, camera))),
        "driver": (("driver_frames",), lambda: look_for.driver_carries_on(effective, have.get("poses"), clock, p["driver_frames"])),
        "tracker": (("tracked",), lambda: look_for.tracked_where_simulated(
            *(see.film(m, assets, camera, have["tracked"].frames, have["tracked"].t) for m in (have["tracked"], rollout)))),
        "pixels": (("frames", "clip", "appearance", "poses of a fall"), lambda: look_for.drawn_where_simulated(
            have["frames"], video.same_moments(have["clip"], have["frames"]), drawn_with, film(rollout), real)),
        "plate": (("appearance", "clip", "masks"), lambda: look_for.nothing_left(drawn_with, have["clip"], have["masks"])),
        "picture path": (("appearance", "clip"), lambda: look_for.same_path(drawn_with, have["clip"])),
        "things": (("dressed",), lambda: look_for.only_looks(assets, have["dressed"], rollout)),
    }  # fmt: skip
    if scene.soft:
        checks |= {
            "nodes": ((), lambda: soft.nobody_holds(scene, rollout)),
            "shape": ((), lambda: soft.starts_as_shaped(scene, assets)),
        }
    if scene.ropes:
        numbers["rope_frames"] = bool(p["rope_frames"])
        checks |= {
            "forces": ((), lambda: soft.forces_explain(scene, rollout, params, assets)),
            "rope": ((), lambda: soft.rope_pulls_as_it_is(scene, rollout, params, assets)),
            "hand": ((), lambda: soft.hand_keeps_its_rule(scene, rollout, params, assets)),
            "scene again": (("rope_frames", "poses"), lambda: soft.built_from_the_start(scene, camera, assets, have["poses"], p["rope_frames"])),
        }  # fmt: skip
    if scene.soft and scene.ropes:
        checks["cord"] = (("frames", "clip", "masks", "poses"), lambda: soft.drawn_cord(have, p["file"]))
    if p["fit_until"] is not None:
        checks["fit"] = ((), lambda: soft.fit_saw(have.get("fitted", params), p["fit_until"]))
    if p["take"] == "predicted":
        checks["params"] = ((), lambda: look_for.shared_only(params, have.get("fitted")))
        checks["colour gains"] = (
            ("appearance", "regained"),
            lambda: look_for.only_gains(have["appearance"], have["regained"]),
        )
        checks["exam"] = ((), lambda: look_for.few_exams(p["exam"]))

    said, metrics = look_for.counted(params, assets)
    told = [f"declared: {what}" for what in [*p["declared"], *soft.led_hands(effective, rollout, params)]]
    if p["settings"]:
        told.append(f"declared: the engine runs with settings that it does not ship with: {p['settings']}")
    notes, broken = [f"numbers: {said}", *told], []
    for name, (needs, check) in checks.items():
        if missing := [what for what in needs if not numbers.get(what)]:
            notes.append(f"left out  {name}: needs {' and '.join(missing)}")
            continue
        found = check()
        metrics |= found.numbers
        notes.append(f"{'left out' if found.kept is None else 'kept'}  {name}: {found.said}")
        if found.kept is False:
            broken.append(f"{name}: {found.said}")
    if broken:
        raise Refused("short_cut", "; ".join(broken))
    metrics |= {f"checks_{what}": float(sum(n.startswith(what) for n in notes)) for what in ("kept", "left out")}
    job.save("report", Report(metrics, notes=notes))


@module(
    "evaluate.look",
    inputs={
        "clip": Clip,
        "frames": Frames,
        "masks": Masks,
        "camera": Camera,
        "assets": Assets,
        "poses": Poses,
        "rollout": Rollout,
        "before": Frames,
    },
    optional=("rollout", "before"),
    outputs={"report": Report},
    params={"crf": 14},
    runtime=Runtime(cpu=2),
)
def look(job: Job) -> None:
    """What gives the drawn `frames` away beside the `clip`: smear and bend of fast outlines, light and shadow on the
    table, colours, sharpness, the driver, and pixels that flicker. Film and drawing are measured by the same code,
    and `..._off` is how far they are from each other.

    `rollout` is the motion the frames were drawn from; without it they were drawn at the tracked `poses`. A drawing
    of a part of the clip is measured as far as it goes: numbers about things at rest need frames in which they are.

    `before` is an earlier drawing of the clip, or a few pictures of one. With it the report begins with the areas in
    which the new one got worse; that is for whoever decides which to keep, and no gate."""
    import numpy as np

    from . import motion as see
    from . import picture as at
    from . import versions, video

    clip, frames, masks, camera, assets, poses = (
        job.load(name) for name in ("clip", "frames", "masks", "camera", "assets", "poses")
    )
    number, every = video.same_moments(clip, frames), np.arange(len(clip))
    if before := job.load("before"):
        earlier = video.same_moments(clip, before)
        if not len(both := np.intersect1d(number, earlier)):
            raise Refused("no_common_frame", "the earlier drawing has none of the frames of this one")
    moves = [see.film(source, assets, camera, every, clip.t) for source in (poses, job.load("rollout") or poses)]
    begin, rest = (
        min(see.starts(m).min() for m in moves),
        max(np.nan_to_num(see.all_rest(m), nan=np.inf) for m in moves),
    )

    def side(motion: see.Motion, read, shown: np.ndarray) -> at.Side:
        still, late = shown < begin - 1, shown > rest + 2
        return at.Side(see.closed(motion), read, shown[still], shown[~still & ~late], shown[late])

    real = side(moves[0], video.reader(clip), every)
    drawn = side(moves[1], video.reader(frames, number, like=clip), number)
    metrics, notes = at.compare(real, drawn, masks, assets, number)
    metrics["still_identical_share"], metrics["real/still_identical_share"] = None, None
    if len(run := video.unbroken(drawn.before, 24) if len(drawn.before) >= 6 else video.unbroken(drawn.after, 24)) >= 6:
        shares = video.identical(
            real.read(run), drawn.read(run), at.free(real, drawn, masks), job.scratch, clip.fps, job.params["crf"]
        )
        metrics["real/still_identical_share"], metrics["still_identical_share"] = shares
        notes.append(
            f"pixels that stay the same from one still frame to the next, after one encoder: film {shares[0]:.1%}, "
            f"drawing {shares[1]:.1%}"
        )
    if before:
        when = {"start": both[both < begin - 1], "end": both[both > rest + 2]}
        when["motion"] = np.setdiff1d(both, np.concatenate(list(when.values())))
        readers = video.reader(clip), video.reader(before, earlier), video.reader(frames, number)
        numbers, lines = versions.against(*readers, when, masks, camera, assets)
        metrics, notes = metrics | numbers, [*lines, *notes]
    job.save("report", Report(metrics, notes=[f"drawn by {frames.renderer} ({frames.mode})", *notes]))


PARTS = ("physics", "bends", "look", "speed", "audit", "compare")


@module(
    "evaluate.summary",
    inputs={name: Report for name in (*PARTS, "earlier")},
    optional=(*PARTS, "earlier"),
    outputs={"report": Report},
    params={"file": "gates.toml", "gates": ["physics", "speed", "look"], "sha256": "", "take": "fitted"},
)
def summary(job: Job) -> None:
    """All reports in one, with the lines of the gate `file` that `gates` names and the video of `compare`.

    `sha256` is that file's; `take` says whether the numbers of physics were `fitted` on this take, `predicted` it from another one, or are `unfitted` guesses. `earlier` is the
    summary of the same result by another version of the lines: the report then shows both beside each other."""
    from . import gates

    said = {
        "fitted": "its numbers were fitted on this take",
        "predicted": "its numbers were fitted on another take",
        "unfitted": "its numbers are guesses, nothing was fitted",
    }
    if job.params["take"] not in said:
        raise Refused("unknown_take", f"take is {', '.join(said)}, not {job.params['take']!r}")
    file, sha256 = job.params["file"], job.params["sha256"]
    lines = gates.read(file, sha256, job.params["gates"])
    reports = {name: job.load(name) for name in PARTS if name in job.inputs}
    metrics = {f"{name}/{key}": value for name, report in reports.items() for key, value in report.metrics.items()}
    lines, idle = gates.that_apply(lines, metrics)
    physical = [line for line in lines if line["metric"].startswith("physics/")]
    if (broken := gates.control_fails(physical, metrics)) is not None:
        metrics["physics/wrong_friction_fails"] = broken
    made = Report(metrics, gates.judge(lines, metrics), reports["compare"].compare if "compare" in reports else None)
    kept = sum(gate["passed"] for gate in made.gates)
    made.notes = [
        f"{gates.counted(made)}: {file}, sha256 {sha256}; {said[job.params['take']]}",
        *(gates.beside(made, file, job.load("earlier")) if "earlier" in job.inputs else []),
        *gates.table(lines, made, file),
        *idle,
        *gates.shown_and_measured(file, metrics),
        f"{file} sha256 {sha256}",
        "checked for short cuts by evaluate.audit" if "audit" in reports else "not checked for short cuts: no audit",
        *(f"{name}: {note}" for name, report in reports.items() for note in report.notes),
    ]
    job.save("report", made)
    job.note(kept=kept, of=len(lines))
