"""Modules of the area `fall`: things that are let go above pillows, from the frames before they touch anything."""

from __future__ import annotations

import dataclasses
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import Any

import numpy as np

from ..contract import (
    Assets,
    Camera,
    Clip,
    Job,
    Masks,
    Params,
    Poses,
    Refused,
    Report,
    Rollout,
    Runtime,
    Scene,
    geom,
    module,
)

PUSH = 0.04  # m/s, sideways, that a gripper may give a thing when it opens
LEVEL = np.radians(10.0)  # tilt of a camera of which nothing is known
UNCERTAIN = np.array([0.01, 0.03, 0.005, 0.05, 0.05, 0.03])  # m, rad: a pillow's place, by judgement
LEAST = np.array([2e-4, 2e-4, 5e-4, 0.01, 0.01, 0.01])  # m, rad: no pose of a falling thing is taken to be better
MORE = 1.5  # litres: so much less and more is tried to learn what a litre changes
SMEAR = 34  # px around the mask of a thing that falls, 9 around one that hangs


@module("fall.cut", inputs={"clip": Clip}, outputs={"clip": Clip}, params={"last": None})
def cut(job: Job) -> None:
    """The clip up to frame `last`, the last one in which nothing that falls has touched anything."""
    from . import cut as film

    given, last = job.load("clip"), job.params["last"]
    if type(last) is not int or last < 1:
        raise ValueError(f"last = {last!r}: name the last frame that may be seen")
    if given.first_frame or last >= len(given):
        raise Refused("clip_too_short", f"frame {last} of a clip of {len(given)} frames from {given.first_frame} on")
    video = film.cut(given.video, last, job.scratch / "before.mp4")
    source = {**given.source, "cut_after_frame": last}
    job.save("clip", dataclasses.replace(given, video=video, t=given.t[: last + 1], source=source))
    job.note(last=last, seconds_shown=round(float(given.t[last]), 3))


@module(
    "fall.start",
    inputs={"clip": Clip, "masks": Masks},
    outputs={"camera": Camera, "assets": Assets, "poses": Poses},
    params={
        # What falls has `kind` (sphere, box), `size_m`, perhaps `rounding_m` and `hollow`. The two pillows have `sewn = { panel = [the side
        # at the gap, the other one], gathered, litres = [value, sigma], cover_m, cord_m, piping = [[x, y], ...] }`: pixels near the seam at the gap, from far to near
        "objects": None,
        "focal_px": None,  # [value, sigma] on the working grid. Such a view does not tell the lens
        "readout_s": None,  # rolling shutter, first to last row
        "curve": None,  # exponent of the camera's curve over sRGB's; None: from the smear of each thing, which a strong colour spoils
        "hangs": None,  # a frame in which everything still hangs at rest
        "falls": None,  # {ball = [88, 90]}: first and last frame of each thing's free flight
        "film_frames": None,  # how many the whole film has; the camera's clock goes on evenly beyond the clip
        "nodes": 1900,  # of each pillow, without the small cells where something will come down
    },
    runtime=Runtime(where="modal", cpu=4, memory_gb=8, timeout_s=600),
    uses=("softshape",),
)
def start(job: Job) -> None:
    """Camera, bodies and first state of a clip in which things fall on two pillows and no table is seen. Lengths come from the sizes of
    what falls; that gravity agrees is in the notes (`larger`: the size by gravity over the size as told)."""
    from . import lying, things

    clip, masks, want = job.load("clip"), job.load("masks"), job.params
    told = {o["id"]: o for o in want["objects"] or []}
    if clip.static_camera is False:
        raise Refused("moving_camera", "one still camera is needed")
    if lacking := [k for k in ("focal_px", "readout_s", "hangs", "falls", "film_frames") if want[k] is None]:
        raise ValueError(f"fall.start needs {', '.join(lacking)}")
    pillows = [i for i, o in told.items() if "sewn" in o]
    if len(pillows) != 2:
        raise Refused("not_two_pillows", f"{len(pillows)} things have `sewn`")
    focal, unsure = want["focal_px"]
    first = _flights(clip, masks, told, want, _down(LEVEL, 0.0))[False]
    tilt, roll = _tilt(first)
    seen = _seen(clip, masks, {i: told[i]["sewn"] for i in pillows}, focal)
    sewn = told[pillows[0]]["sewn"]
    clock = np.arange(want["film_frames"]) * float(np.diff(clip.t).mean())
    sigma = float(np.hypot(min(told[i].get("size_sigma", 0.03) for i in want["falls"]), 0.01))
    lie = partial(
        lying.lie,
        seen,
        tuple(sewn["panel"]),
        sewn.get("gathered", 0.0),
        focal=focal,
        t=clock,
        sigma=sigma,
        tilt=tilt,
        roll=roll,
    )
    prior = tuple(sewn["litres"])
    with ProcessPoolExecutor(4) as pool:
        tried = list(pool.map(lie, [prior[0] + k * prior[1] for k in (-3, -1, 1, 3)]))
        middle, unsure_litres = lying.filling(tried, prior)
        # the pillows with the likeliest filling, with less and with more: what a litre changes
        begin = min(tried, key=lambda x: abs(x.litres - middle)).found
        found, *others = pool.map(partial(lie, near=begin), [middle, middle - MORE, middle + MORE])
        bent, *beside = pool.map(partial(_bent, seen), [found, *others])
    camera, down = found.camera, _down(found.down, found.roll)
    found_flights = _flights(clip, masks, told, want, down, (False, True), first)
    flights, by_gravity = found_flights[False], found_flights[True]

    folder = job.scratch / "meshes"
    folder.mkdir()
    made, touch, notes = things.Made(folder), {}, {}
    turn, eye = camera.T()[:3, :3], camera.T()[:3, 3]
    for i, f in flights.items():
        made.rigid(told[i])
        pos, vel, quat = (
            turn @ f.path.pos + eye,
            turn @ f.path.vel,
            geom.mat_to_quat(turn @ geom.quat_to_mat(f.path.quat)),
        )
        below = _below(told[i], quat)
        under = min(bent, key=lambda k: np.linalg.norm(bent[k].shape.vertices[:, :2].mean(0) - pos[:2]))
        touch[under], after = things.lands(pos, vel, below, bent[under].shape)
        sd = np.sqrt(np.diag(f.sigma))
        notes[i] = {
            "let_go_frame": round(f.let_go * clip.fps, 2), "size_by_gravity_over_told": [round(x, 4) for x in by_gravity[i].larger],
            "at_last_frame_m": pos.round(4).tolist(), "speed_m_s": vel.round(3).tolist(), "spin_rad_s": (turn @ f.path.spin).round(2).tolist(),
            "sigma_of_the_fit": {"place_m": sd[:3].round(5).tolist(), "speed_m_s": sd[3:6].round(4).tolist(), "spin_rad_s": sd[9:].round(2).tolist()},
            "exposure_ms": round(1e3 * f.exposure_s, 1), "curve": round(f.curve, 2), "left": round(f.left, 4),
            "comes_down_on": under, "at_m": touch[under].round(3).tolist(), "in_frame": round((f.path.t0 + after) * clip.fps, 2),
        }  # fmt: skip
    made.pillows(bent, told, camera, touch, want["nodes"])
    job.save("camera", camera)
    job.save("assets", Assets(made.items, folder, True, 0.02, **made.saved()))
    job.save("poses", _poses(clip, camera, flights, want, made.places))
    _by_litre(job, made, flights, bent, beside, others, middle, unsure_litres)
    job.note(
        focal_px=[focal, unsure], tilt_deg_by_the_falls=np.degrees(tilt).round(2).tolist(), roll_deg_by_the_falls=np.degrees(roll).round(2).tolist(),
        tilt_deg=round(float(np.degrees(found.down)), 2), roll_deg=round(float(np.degrees(found.roll)), 2),
        height_m=round(float(eye[2]), 4), litres=[round(middle, 2), round(unsure_litres, 2)],
        crests_off_px_at_litres={f"{x.litres:.1f}": round(x.off_px[0], 2) for x in tried}, pillows_unbent_px=np.round(found.off_px, 2).tolist(), **notes, **made.notes,
    )  # fmt: skip


def _bent(seen: Any, found: Any) -> dict[str, Any]:
    from . import lying

    return lying.apart(lying.bent(found, seen))


def _by_litre(
    job: Job, made: Any, flights: dict, bent: dict, beside: list[dict], fits: list, litres: float, unsure: float
) -> None:
    """`by_litre.npz` beside the poses: how the first state changes with every litre more in the pillows, world axes. A fuller pillow is
    higher, so the camera that sees it stands higher and what falls has a shorter way."""
    from . import things

    out = {"litres": np.array([litres, unsure])}
    less, more = beside
    for i, middle in made.places.items():
        moves = (more[i].shape.vertices - less[i].shape.vertices) / (2 * MORE)
        goes = things.evenly(bent[i].shape.vertices, moves)
        out[f"nodes/{i}"], out[f"cover/{i}"] = goes(made.nodes[i] + middle), goes(made.covers[i][0] + middle)
    (turn0, eye0), (turn1, eye1) = ((f.camera.T()[:3, :3], f.camera.T()[:3, 3]) for f in fits)
    for i, f in flights.items():
        out[f"place/{i}"] = ((turn1 - turn0) @ f.path.pos + eye1 - eye0) / (2 * MORE)
        out[f"speed/{i}"] = (turn1 - turn0) @ f.path.vel / (2 * MORE)
        out[f"turn/{i}"] = geom.quat_to_rotvec(geom.mat_to_quat(turn1 @ turn0.T)) / (2 * MORE)
    np.savez_compressed(job.outputs["poses"] / "by_litre.npz", **out)


def _down(tilt: float, roll: float) -> np.ndarray:
    """The way of gravity in the camera's axes."""
    return np.array([np.sin(roll) * np.cos(tilt), np.cos(roll) * np.cos(tilt), np.sin(tilt)])


def _tilt(flights: dict[str, Any]) -> tuple[tuple[float, float], tuple[float, float]]:
    """Tilt and roll of the camera, rad, each with its sigma: what is let go gets its speed from gravity alone, but for a push."""
    rows = []
    for f in flights.values():
        v, fast = f.path.vel, np.linalg.norm(f.path.vel)
        spread = np.hypot(PUSH, np.sqrt(np.diag(f.sigma))[[5, 3]]) / fast
        rows.append((np.arcsin(v[2] / fast), spread[0], np.arctan2(v[0], v[1]), spread[1]))
    a, sa, b, sb = np.array(rows).T
    mean = lambda x, s: (float((x / s**2).sum() / (1 / s**2).sum()), float((1 / s**2).sum() ** -0.5))
    return mean(a, sa), mean(b, sb)


def _flights(
    clip: Clip,
    masks: Masks,
    told: dict,
    want: dict[str, Any],
    down: np.ndarray,
    size_free: tuple[bool, ...] = (False,),
    near: dict[str, Any] | None = None,
) -> dict[bool, dict[str, Any]]:
    """Every fall, measured with the sizes as told and, for `size_free` True, with a size that follows from gravity. `near`: what an
    earlier call has found, to go on from."""
    jobs = [(free, name) for free in size_free for name in want["falls"]]
    with ProcessPoolExecutor(min(len(jobs), 4)) as pool:
        done = [
            pool.submit(_flight, clip, masks, told[name], want, down, free, (near or {}).get(name))
            for free, name in jobs
        ]
        out: dict[bool, dict[str, Any]] = {free: {} for free in size_free}
        for (free, name), found in zip(jobs, done):
            out[free][name] = found.result()
    return out


def _flight(
    clip: Clip, masks: Masks, told: dict, want: dict[str, Any], down: np.ndarray, size_free: bool, near: Any = None
) -> Any:
    from . import flight

    (width, height), name, f = clip.size, told["id"], want["focal_px"][0]
    lens = flight.Lens(np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]]), height, want["readout_s"])
    row = {int(k): n for n, k in enumerate(masks.frames)}
    shown = {i: masks.mask(i) for i in masks.ids()}
    begin, end = want["falls"][name]
    if lost := [k for k in (want["hangs"], *range(begin, end + 1)) if k not in row or not shown[name][row[k]].any()]:
        raise Refused("not_seen", f"{name} has no mask in frame {lost[0]}")

    def shot(frame: int, reach: int) -> Any:
        others = np.any([m[row[frame]] for i, m in shown.items() if i != name], 0)
        light = geom.srgb_to_linear(np.asarray(clip.read(frame, frame + 1)[0]) / 255.0)
        return flight.cut_out(light, float(clip.t[frame]), shown[name][row[frame]], others, reach)

    thing = flight.Thing(told["kind"], tuple(told["size_m"]), told.get("rounding_m", 0.0))
    still, end_s = shot(want["hangs"], 9), float(clip.t[end])
    if near is None:
        hang = flight.hanging(thing, lens, still, shown[name][row[want["hangs"]]])
        # how far it has come down in the picture says how fast it is now
        was, now = (np.nonzero(shown[name][row[k]])[0].mean() for k in (want["hangs"], end))
        way = max(now - was, 1.0) * hang.pos[2] / f
        pos, vel, quat = hang.pos + way * down, np.sqrt(2 * way * geom.GRAVITY) * down, hang.quat
    else:
        pos, vel, quat = near.path.pos, near.path.vel, near.hung
    guess = flight.Path(end_s, pos, vel, geom.GRAVITY * down, quat, np.zeros(3))
    falling = [shot(k, SMEAR) for k in range(begin, end + 1)]
    held = [still] if thing.kind == "box" else []
    known = {"curve": want["curve"]} if want["curve"] else None
    return flight.fit(
        thing, lens, held, falling, down, guess, size_free, told.get("drag", 0.0), known, near and near.path.spin
    )


def _seen(clip: Clip, masks: Masks, sewn: dict[str, dict], focal: float) -> Any:
    from ..contract import media
    from ..softshape import piping
    from . import lying

    picture = media.read_video(clip.video, None, clip.first_frame, clip.first_frame + 1)[0]
    fine = picture.shape[1] / clip.size[0]
    lines = {}
    for i, s in sewn.items():
        cord = max(s.get("cord_m", 0.004) * focal / 0.65 * fine, 3.0)
        lines[i] = piping.follow(picture, (np.asarray(s["piping"], float) * fine).tolist(), cord, reach=8.0) / fine
    left_first = sorted(sewn, key=lambda i: np.nonzero(masks.mask(i)[0])[1].mean())
    return lying.Seen(clip.size, {i: masks.mask(i)[0] for i in left_first}, {i: lines[i] for i in left_first})


def _below(thing: dict[str, Any], quat: np.ndarray) -> float:
    """m from its middle down to its lowest point."""
    size = np.asarray(thing["size_m"], float) / 2
    return float(size[0]) if thing["kind"] == "sphere" else float(np.abs(geom.quat_to_mat(quat)[2]) @ size)


def _poses(clip: Clip, camera: Camera, flights: dict, want: dict[str, Any], lying: dict[str, np.ndarray]) -> Poses:
    """The falling things in the frames of their free flight, on their parabolas, and the pillows in all."""
    count = len(clip)
    out = Poses(np.arange(count), clip.t, metric=True, readout_s=want["readout_s"])
    turn, eye = camera.T()[:3, :3], camera.T()[:3, 3]

    def add(name: str, rows: np.ndarray, pos: np.ndarray, quat: np.ndarray, cov: np.ndarray) -> None:
        out.pos[name], out.quat[name] = np.full((count, 3), np.nan), np.full((count, 4), np.nan)
        out.info[name], out.state[name] = np.zeros((count, 6, 6)), np.ones(count, int)
        out.pos[name][rows], out.quat[name][rows], out.info[name][rows], out.state[name][rows] = (
            pos,
            quat,
            np.linalg.inv(cov),
            0,
        )

    for name, f in flights.items():
        rows = np.arange(
            want["falls"][name][0]
            if want["falls"][name][1] - want["falls"][name][0] > 2
            else want["falls"][name][1] - 3,
            want["falls"][name][1] + 1,
        )
        pos, mat = f.path.at(clip.t[rows])
        axes = np.kron(np.eye(2), turn)
        pick = np.r_[0:3, 6:9]
        add(
            name,
            rows,
            pos @ turn.T + eye,
            geom.mat_to_quat(turn @ mat),
            axes @ (f.sigma[np.ix_(pick, pick)] + np.diag(LEAST**2)) @ axes.T,
        )
    for name, middle in lying.items():
        add(name, np.arange(count), middle, np.array([1.0, 0, 0, 0]), np.diag(UNCERTAIN**2))
    return out


@module(
    "fall.material",
    inputs={"assets": Assets, "table": Params},
    outputs={"params": Params},
    params={"take": {}},  # {set: how many of its rows}
)
def material(job: Job) -> None:
    """What the pillows are made of, from joint draws that a fit to another clip has made. `table` is params whose `fit` holds them, see
    `predict.material`. The values that come out are the middle, and `fit["draws"]` holds the rows for the runs of a prediction."""
    from ..contract import Quantity
    from . import predict as p

    table = job.load("table").fit
    if lost := {"names", "fixed", "sets", "holds_for", "from"} - set(table):
        raise Refused("no_material", f"the table of draws lacks {', '.join(sorted(lost))}")
    middle, rows = p.material(table, job.params["take"], [a.id for a in job.load("assets").items if a.soft])
    engine, origin = table["holds_for"]["engine"].partition("@")[0], f"{table.get('file', 'drawn')}: the middle"
    values = {n: Quantity(x, "", 0.0, x, x, "estimated", origin, engine=engine) for n, x in middle.items()}
    kept = {k: table[k] for k in ("file", "sha256", "from", "holds_for") if k in table}
    job.save("params", Params(values, {"draws": rows, **kept}))
    job.note(**kept, rows={s: sum(r["set"] == s for r in rows) for s in job.params["take"]})


@module(
    "fall.predict",
    inputs={"scene": Scene, "params": Params, "camera": Camera, "poses": Poses, "material": Params},
    outputs={"rollout": Rollout, "report": Report},
    optional=("material",),
    params={
        "flies_until": None,  # s of the clip's clock: nothing has touched anything yet, and the runs begin here
        "schedule": None,  # [[until s, step s], ...] of the clip's clock. A run ends earlier when everything rests
        "frames": [],  # of the film: where the outlines are in them
        "settings": {},  # of the engine's adapter, the same for all runs
        "settle": None,  # steps of 0.1 s in which the pillows come to rest before a run, if not as many as the adapter takes
        "library_sha256": None,  # of the engine library that the material was fitted with; any other is refused
        "start": {},  # {place = [x, y, z], speed = [...], turn = [...], spin = [...]}: sigma of the first state of what falls, world axes
        "runs": 0,  # besides the best one, when no `material` says how many
        "halved_until": None,  # s: the best run once more up to here with steps half as long, to see what hangs on them
        "alone_until": None,  # s: and once more up to here with nothing that falls, to see how far the pillows sink by themselves
        "at_once": 16,
        "within_s": 850,  # what is not done by then is given up, and the others are told
    },
    runtime=Runtime(where="modal", image="engines.superdex", cpu=8, memory_gb=8, timeout_s=900),
    uses=("engines.superdex",),
)
def predict(job: Job) -> None:
    """`rollout`: one free run with the best numbers. `report`: what it does, and what the middle of many runs does in which every number,
    the filling of the pillows and the start are drawn from their doubts. `poses` are those of `fall.start`, beside which `by_litre.npz`
    says what a litre changes. `material`: params whose `fit["draws"]` holds sets of numbers drawn elsewhere. Beside the report lie
    `runs.json`, what every run was drawn from and what it did, and `ways.npz`, the ways of what falls in all of them."""
    import json

    from . import predict as p
    from . import told

    scene, params, camera, want = job.load("scene"), job.load("params"), job.load("camera"), job.params
    if lacking := [k for k in ("flies_until", "schedule") if want[k] is None]:
        raise ValueError(f"fall.predict needs {', '.join(lacking)}")
    if want["library_sha256"] not in (None, library := _library()):
        raise Refused(
            "other_library", f"the engine's library is {library[:12]}, the material is of {want['library_sha256'][:12]}"
        )
    beside = job.inputs["poses"] / "by_litre.npz"
    by_litre = dict(np.load(beside)) if beside.is_file() else {"litres": np.array([0.0, 0.0])}
    stuff = job.load("material")
    rows = stuff.fit.get("draws", []) if stuff else []
    middle = {n: q.value for n, q in stuff.values.items()} if stuff else None
    things, litres = sorted(scene.pos0), tuple(float(x) for x in by_litre["litres"])
    drawn = p.draws(params, want["start"], things, litres, len(rows) or want["runs"], job.seed, middle, rows)
    how = {k: want[k] for k in ("flies_until", "schedule", "frames", "settings", "settle")} | {"keep": False}
    first = how | {"keep": True, "halved_until": want["halved_until"], "alone_until": want["alone_until"]}
    readout = job.load("poses").readout_s
    did = _in_parallel(
        p.one,
        [(scene, params, camera, readout, d, by_litre, how if n else first) for n, d in enumerate(drawn)],
        want["at_once"],
        want["within_s"],
    )
    if "rollout" not in did[0]:  # what the others did is worth having, but there is nothing to hand on
        lost = "; ".join(
            f"{n}: {d.get('gave_up') or 'ended'} after {d.get('seconds', 0):.0f} s" for n, d in enumerate(did)
        )
        raise Refused("blew_up", f"the run with the best numbers did not end. {lost[:1500]}")
    job.save("rollout", did[0].pop("rollout"))
    table = told.spread([d["told"]["numbers"] if "told" in d else {} for d in did], [d["set"] for d in drawn])
    lost = [f"{n}: {d['gave_up']}" for n, d in enumerate(did) if "gave_up" in d]
    middles = {k: v["all"].get("median", v["all"].get("share")) if "all" in v else None for k, v in table.items()}
    best = {f"{k}/best": v["best"] for k, v in table.items()}
    job.save(
        "report", Report(middles | best, notes=[f"{len(did) - 1} runs with drawn numbers, {len(lost)} gave up", *lost])
    )
    ways = {
        f"{n}/{k}/{i}": x
        for n, d in enumerate(did)
        if "ways" in d
        for k in ("pos", "quat")
        for i, x in d["ways"][k].items()
    }
    clocks = {f"{n}/t": d["ways"]["t"] for n, d in enumerate(did) if "ways" in d}
    np.savez_compressed(job.outputs["report"] / "ways.npz", **ways, **clocks)
    kept = [{"draw": d} | {k: v for k, v in x.items() if k != "ways"} for d, x in zip(drawn, did)]
    text = json.dumps(
        told.plain({"litres": litres, "library_sha256": library, "table": table, "runs": kept}), allow_nan=False
    )
    (job.outputs["report"] / "runs.json").write_text(text)
    timed = lambda key: (
        [round(f(d[key] for d in did if key in d)) for f in (min, max)] if any(key in d for d in did) else None
    )
    job.note(
        gave_up=len(lost), litres=list(litres), library_sha256=library, seconds_per_run=timed("seconds"), search_s=timed("search_s"),
        check_gave_up=did[0].get("check_gave_up"), solver=did[0]["solver"],
    )  # fmt: skip


def _in_parallel(work: Any, tasks: list[tuple], at_once: int, within: float) -> list[dict[str, Any]]:
    """[work(*t) for t in tasks], each in a process of its own on one thread. Who is not back after `within` s, or whose process is gone,
    has only `gave_up`: one that hangs does not cost the others."""
    import multiprocessing
    import os
    import time

    os.environ |= dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"), "1")
    began = time.monotonic()
    out: list[dict[str, Any]] = []
    with multiprocessing.get_context("spawn").Pool(min(at_once, len(tasks)), maxtasksperchild=1) as pool:
        for asked in [pool.apply_async(work, t) for t in tasks]:
            try:
                out.append(asked.get(max(began + within - time.monotonic(), 0.01)))
            except multiprocessing.TimeoutError:
                out.append({"gave_up": f"not done after {within:g} s"})
        pool.terminate()
    return out


def _library() -> str:
    """The sha256 of the engine library that really ran."""
    import hashlib
    from pathlib import Path

    import superdex.physics as engine

    return hashlib.sha256((Path(engine.__path__[0]) / "_native/libmochi_physics.so").read_bytes()).hexdigest()


@module(
    "fall.seal",
    inputs={
        "report": Report, "clip": Clip, "camera": Camera, "poses": Poses, "scene": Scene, "params": Params, "material": Params,
    },
    outputs={"report": Report},
    params={
        "title": "What falls on two pillows, predicted",
        "what": [],  # sentences that open the page
        "known_and_not_used": [],  # what somebody at work on the clip knew about it beyond its cut
        "assumes": [],
        "may_go_wrong": [],
        "made_of": {},  # {what: its sha256}, besides what is found here: such as the code that made the runs, when it is not this one
    },
)  # fmt: skip
def seal(job: Job) -> None:
    """`prediction.json` beside the report: everything that `fall.predict` said about the film after the end of `clip`, in one file, and what
    that rests on. Its sha256 is in the notes: whoever keeps it can prove later that nothing was changed. `prediction.md` and `prediction.png`
    show the same for reading. `report` is that of `fall.predict`, and all other inputs are those from which it was made."""
    import datetime
    import hashlib
    import json
    from pathlib import Path

    from ..contract import media
    from . import sealed

    clip, camera, scene, want = job.load("clip"), job.load("camera"), job.load("scene"), job.params
    last = clip.first_frame + len(clip) - 1
    folder = job.inputs["report"]
    kept, ways = json.loads((folder / "runs.json").read_text()), np.load(folder / "ways.npz")
    beside = job.inputs["poses"] / "by_litre.npz"
    by_litre = dict(np.load(beside)) if beside.is_file() else {}
    pillow = scene.surfaces[next(iter(scene.soft))]
    pairs = {i: f"/pairs/{'__'.join(sorted((pillow, scene.surfaces[i])))}:friction" for i in scene.pos0}
    package = Path(__file__).parent.parent
    code = {f"code of {n}": package / n for n in ("fall", "contract", "engines/superdex")}
    made_of = sealed.fingerprints(
        {f"{n} (input)": job.inputs[n] for n in job.inputs} | {k: f for k, f in code.items() if f.is_dir()}
    )
    made_of |= {
        "engine library": kept["library_sha256"],
        "film up to the last frame seen": hashlib.sha256(Path(clip.video).read_bytes()).hexdigest(),
    }
    made_of |= want["made_of"]
    if said := job.load("material").fit.get("sha256"):
        made_of["table of draws"] = said
    told = {
        "title": want["title"], "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "clip": clip.source,
        **{k: want[k] for k in ("what", "known_and_not_used", "assumes", "may_go_wrong")},
        **sealed.prediction(kept, ways, scene, by_litre, camera, job.load("poses").readout_s, last, pairs), "made_of": made_of,
    }  # fmt: skip
    report = job.load("report")
    job.save("report", report)
    out = job.outputs["report"]
    text = json.dumps(told, indent=1, allow_nan=False)
    (out / "prediction.json").write_text(text)
    (out / "prediction.md").write_text(sealed.page(told, want["title"]))
    seen = media.read_video(clip.video, clip.size, last, last + 1)[0]
    media.write_image(out / "prediction.png", sealed.picture(told, seen, want["title"]))
    job.note(sha256=hashlib.sha256(text.encode()).hexdigest(), last_frame_seen=last, written=told["written"])


@module(
    "fall.score",
    inputs={"sealed": Report, "masks": Masks},
    outputs={"report": Report},
    params={"sha256": None},  # of `prediction.json`, as it was written down before anybody looked
)
def score(job: Job) -> None:
    """What the film shows after the last frame that the prediction had seen, against what the drawn runs say. `sealed` is the report of
    `fall.seal`, and `masks` go through the whole film. Another file than the one that was sealed is refused."""
    import hashlib
    import json

    from . import score as s

    raw = (job.inputs["sealed"] / "prediction.json").read_bytes()
    found = hashlib.sha256(raw).hexdigest()
    if job.params["sha256"] != found:
        raise Refused("not_the_sealed_file", f"prediction.json has the sha256 {found}, not {job.params['sha256']}")
    said, masks = json.loads(raw), job.load("masks")
    begin = int(np.searchsorted(masks.frames, said["last_frame_seen"] - 1))
    frames, later = masks.frames[begin:], {int(f): k for k, f in enumerate(masks.frames)}
    if len(frames) < 10:
        raise Refused(
            "film_too_short",
            f"the masks end in frame {masks.frames[-1]}, the prediction begins after {said['last_frame_seen']}",
        )
    fps, film, table = said["frames_per_second"], {}, {}
    for i, outlines in said["outlines"].items():
        shown = masks.mask(i)
        film[i] = s.events(
            frames, s.track(shown[begin:], said["radius_px"][i], said["lens_px"]), said["free_fall"][i], fps
        )
        for f, runs in outlines.items():
            if int(f) in later and shown[later[int(f)]].sum() >= s.SEEN:
                common = {n: s.overlap(shown[later[int(f)]], ring) for n, ring in runs.items()}
                if "0" in common:
                    table[f"{i}:overlap_{f}/best_run"] = common.pop("0")
                if common:
                    drawn = [*common.values()]
                    table[f"{i}:overlap_{f}/median"], table[f"{i}:overlap_{f}/most"] = (
                        float(np.median(drawn)),
                        max(drawn),
                    )
    held = s.compare(said, film)
    bands = [r for r in held.values() if "in_95" in r]
    table |= {f"{name}/{k}": None if v is None else float(v) for name, r in held.items() for k, v in r.items()}
    inside = {k: sum(r[f"in_{k}"] for r in bands) for k in ("68", "95")}
    notes = [
        f"of {len(bands)} numbers that the film has, {inside['68']} lie in the middle 68 of 100 runs and {inside['95']} in the middle 95"
    ]
    notes += [f"{name}: {r}" for name, r in held.items()]
    job.save("report", Report(table, notes=notes))
    job.note(sealed_sha256=found, numbers=len(bands), **{f"in_{k}": v for k, v in inside.items()})
