"""`register.solve`: camera, sizes and places of the main take. `register.place`: places in another take."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Asset, Assets, Camera, Clip, Job, Masks, Poses, Refused, Runtime, Shape, geom, mesh, module
from . import calibrate, disc, start, stick, still, wall
from .fit import Picture, Placed, fit_pose, pose_rows, solid_of

SCALE_SIGMA = 0.04  # of a box's size, when the recipe does not say
ROUNDING = (0.0007, 0.0006)  # m and its sigma: edges of a box, when the recipe does not say
# Share of the drawn outline that must be found in the picture. All boxes together in `solve`, where a wrong camera can still
# match most lines, and in `place`, where the camera is known; and each box by itself.
SOLVED, PLACED, FAIR = 0.85, 0.75, 0.5


def _outlines(masks: Masks, ids: list[str], frame: int) -> dict[str, start.Outline]:
    """Of the objects `ids` that can be seen in a frame."""
    row = int(np.flatnonzero(masks.frames == frame)[0])
    seen = {i: masks.mask(i)[row] for i in masks.ids()}
    least = 3e-4 * masks.size[0] * masks.size[1]
    return {
        i: start.outline(seen[i], np.any([m for j, m in seen.items() if j != i], 0))
        for i in ids
        if seen[i].sum() > least
    }


def _near(masks: Masks, object_id: str, first: int, stop: int) -> np.ndarray:
    """(H, W) bool: where an object was in frames [first, stop), and a little more."""
    import cv2

    rows = (masks.frames >= first) & (masks.frames < stop)
    wide = masks.size[0] // 32
    return cv2.dilate(masks.mask(object_id)[rows].any(0).astype(np.uint8), np.ones((wide, wide), np.uint8)) > 0


def _lying(outlines: dict, ids: list[str], state: calibrate.State, picture: Picture) -> dict[int, tuple]:
    """Poses of the boxes in the second picture. Outlines give several candidates, edges choose. A box whose few visible
    edges can be read in two ways is left out: the wrong reading would pull the camera."""
    camera, placed = state.view(), {}
    tries = {ids.index(i): start.lying(o, state.edges, camera.K[0, 0], camera.K[:2, 2], camera.T(), keep=8)
             for i, o in outlines.items()}  # fmt: skip
    order = sorted(tries, key=lambda b: tries[b][0][2])
    results: dict[int, list[Placed]] = {}
    for again in range(2):
        for b in order:
            others = [(state.solid(o), *pose) for o, pose in placed.items() if o != b]
            poses = [(r.pos, r.quat) for r in results[b][:3]] if again else [(p, q) for p, q, _ in tries[b]]
            found = [
                fit_pose(picture, camera, state.solid(b), *pose, others=others, reach=(8, 4, 2.5)) for pose in poses
            ]
            results[b] = sorted(found, key=_badness)
            placed[b] = results[b][0].pos, results[b][0].quat
    turns = geom.box_turns(state.edges)
    sure = {}
    for b, (best, *others) in results.items():
        apart = [r for r in others if geom.quat_angle(geom.quat_mul(r.quat, turns), best.quat).min() > np.radians(10)]
        if _badness(best) < 0.5 * min(map(_badness, apart), default=np.inf) and _badness(best) < 1:
            sure[b] = placed[b]
    return sure


def _badness(placed: Placed) -> float:
    """Mean squared offset on the outline, a sample without an edge counting as 2.5 px."""
    offset = np.where(placed.found.ok, np.nan_to_num(placed.found.offset), 2.5)[~placed.lines.crease]
    return float(np.mean(offset**2)) if len(offset) > 20 else np.inf


@module(
    "register.solve",
    inputs={"clip": Clip, "masks": Masks},
    outputs={"camera": Camera, "assets": Assets, "poses": Poses},
    params={
        "objects": [],  # the recipe's list; boxes need `kind = "box"` and `size_m`
        # Frames are [first, stop): [0, 81] is up to and including frame 80.
        "still": None,  # frames in which the boxes still stand; None: found from the pictures
        "rest": None,  # frames after everything has come to rest; None: the same
        "driver": None,  # frames that tell how the driver moves, before it touches anything; None: those of `still` that show it
        "wall": False,  # the strongest line above the objects is the foot of a wall, which the table mirrors
        "own_sigma_m": 0.0005,  # by how much two boxes of one kind may differ
        "lean_sigma_deg": 0.5,  # how crooked they may stand, not being cut exactly square
    },
    runtime=Runtime(cpu=4, memory_gb=8, timeout_s=600),
)
def solve(job: Job) -> None:
    clip, masks = job.load("clip"), job.load("masks")
    if clip.static_camera is False:
        raise Refused("moving_camera", "one still camera is needed")
    known = {o["id"]: o for o in job.params["objects"]}
    ids = [i for i in masks.ids("dynamic", "static") if known.get(i, {}).get("kind") == "box"]
    if not ids or any("size_m" not in known[i] for i in ids):
        raise Refused("no_known_size", "the recipe must list at least one box with its size_m: it sets the scale")
    sizes = np.array([known[i]["size_m"] for i in ids], float)
    if np.ptp(sizes, axis=0).max() > 0:
        raise Refused("different_sizes", "all boxes must be of one kind for now")
    drivers = masks.ids("driver")
    if len(drivers) > 1:
        raise Refused("two_drivers", f"{drivers}: one is all this module can fit")
    first = job.params["still"] or still.quiet(clip, masks)
    last = job.params["rest"] or still.quiet(clip, masks, from_end=True)
    before = job.params["driver"] or (_shown(masks, drivers[0], first) if drivers else first)

    outlines = _outlines(masks, ids, first[0])
    if set(outlines) != set(ids):
        raise Refused("object_not_seen", f"{sorted(set(ids) - set(outlines))} cannot be seen in frame {first[0]}")
    pictures = [Picture(still.median(clip, *stretch), clip.size) for stretch in (first, last)]
    box = known[ids[0]]
    size_sigma, rounding = box.get("size_sigma", SCALE_SIGMA), box.get("rounding_m", ROUNDING[0])
    prior = calibrate.Prior(
        sizes[0], tolerance=size_sigma * sizes[0], own=job.params["own_sigma_m"],
        lean=np.radians(job.params["lean_sigma_deg"]), radius=rounding, radius_sigma=box.get("rounding_sigma_m", ROUNDING[1]),
    )  # fmt: skip
    guesses = start.standing([outlines[i] for i in ids], sizes, clip.size)
    state, rough = _first_fit([_state(g, sizes[0], clip.size, rounding) for g in guesses], pictures[0], prior)
    sights = [s for i in drivers for g, f in enumerate((before, last)) for s in _sights(clip, masks, i, f, g)]
    if drivers:
        blocks = [(state.solid(b), *pose) for b, pose in state.poses(0).items()]
        state.disc = np.array([*vars(disc.disc(pictures[0], state.view(), stick.crossing(sights), blocks)[0]).values()])
    state.rest = _lying(_outlines(masks, ids, last[1] - 1), ids, state, pictures[1])
    result = calibrate.fit(state, pictures, prior)
    _check([(ids[s.box], s.found.ok[~s.lines.crease]) for s in result.seen if s.box >= 0], SOLVED)
    state = result.state
    camera = _camera(result, clip, size_sigma)

    below = disc.Disc(*map(float, state.disc)) if drivers else None
    turning = stick.turning(sights, camera, below) if drivers else None
    folder = job.scratch / "meshes"
    folder.mkdir(exist_ok=True)
    items = [_box_asset(i, known[i], state.edges + state.own[b], state.radius, folder) for b, i in enumerate(ids)]
    for i in drivers:
        items.append(_stick_asset(i, known.get(i, {}), turning, folder))
        mesh.write_obj(folder / "disc.obj", disc.solid(below))
        items.append(
            Asset("disc", "background", [], "disc.obj", 0.0, [0.0] * 3, method="outline of an upright cylinder")
        )
    foot = None
    if job.params["wall"]:
        foot = wall.foot_line(pictures[0], camera, np.any([masks.mask(i)[0] for i in masks.ids()], 0))
        if foot is None:
            raise Refused("wall_not_found", "no straight line crosses the picture above the objects")
        mesh.write_obj(folder / "wall.obj", wall.quad(foot, camera))
        items.append(Asset("wall", "background", [], "wall.obj", 0.0, [0.0] * 3, method="plane above its foot line"))
    sigma = result.sigma()
    spread = float((sigma[result.layout.edges] / state.edges).max())
    job.save("camera", camera)
    job.save("assets", Assets(items, folder, metric=True, size_sigma=spread))
    job.save("poses", _poses(clip, ids, result, first, last, drivers, turning, before))
    job.note(
        **_numbers(result, ids), **(_driver_numbers(turning, result) if drivers else {}), starts=rough,
        still=list(first), rest=list(last), driver=list(before),
        wall_foot_px=None if foot is None else np.round(foot[:, 1], 1).tolist(),
    )  # fmt: skip


def _shown(masks: Masks, driver: str, stretch: tuple[int, int]) -> list[int]:
    """[first, stop) of the frames in `stretch` that show the driver."""
    rows = (masks.frames >= stretch[0]) & (masks.frames < stretch[1]) & masks.mask(driver).any((1, 2))
    if rows.sum() < 5:
        raise Refused("driver_not_found", f"{driver} shows in {rows.sum()} of the frames {list(stretch)} before anything "
                      "moves; say in the recipe which frames tell how it turns")  # fmt: skip
    frames = masks.frames[rows]
    return [int(frames[0]), int(frames[-1]) + 1]


def _first_fit(states: list[calibrate.State], picture: Picture, prior: calibrate.Prior) -> tuple[calibrate.State, list]:
    """The outlines alone allow several cameras and places. The edges are fitted from each start, and the best fit counts
    unless another one elsewhere is as good. Also returned: focal length and misfit of each."""
    stiff = replace(prior, own=1e-7, lean=1e-7)
    fits = [calibrate.fit(state, [picture], stiff, reach=(6, 4, 2.5)) for state in states]
    fits.sort(key=_misfit)
    best, note = fits[0], [[round(float(np.exp(f.state.camera[0])), 1), round(_misfit(f), 3)] for f in fits]
    for other in fits[1:]:
        same = abs(other.state.camera[0] - best.state.camera[0]) < 0.1 and all(
            np.linalg.norm(p - q) < 0.1 * prior.size.max()
            and geom.quat_angle(geom.quat_mul(a, geom.box_turns(prior.size)), b).min() < np.radians(10)
            for (p, a), (q, b) in zip(best.state.poses(0).values(), other.state.poses(0).values())
        )
        if not same and _misfit(other) < 1.2 * _misfit(best):
            raise Refused("ambiguous", f"two different scenes fit alike; focal length and misfit of all: {note}")
    return best.state, note


def _misfit(result: calibrate.Fit) -> float:
    """Mean squared offset on the outlines of the boxes, px^2; a sample without an edge counts as 2.5 px."""
    offset = [
        np.where(s.found.ok, np.nan_to_num(s.found.offset), 2.5)[~s.lines.crease] for s in result.seen if s.box >= 0
    ]
    return float(np.mean(np.concatenate(offset) ** 2))


def _state(guess: start.Start, size: np.ndarray, picture: tuple[int, int], radius: float) -> calibrate.State:
    camera = np.array(
        [np.log(guess.focal), picture[0] / 2, picture[1] / 2, guess.pitch, guess.roll, np.log(guess.height)]
    )
    place = np.concatenate([guess.xy, guess.yaw[:, None], np.zeros((len(guess.xy), 2))], 1)
    return calibrate.State(picture, camera, size.copy(), np.zeros((len(place), 3)), radius, guess.turn, place)


def _check(found: list[tuple[str, np.ndarray]], good: float) -> None:
    """`found`: a box and which of its drawn lines were found in one picture. Boxes differ a little from the common size,
    so one of them may miss some lines; all of them together may not."""
    share = np.concatenate([ok for _, ok in found]).mean()
    poor = {i: round(float(ok.mean()), 2) for i, ok in found if ok.mean() < FAIR}
    if share < good or poor:
        raise Refused(
            "no_lock", f"{share:.0%} of the drawn lines were found in the picture; too few on {poor or 'none'}"
        )


def _camera(result: calibrate.Fit, clip: Clip, scale_sigma: float) -> Camera:
    offsets = np.concatenate([s.found.offset[s.found.ok & ~s.lines.crease] for s in result.seen if s.box >= 0])
    made = result.state.view()
    return Camera(clip.size, made.K, made.T(), clip.t, metric=True, scale_sigma=scale_sigma, scale_anchor="known_size",
                  residual_px=float(np.sqrt(np.mean(offsets**2))))  # fmt: skip


def _sights(clip: Clip, masks: Masks, object_id: str, stretch: tuple[int, int], group: int) -> list[stick.Sight]:
    a, b = stretch
    frames = np.arange(a, b, max(1, (b - 1 - a) // 19))
    return stick.sights(clip, frames, _near(masks, object_id, a, b), group, still.photo_scale(clip))


def _driver_numbers(found: stick.Turning, result: calibrate.Fit) -> dict[str, Any]:
    form, on_disc = found.form, np.concatenate([s.found.offset[s.found.ok] for s in result.seen if s.box < 0])
    return {
        **_motion(found),
        "stick_slope_deg": round(float(np.degrees(form.slope)), 2),
        "stick_mm": {
            k: round(1e3 * getattr(form, k), 2) for k in ("x", "y", "z", "aside", "wide", "high", "tip", "taper")
        },
        "stick_after_contact_off": None if found.late is None else np.round(np.degrees(found.late), 3).tolist(),
        "disc_mm": np.round(1e3 * result.state.disc[:5], 2).tolist(),
        "lid_lean_deg": np.round(np.degrees(result.state.disc[5:]), 2).tolist(),
        "disc_rms_px": round(float(np.sqrt(np.mean(on_disc**2))), 3),
    }


def _motion(found: stick.Turning) -> dict[str, Any]:
    return {
        "stick_deg_per_s": np.round(np.degrees([found.rate, found.sigma[-1]]), 3).tolist(),
        "stick_deg_at_0": np.round(np.degrees([found.angle, found.sigma[-2]]), 3).tolist(),
        "stick_rms_px": round(found.rms_px, 3),
        "stick_coverage": round(found.coverage, 3),
    }


def _box_asset(object_id: str, known: dict, size: np.ndarray, radius: float, folder: Path) -> Asset:
    made = mesh.box(size, radius, segments=6)
    mesh.write_obj(folder / f"{object_id}.obj", made)
    volume, _, inertia = mesh.solid(made)
    shape = Shape("box", size.tolist(), rounding=radius)
    return Asset(object_id, known["role"], [shape], f"{object_id}.obj", volume, np.diag(inertia).tolist(),
                 symmetry="box", surface=known.get("surface", ""), method="outline and creases, register.solve")  # fmt: skip


def _stick_asset(object_id: str, known: dict, turning: stick.Turning, folder: Path) -> Asset:
    made, _ = turning.form.body()
    for name in (object_id, f"{object_id}_hull"):  # two files: a later module may dress the first one
        mesh.write_obj(folder / f"{name}.obj", made)
    volume, _, inertia = mesh.solid(made)
    moments, axes = mesh.principal(inertia)
    shape = Shape("convex", mesh=f"{object_id}_hull.obj")
    return Asset(object_id, "driver", [shape], f"{object_id}.obj", volume, moments.tolist(), axes.tolist(),
                 surface=known.get("surface", ""), method="edges over many frames, register.solve")  # fmt: skip


def _poses(clip: Clip, ids: list[str], result: calibrate.Fit, first, last, drivers, turning, before) -> Poses:
    """Boxes: one measurement for all frames of a still stretch. The driver: its two numbers carried through the clip."""
    state, count = result.state, len(clip)
    out = _empty(np.arange(count), clip.t, [*ids, *drivers])
    for s in result.seen:
        if s.box < 0:
            continue
        pos, quat = state.poses(s.picture)[s.box]
        rows = pose_rows(state.view(), s.lines, pos, quat)
        if s.picture:  # of the equal poses of a box, the one it reaches with the smallest turn
            equal = geom.quat_mul(quat, geom.box_turns(state.edges))
            quat = equal[np.argmin(geom.quat_angle(equal, state.standing(s.box)[1]))]
        else:
            pos, quat = state.upright(s.box)
        info = rows.T @ (rows * s.weight[:, None]) / result.scale**2
        _write(out, ids[s.box], last if s.picture else first, pos, quat, info)
    for i in drivers:
        _write_turning(out, i, turning, before)
    return out


def _empty(frames: np.ndarray, t: np.ndarray, ids: list[str]) -> Poses:
    n = len(frames)
    pos, quat = ({i: np.full((n, k), np.nan) for i in ids} for k in (3, 4))
    return Poses(frames, t, pos, quat, {i: np.zeros((n, 6, 6)) for i in ids}, {i: np.full(n, 3) for i in ids},
                 metric=True)  # fmt: skip


def _write(out: Poses, object_id: str, stretch: tuple[int, int], pos, quat, info) -> None:
    here = (out.frames >= stretch[0]) & (out.frames < stretch[1])
    out.pos[object_id][here], out.quat[object_id][here] = pos, quat
    out.info[object_id][here], out.state[object_id][here] = info, 0


def _write_turning(out: Poses, object_id: str, turning: stick.Turning, before: tuple[int, int]) -> None:
    """Every frame of `out` from the angle and the speed; information only in the frames that told them."""
    out.pos[object_id][:], out.quat[object_id][:] = turning.at(out.t)
    out.state[object_id][:] = 0
    told = (out.frames >= before[0]) & (out.frames < before[1])
    middle = out.t[told].mean()
    spread = np.hypot(turning.sigma[-2] + turning.sigma[-1] * middle, 0.001)  # rad; the bend of the frames themselves
    out.info[object_id][told] = np.diag([1e6, 2.5e5, 1e6, 1e4, 1e4, 1 / spread**2])


def _numbers(result: calibrate.Fit, ids: list[str]) -> dict[str, Any]:
    state, sigma, layout = result.state, result.sigma(), result.layout
    outline = np.concatenate([s.found.offset[~s.lines.crease] for s in result.seen if s.box >= 0])
    offsets = np.abs(outline[np.isfinite(outline)])
    focal, height = np.exp(state.camera[[0, 5]])
    distance = np.linalg.norm(np.r_[state.place[:, :2].mean(0), state.edges[2] / 2 - height])
    line = np.diff(state.place[:, :2], axis=0)
    unit = np.sqrt(np.diag(result.covariance))
    return {
        "residual_median_px": round(float(np.median(offsets)), 3),
        "residual_p95_px": round(float(np.percentile(offsets, 95)), 3),
        "coverage": round(float(np.isfinite(outline).mean()), 3),
        "lying": [ids[b] for b in sorted(state.rest)],
        "line_error_px": round(0.25 * result.scale, 3),
        "focal_px": [round(float(focal), 1), round(float(focal * sigma[0]), 1)],
        "principal_px": np.round(state.camera[1:3], 1).tolist(),
        "pitch_deg": np.round(np.degrees([state.camera[3], sigma[3]]), 3).tolist(),
        "roll_deg": np.round(np.degrees([state.camera[4], sigma[4]]), 3).tolist(),
        "height_mm": np.round(1e3 * height * np.array([1, sigma[5]]), 2).tolist(),
        "distance_mm": round(1e3 * float(distance), 1),
        "focal_height_correlation": round(float(result.covariance[0, 5] / unit[0] / unit[5]), 3),
        "size_mm": np.round(1e3 * state.edges, 2).tolist(),
        "size_sigma_mm": np.round(1e3 * sigma[layout.edges], 2).tolist(),
        "own_mm": {i: np.round(1e3 * state.own[b], 2).tolist() for b, i in enumerate(ids)},
        "rounding_mm": np.round(1e3 * np.array([state.radius, sigma[layout.radius]]), 2).tolist(),
        "place_mm_deg": {i: np.round([*state.upright(b)[0][:2] * 1e3, np.degrees(state.place[b, 2])], 2).tolist()
                         for b, i in enumerate(ids)},
        "lean_deg": {i: np.round(np.degrees(state.place[b, 3:]), 2).tolist() for b, i in enumerate(ids)},
        "spacing_mm": np.round(1e3 * np.linalg.norm(line, axis=1), 2).tolist(),
    }  # fmt: skip


@module(
    "register.place",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses},
    outputs={"poses": Poses},
    params={
        "still": None,  # as in `register.solve`; a clip kept back for scoring must be told it: nothing after it is read
        "driver": None,
    },
    runtime=Runtime(cpu=4, memory_gb=8, timeout_s=600),
)
def place(job: Job) -> None:
    """`clip` and `masks` are the other take; `camera`, `assets` and `poses` are what `register.solve` made of the main one.
    Free are x, y and yaw of every box and the driver's angle and speed. Nothing else, and no frame after `still`."""
    clip, masks, camera, assets = (job.load(k) for k in ("clip", "masks", "camera", "assets"))
    if tuple(clip.size) != tuple(camera.size) or camera.T_world_cam.ndim != 2:
        raise Refused("other_camera", "the take must have the size of the main clip, and the camera must stand still")
    if clip.holdout and not job.params["still"]:
        raise Refused("still_unknown", "the recipe must say which frames of a held-out clip may be read")
    first = job.params["still"] or still.quiet(clip, masks)
    before = job.params["driver"] or first
    if before[1] > first[1]:
        raise Refused("still_unknown", f"driver frames {before} go beyond the still ones {first}")
    ids = [i for i in masks.ids("dynamic") if assets.get(i).collision[0].kind == "box"]
    outlines = _outlines(masks, ids, first[0])
    if set(outlines) != set(ids):
        raise Refused("object_not_seen", f"{sorted(set(ids) - set(outlines))} cannot be seen in frame {first[0]}")
    picture = Picture(still.median(clip, *first), clip.size)
    solids = {i: solid_of(assets, i) for i in ids}
    sizes = np.array([assets.get(i).collision[0].size for i in ids])
    guess = start.standing([outlines[i] for i in ids], sizes, clip.size, camera)[0]
    placed = {i: guess.pose(b, sizes[b]) for b, i in enumerate(ids)}
    results: dict[str, Placed] = {}
    for reach in ((8, 5, 3), (2, 1.5)):  # twice, because each box hides a part of its neighbours
        for i in ids:
            others = [(solids[o], *placed[o]) for o in ids if o != i]
            results[i] = fit_pose(picture, camera, solids[i], *placed[i], others=others, reach=reach, free=UPRIGHT)
            placed[i] = results[i].pos, results[i].quat
    _check([(i, r.found.ok[~r.lines.crease]) for i, r in results.items()], PLACED)

    main, drivers = job.load("poses"), masks.ids("driver")
    frames = np.arange(*first)
    out = _empty(frames, clip.t[frames], [*ids, *drivers])
    notes: dict[str, Any] = {}
    for i in ids:
        _write(out, i, first, results[i].pos, results[i].quat, results[i].info)
    for i in drivers:
        form = stick.form_of(mesh.read_obj(assets.meshes / assets.get(i).collision[0].mesh), main, i)
        found = stick.turning(_sights(clip, masks, i, before, 0), camera, known=form)
        _write_turning(out, i, found, before)
        notes |= _motion(found)
    offsets = np.abs(np.concatenate([r.found.offset[r.found.ok & ~r.lines.crease] for r in results.values()]))
    rows = np.array([[*results[i].pos[:2] * 1e3, np.degrees(_yaw(results[i].quat))] for i in ids])
    job.save("poses", out)
    job.note(
        residual_median_px=round(float(np.median(offsets)), 3),
        residual_p95_px=round(float(np.percentile(offsets, 95)), 3),
        coverage={i: round(r.coverage, 3) for i, r in results.items()},
        place_mm_deg={i: np.round(row, 2).tolist() for i, row in zip(ids, rows)},
        spacing_mm=np.round(np.linalg.norm(np.diff(rows[:, :2], axis=0), axis=1), 2).tolist(),
        still=list(first), driver=list(before), **notes,
    )  # fmt: skip


UPRIGHT = np.eye(6)[:, [0, 1, 5]]  # what a box that stands on the table can still do: x, y and yaw


def _yaw(quat: np.ndarray) -> float:
    """Turn about the vertical, of a pose that only turned about it from one of `start.rests`."""
    R = geom.quat_to_mat(quat)
    flat = R[:2, np.argmin(np.abs(R[2]))]
    return float((np.arctan2(flat[1], flat[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
