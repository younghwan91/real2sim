"""`register.solve`: camera, sizes and places of the main take. `register.place`: places in another take."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Asset, Assets, Camera, Clip, Job, Masks, Poses, Refused, Runtime, Shape, geom, mesh, module
from . import calibrate, disc, start, stick, still, wall
from .fit import Picture, Placed, draw, fit_pose, hidden, search, solid_of

SCALE_SIGMA = 0.04  # of a box's size, when the recipe does not say
ROUNDING = (0.0014, 0.0006)  # m and its sigma: edges of a box, when the recipe does not say
# Share of the drawn outline that must be found in the picture. All boxes together in `solve`, where a wrong camera can still
# match most lines, and in `place`, where the camera is known; and each box by itself.
SOLVED, PLACED, FAIR = 0.85, 0.75, 0.5
CLEAR = 0.6  # px, rms over the outline of one box
UNLIKE = 3.0  # sigmas: a cue that moves the camera further from what the boxes say is not what its model takes it for
LATE = np.radians(2)  # how far the driver may be off its own steady turn in the last frames, or three sigmas of that
TOLD = 0.004  # m, sigma of a box at rest along any axis: above it, too little of the box is seen to say how it lies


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


NEAR = 0.008  # m: a box whose lowest point seems to be no higher touches the table; one that lies on another is higher


def _lying(outlines: dict, ids: list[str], state: calibrate.State, picture: Picture) -> dict[int, tuple]:
    """Poses of the boxes in the second picture. Outlines give several candidates, edges choose. A box whose few visible
    edges can be read in two ways is left out: the wrong reading would pull the camera. A box at rest lies on a face or on
    an edge; a reading that stands it on one corner is wrong however well it fits."""
    camera, placed = state.view(), {}

    def on_corner(r: Placed) -> bool:
        height = calibrate.touch(state.edges, state.radius, r.pos, r.quat)[0]
        return len(height) == 1 and height[0] < NEAR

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
            results[b] = sorted(found, key=lambda r: (on_corner(r), _badness(r)))
            placed[b] = results[b][0].pos, results[b][0].quat
    turns = geom.box_turns(state.edges)
    sure = {}
    for b, (best, *others) in results.items():
        if on_corner(best):
            continue
        others = [r for r in others if not on_corner(r)]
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
    # `first`: a camera to start from, with its sigmas beside its points, as `geometry.start` and `geometry.refine` make it
    inputs={"clip": Clip, "masks": Masks, "first": Camera},
    optional=("first",),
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
        # The turning driver helps to find the camera. Not finished: right on synthetic clips, but on a real one the end of the
        # stick came to lie 5 px off in the frames after the event.
        "driver_tells": False,
        "lid_lean_sigma_deg": 0.05,  # how far the driver's turntable may be out of level against the table
        "square_end": False,  # the driver, a stick, is cut off square; False: it has a point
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
        lid_lean=np.radians(job.params["lid_lean_sigma_deg"]),
    )  # fmt: skip
    prior, state, rough, first_camera = _started(
        [outlines[i] for i in ids], sizes, job.load("first"), clip.size, pictures[0], prior
    )
    sights = [s for i in drivers for g, f in enumerate((before, last)) for s in _sights(clip, masks, i, f, g)]
    if drivers:
        blocks = [(state.solid(b), *pose) for b, pose in state.poses(0).items()]
        state.disc = np.array([*vars(disc.disc(pictures[0], state.view(), stick.crossing(sights), blocks)[0]).values()])
    state.rest = _lying(_outlines(masks, ids, last[1] - 1), ids, state, pictures[1])
    low = {b: calibrate.touch(state.edges, state.radius, *pose)[0].min() for b, pose in state.rest.items()}
    state.touching = tuple(b for b, height in low.items() if height < NEAR)
    cues, turning, boxes_only = {"first": first_camera}, None, replace(prior, lid=calibrate.FOLLOWS)
    result = calibrate.fit(state, pictures, boxes_only)
    lost = {s.box for s in result.seen if s.picture and s.found.ok[~s.lines.crease].mean() < FAIR}
    if lost:  # read the wrong way; it must not pull the camera
        state = replace(result.state, rest={b: pose for b, pose in result.state.rest.items() if b not in lost})
        state.touching = tuple(b for b in state.touching if b not in lost)
        result = calibrate.fit(state, pictures, boxes_only)
    if drivers:
        helped = calibrate.fit(result.state, pictures, prior, reach=(2.5, 1.5))
        result, cues["lid"] = _asked(result, helped)
        taper = stick.SQUARE if job.params["square_end"] else stick.POINT
        turning = stick.turning(sights, result.state.view(), disc.Disc(*map(float, result.state.disc)), taper=taper)
    if drivers and job.params["driver_tells"]:
        state, held = replace(result.state, stick=turning.numbers), prior if cues["lid"]["used"] else boxes_only
        result, cues["driver"] = _asked(result, calibrate.fit(state, pictures, held, sights=sights))
    _check([(ids[s.box], s.found.ok[~s.lines.crease]) for s in result.seen if s.box >= 0], SOLVED)
    state = result.state
    camera = _camera(result, clip, size_sigma)

    below = disc.Disc(*map(float, state.disc)) if drivers else None
    if drivers:
        turning = stick.turning(sights, camera, below, start=turning.numbers if state.stick is None else state.stick)
        passed_on = calibrate.carried(result, turning.numbers, sights)
    if turning and turning.late:
        off, _, own = turning.late
        row = stick.later(sights, turning.numbers)[0]
        may = max(LATE, 3 * np.hypot(own, np.sqrt(row @ passed_on @ row)))
        cues["driver_late_deg"] = np.round(np.degrees([off, may]), 2).tolist()
        if abs(off) > may:
            raise Refused("driver_unsteady", f"in the last frames {drivers[0]} is {np.degrees(off):+.1f} deg off the turn it makes "
                          f"before it touches anything (at most {np.degrees(may):.1f}): it does not turn evenly, or the camera or "
                          "its form is wrong")  # fmt: skip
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
    assets = Assets(items, folder, metric=True, size_sigma=spread)
    poses = _poses(clip, ids, result, first, last, drivers, turning, before, prior.own)
    if poor := _beside(pictures[0], camera, assets, poses, ids, first[0]):
        raise Refused("no_lock", OFF.format(poor))
    lying = [ids[b] for b in sorted(state.rest)]
    unsure = {ids[b]: "read the wrong way" for b in lost} | _beside(pictures[1], camera, assets, poses, lying, last[0])
    row = int(np.flatnonzero(poses.frames == last[0])[0])
    unsure |= {i: "too little seen" for i in lying if poses.sigma(i)[row, :3].max() > TOLD}
    for i in unsure:
        _forget(poses, i, last)
    job.save("camera", camera)
    job.save("assets", assets)
    job.save("poses", poses)
    job.note(
        **_numbers(result, ids), **(_driver_numbers(turning, result, passed_on) if drivers else {}), starts=rough,
        cues=cues,
        still=list(first), rest=list(last), driver=list(before), lying_unsure=unsure,
        wall_foot_px=None if foot is None else np.round(foot[:, 1], 1).tolist(),
    )  # fmt: skip


def _started(
    outlines: list, sizes: np.ndarray, camera: Camera | None, size: tuple[int, int], picture: Picture, prior: calibrate.Prior
):  # fmt: skip
    """The boxes in the first picture, from a first camera if there is one that can be used and the boxes agree with it,
    otherwise from their outlines alone: the prior from then on, the state, what `_first_fit` notes, and a note on that camera."""

    def fitted(prior: calibrate.Prior) -> tuple[calibrate.State, list]:
        guesses = start.standing(outlines, sizes, size, keep=6, near=prior.camera)
        return _first_fit([_state(g, sizes[0], size, prior.radius) for g in guesses], picture, prior)

    if camera is None:
        return prior, *fitted(prior), None
    known, why_not = _first(camera, size)
    if known is None:
        return prior, *fitted(prior), {"used": False, "why": why_not}
    helped = replace(prior, camera=known)
    state, rough = fitted(helped)
    # Asked with that camera let go: as long as it holds them, the boxes seem to agree with any camera that claims to be sure.
    boxes = calibrate.fit(state, [picture], prior, reach=(4, 2.5, 1.5))
    there, sure = (x[calibrate.FIRST] for x in (boxes.state.camera, boxes.sigma()))
    off = np.abs(there - known[0]) / np.hypot(known[1], sure)
    note = {"sigmas_off": dict(zip(np.array(calibrate.CAMERA)[calibrate.FIRST].tolist(), off.round(1).tolist()))}
    if off.max() < UNLIKE:
        return helped, state, rough, {"used": True} | note
    return prior, *fitted(prior), {"used": False, "why": "the boxes say otherwise"} | note


def _first(camera: Camera, size: tuple[int, int]) -> tuple[tuple[np.ndarray, np.ndarray] | None, str]:
    """Log focal length, pitch, roll and log height of a first camera, and their sigmas; or why it cannot be used. Its height
    must be metric, because it decides which side of a box is down."""
    if tuple(camera.size) != tuple(size) or camera.T_world_cam.ndim != 2:
        raise Refused("other_camera", "the first camera must have the size of the clip and stand still")
    if not camera.metric:
        return None, "its height is not in metres"
    if camera.points is None:
        return None, "it has no sigmas"
    with np.load(camera.points) as beside:
        if "sigma" not in beside:
            return None, "it has no sigmas"
        sigma = beside["sigma"].astype(float)
    up = camera.T()[2]
    return (np.array([np.log(camera.K[0, 0]), np.arcsin(-up[2]), np.arctan2(-up[0], -up[1]), np.log(up[3])]), sigma), ""


def _asked(boxes: calibrate.Fit, helped: calibrate.Fit) -> tuple[calibrate.Fit, dict[str, Any]]:
    """`helped` had one cue more than `boxes`. It counts only if the boxes allow the camera it found: a lid with a rounded rim
    fits its outline as well as a sharp one, with a camera that is half a degree wrong. And what the notes say about it."""
    off = calibrate.disagreement(boxes, helped)
    used = bool(off.max() < UNLIKE)
    note = {"used": used, "sigmas_off": dict(zip(calibrate.CAMERA, off.round(1).tolist()))}
    return (helped if used else boxes), note | {"camera_without": _eye(boxes), "camera_with": _eye(helped)}


def _shown(masks: Masks, driver: str, stretch: tuple[int, int]) -> list[int]:
    """[first, stop) of the frames in `stretch` that show the driver."""
    rows = (masks.frames >= stretch[0]) & (masks.frames < stretch[1]) & masks.mask(driver).any((1, 2))
    if rows.sum() < 5:
        raise Refused("driver_not_found", f"{driver} shows in {rows.sum()} of the frames {list(stretch)} before anything "
                      "moves; say in the recipe which frames tell how it turns")  # fmt: skip
    frames = masks.frames[rows]
    return [int(frames[0]), int(frames[-1]) + 1]


def _first_fit(states: list[calibrate.State], picture: Picture, prior: calibrate.Prior) -> tuple[calibrate.State, list]:
    """The outlines alone allow several cameras and places, so the edges are fitted from each start: first with the form
    held firmly, then with all freedom. The best fit counts, unless another one elsewhere is as good. Starts that lead
    nowhere are dropped. Also returned: focal length and misfit of each."""
    firm = replace(prior, tolerance=np.minimum(prior.tolerance, 0.01 * prior.size), own=min(prior.own, 3e-4), lean=1e-4)
    fits = []
    for state in states:
        try:
            state = calibrate.fit(state, [picture], firm, reach=(6, 4, 2.5)).state
            fits.append(calibrate.fit(state, [picture], prior, reach=(4, 2.5, 1.5)))
        except np.linalg.LinAlgError:
            continue
    fits = sorted((f for f in fits if np.isfinite(_misfit(f))), key=_misfit)
    if not fits:
        raise Refused("no_start", "no start leads to a camera that sees the edges where they are")
    best, note = fits[0], [[round(float(np.exp(f.state.camera[0])), 1), round(_misfit(f), 3)] for f in fits]
    for other in fits[1:]:
        if (apart := _elsewhere(best.state, other.state)) and _misfit(other, apart) < 1.3 * _misfit(best, apart):
            raise Refused("ambiguous", f"two different scenes fit alike; focal length and misfit of all: {note}")
    return best.state, note


def _elsewhere(a: calibrate.State, b: calibrate.State) -> list[int]:
    """The boxes that make `b` another scene, not the same one a little less well fitted: focal length and distance trade
    places. All of them when the camera is another one."""
    turns = [geom.quat_angle(geom.quat_mul(p[1], geom.box_turns(a.edges)), q[1]).min()
             for p, q in zip(a.poses(0).values(), b.poses(0).values())]  # fmt: skip
    other_camera = abs(a.camera[0] - b.camera[0]) > np.log(1.4)
    return [k for k, turn in enumerate(turns) if other_camera or turn > np.radians(15)]


def _misfit(result: calibrate.Fit, boxes: list[int] | None = None) -> float:
    """Mean squared offset on the outlines of the boxes, px^2; a sample without an edge counts as 2.5 px."""
    offset = [np.where(s.found.ok, np.nan_to_num(s.found.offset), 2.5)[~s.lines.crease]
              for s in result.seen if s.box >= 0 and (boxes is None or s.box in boxes)]  # fmt: skip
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


OFF = (
    "the outlines in the picture lie beside the drawn ones, px rms: {} (at most "
    + str(CLEAR)
    + "). The camera or the size of "
    "the boxes is wrong, or one of them is not a box"
)


def _beside(
    picture: Picture, camera: Camera, assets: Assets, poses: Poses, ids: list[str], frame: int
) -> dict[str, float]:
    """The boxes that do not lie where they are drawn, px rms. A wrong box finds lines too, only not where it draws them, so
    this looks further than the last round of the fit. It reads what is saved: what got lost on the way shows as well."""
    row = int(np.flatnonzero(poses.frames == frame)[0])
    at = {i: (solid_of(assets, i), poses.pos[i][row], poses.quat[i][row]) for i in ids}
    off = {}
    for i, place in at.items():
        lines = draw(place[0], camera, *place[1:])
        lines = lines[~lines.crease & ~hidden(lines, camera, [at[o] for o in ids if o != i])]
        found = search(picture, lines, 2.5)
        off[i] = float(np.sqrt(np.mean(found.offset[found.ok] ** 2))) if found.ok.any() else np.inf
    return {i: round(v, 2) for i, v in off.items() if not v <= CLEAR}


def _camera(result: calibrate.Fit, clip: Clip, scale_sigma: float) -> Camera:
    offsets = np.concatenate([s.found.offset[s.found.ok & ~s.lines.crease] for s in result.seen if s.box >= 0])
    made = result.state.view()
    return Camera(clip.size, made.K, made.T(), clip.t, metric=True, scale_sigma=scale_sigma, scale_anchor="known_size",
                  residual_px=float(np.sqrt(np.mean(offsets**2))))  # fmt: skip


def _sights(clip: Clip, masks: Masks, object_id: str, stretch: tuple[int, int], group: int) -> list[stick.Sight]:
    a, b = stretch
    frames = np.arange(a, b, max(1, (b - 1 - a) // 19))
    return stick.sights(clip, frames, _near(masks, object_id, a, b), group, still.photo_scale(clip))


def _driver_numbers(found: stick.Turning, result: calibrate.Fit, passed_on: np.ndarray) -> dict[str, Any]:
    form, on_disc = found.form, np.concatenate([s.found.offset[s.found.ok] for s in result.seen if s.box < 0])
    return {
        **_motion(found, passed_on),
        "stick_slope_deg": round(float(np.degrees(form.slope)), 2),
        "stick_mm": {
            k: round(1e3 * getattr(form, k), 2) for k in ("x", "y", "z", "aside", "wide", "high", "tip", "taper")
        },
        "stick_after_contact_off": None if found.late is None else np.round(np.degrees(found.late), 3).tolist(),
        "disc_mm": np.round(1e3 * result.state.disc[:5], 2).tolist(),
        "lid_lean_deg": np.round(np.degrees(result.state.disc[5:]), 2).tolist(),
        "disc_rms_px": round(float(np.sqrt(np.mean(on_disc**2))), 3),
    }


def _motion(found: stick.Turning, passed_on: np.ndarray | None = None) -> dict[str, Any]:
    """`passed_on`: covariance of its numbers from camera and disc, see `calibrate.carried`. The poses' `info` leaves that
    out, as the contract says; without it the speed seems ten times better known than it is."""
    more = np.zeros(2) if passed_on is None else np.diag(passed_on)[stick.FORM : stick.FORM + 2]
    at_0, rate = np.sqrt(found.sigma[-2:] ** 2 + more)
    return {
        "stick_deg_per_s": np.round(np.degrees([found.rate, rate]), 3).tolist(),
        "stick_deg_at_0": np.round(np.degrees([found.angle, at_0]), 3).tolist(),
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


def _poses(clip: Clip, ids: list[str], result: calibrate.Fit, first, last, drivers, turning, before, own) -> Poses:
    """Boxes: one measurement for all frames of a still stretch, a lean of a standing one included, as the picture shows it.
    The driver: its two numbers carried through the clip."""
    state, count = result.state, len(clip)
    out = _empty(np.arange(count), clip.t, [*ids, *drivers])
    for s in result.seen:
        if s.box < 0:
            continue
        pos, quat = state.poses(s.picture)[s.box]
        info = calibrate.alone(s, state, result.layout, own) / result.scale**2
        if s.picture:  # of the equal poses of a box, the one it reaches with the smallest turn
            equal = geom.quat_mul(quat, geom.box_turns(state.edges))
            quat = equal[np.argmin(geom.quat_angle(equal, state.standing(s.box)[1]))]
        else:
            info = _on_its_foot(info)
        _write(out, ids[s.box], last if s.picture else first, pos, quat, info)
    for i in drivers:
        _write_turning(out, i, turning, before)
    return out


def _on_its_foot(info: np.ndarray) -> np.ndarray:
    """(6, 6) for a box that stands on the table. Its height is known. Its lean is real, because boxes are not cut exactly
    square, so it is kept apart from the rest: whoever puts the box straight must neither turn nor move it for that. What is
    left for x, y and yaw is their uncertainty with the lean open."""
    out, place, lean = np.zeros((6, 6)), [0, 1, 5], [3, 4]
    spread = np.zeros((6, 6))
    spread[np.ix_([*place, *lean], [*place, *lean])] = np.linalg.inv(info[np.ix_([*place, *lean], [*place, *lean])])
    for part in (place, lean):
        out[np.ix_(part, part)] = np.linalg.inv(spread[np.ix_(part, part)])
    out[2, 2] = 1 / np.linalg.inv(info)[2, 2]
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


def _forget(out: Poses, object_id: str, stretch: tuple[int, int]) -> None:
    here = (out.frames >= stretch[0]) & (out.frames < stretch[1])
    out.pos[object_id][here] = out.quat[object_id][here] = np.nan
    out.info[object_id][here], out.state[object_id][here] = 0, 3


def _write_turning(out: Poses, object_id: str, turning: stick.Turning, before: tuple[int, int]) -> None:
    """Every frame of `out` from the angle and the speed; information only in the frames that told them."""
    out.pos[object_id][:], out.quat[object_id][:] = turning.at(out.t)
    out.state[object_id][:] = 0
    told = (out.frames >= before[0]) & (out.frames < before[1])
    middle = out.t[told].mean()
    spread = np.hypot(turning.sigma[-2] + turning.sigma[-1] * middle, 0.001)  # rad; the bend of the frames themselves
    out.info[object_id][told] = np.diag([1e6, 2.5e5, 1e6, 1e4, 1e4, 1 / spread**2])


def _eye(result: calibrate.Fit) -> dict[str, list[float]]:
    """The camera's numbers, each with its sigma."""
    c, s = result.state.camera, result.sigma()
    unit = {"focal_px": np.exp(c[0]), "height_mm": 1e3 * np.exp(c[5])}
    return {
        "focal_px": np.round(unit["focal_px"] * np.array([1, s[0]]), 1).tolist(),
        "principal_px": np.round([c[1:3], s[1:3]], 1).tolist(),
        "pitch_deg": np.round(np.degrees([c[3], s[3]]), 3).tolist(),
        "roll_deg": np.round(np.degrees([c[4], s[4]]), 3).tolist(),
        "height_mm": np.round(unit["height_mm"] * np.array([1, s[5]]), 2).tolist(),
    }


def _numbers(result: calibrate.Fit, ids: list[str]) -> dict[str, Any]:
    state, sigma, layout = result.state, result.sigma(), result.layout
    outline = np.concatenate([s.found.offset[~s.lines.crease] for s in result.seen if s.box >= 0])
    offsets = np.abs(outline[np.isfinite(outline)])
    focal, height = np.exp(state.camera[[0, 5]])
    distance = np.linalg.norm(np.r_[state.place[:, :2].mean(0), state.edges[2] / 2 - height])
    line = np.diff(state.place[:, :2], axis=0)
    unit = np.sqrt(np.diag(result.covariance))
    mean = np.zeros((2, len(layout)))
    for b in range(len(ids)):
        mean[[0, 1], [layout.place(b).start, layout.place(b).start + 1]] = 1 / len(ids)
    return {
        "residual_median_px": round(float(np.median(offsets)), 3),
        "residual_p95_px": round(float(np.percentile(offsets, 95)), 3),
        "coverage": round(float(np.isfinite(outline).mean()), 3),
        "row_sigma_mm": np.round(1e3 * np.sqrt(np.diag(mean @ result.covariance @ mean.T)), 2).tolist(),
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
        "lean_sigma_deg": 0.5,
    },
    runtime=Runtime(cpu=4, memory_gb=8, timeout_s=600),
)
def place(job: Job) -> None:
    """`clip` and `masks` are the other take; `camera`, `assets` and `poses` are what `register.solve` made of the main one.
    Free are x, y, yaw and a small lean of every box, and the driver's angle and speed. Nothing else, and no frame after
    `still`."""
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
    for reach, lean in (((8, 5, 3), 1e-3), ((2, 1.5), np.radians(job.params["lean_sigma_deg"]))):
        for b, i in enumerate(ids):  # twice, because each box hides a part of its neighbours
            others = [(solids[o], *placed[o]) for o in ids if o != i]
            free, straight = _leaning(guess.pose(b, sizes[b])[0][2], lean)
            results[i] = fit_pose(
                picture, camera, solids[i], *placed[i], others=others, reach=reach, free=free, prior=straight
            )
            placed[i] = results[i].pos, results[i].quat
    _check([(i, r.found.ok[~r.lines.crease]) for i, r in results.items()], PLACED)

    main, drivers = job.load("poses"), masks.ids("driver")
    frames = np.arange(*first)
    out = _empty(frames, clip.t[frames], [*ids, *drivers])
    notes: dict[str, Any] = {}
    stand = {i: _upright(*placed[i], sizes[b]) for b, i in enumerate(ids)}
    for i in ids:
        _write(out, i, first, *placed[i], _on_its_foot(results[i].info))
    for i in drivers:
        form = stick.form_of(mesh.read_obj(assets.meshes / assets.get(i).collision[0].mesh), main, i)
        found = stick.turning(_sights(clip, masks, i, before, 0), camera, known=form)
        _write_turning(out, i, found, before)
        notes |= _motion(found)
    if poor := _beside(picture, camera, assets, out, ids, first[0]):
        raise Refused("no_lock", OFF.format(poor))
    offsets = np.abs(np.concatenate([r.found.offset[r.found.ok & ~r.lines.crease] for r in results.values()]))
    rows = np.array([[*stand[i][0][:2] * 1e3, np.degrees(_yaw(stand[i][1]))] for i in ids])
    job.save("poses", out)
    job.note(
        residual_median_px=round(float(np.median(offsets)), 3),
        residual_p95_px=round(float(np.percentile(offsets, 95)), 3),
        coverage={i: round(r.coverage, 3) for i, r in results.items()},
        lean_deg={i: round(float(np.degrees(geom.quat_angle(placed[i][1], stand[i][1]))), 2) for i in ids},
        place_mm_deg={i: np.round(row, 2).tolist() for i, row in zip(ids, rows)},
        spacing_mm=np.round(np.linalg.norm(np.diff(rows[:, :2], axis=0), axis=1), 2).tolist(),
        still=list(first), driver=list(before), **notes,
    )  # fmt: skip


def _leaning(middle: float, sigma: float) -> tuple[np.ndarray, Callable]:
    """What a box can still do that stands on the table with its middle at that height: x, y, yaw, and lean a little about
    its foot (6, 5); and the pull that keeps it straight within `sigma` rad."""
    free = np.zeros((6, 5))
    free[[0, 1, 5, 3, 4], range(5)] = 1
    free[1, 3], free[0, 4] = -middle, middle

    def straight(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = geom.quat_to_mat(quat)
        axis = R[:, np.argmax(np.abs(R[2]))]
        lean = np.cross([0, 0, 1], axis * np.sign(axis[2]))  # the turn that brought the upright edge there
        info = np.diag([0, 0, 0, 1, 1, 0]) / sigma**2
        return info, -info @ np.r_[0, 0, 0, lean]

    return free, straight


def _upright(pos: np.ndarray, quat: np.ndarray, size: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The same box standing straight on the table, its middle in the same place."""
    R = geom.quat_to_mat(quat)
    up = int(np.argmax(np.abs(R[2])))
    axis = R[:, up] * np.sign(R[2, up])
    lean = np.cross([0, 0, 1], axis)
    angle = np.arcsin(np.clip(np.linalg.norm(lean), 0, 1))
    back = geom.rotvec_to_quat(-lean * angle / max(np.linalg.norm(lean), 1e-12))
    return np.array([*pos[:2], size[up] / 2]), geom.quat_mul(back, quat)


def _yaw(quat: np.ndarray) -> float:
    """Turn about the vertical, of a pose that only turned about it from one of `start.rests`."""
    R = geom.quat_to_mat(quat)
    flat = R[:2, np.argmin(np.abs(R[2]))]
    return float((np.arctan2(flat[1], flat[0]) + np.pi / 4) % (np.pi / 2) - np.pi / 4)
