"""From a clip to a series of poses.

The still pictures before and after the motion give the standing and the resting poses. From both the bodies are followed
into the motion, and every body takes the way that fits better. Then come sweeps over all frames, coarse pictures first:
every frame learns from its neighbours how fast things are, and tries where they would put the bodies. Exposure and readout
have to be known: they decide where in its smear a body was, and how far it leans.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import numpy as np

from ..contract import Assets, Camera, Clip, Masks, Poses, Refused, geom
from ..register.start import lying, outline
from . import film
from .chain import Belief, Motion, Pose, certain
from .driver import turned
from .series import (
    AGREE,
    CLOSE,
    Crew,
    Found,
    Rest,
    Scene,
    Start,
    Track,
    compete,
    fit,
    follow,
    inside,
    join,
    moves,
    plates,
    sweep,
)
from .shot import Shutter

SIZE = 0.0035  # relative error of a body's size and of the paint on it: moves it along the ray, whatever the frame
STILL = (
    ((1.0, 4, 4), (0.0, 3, 6)),
    ((2.0, -1, 8), (0.0, 3, 8)),
)  # steps from the start as it is, and by the masks first
MOST = 16  # still frames that are averaged
LEAST = 3e-4  # share of the picture that a mask covers when its outline tells how a body lies
WIDER = 1.6  # so much larger than their lines say are the errors of moving bodies, on two clips with known truth


def scene_of(clip: Clip, masks: Masks, camera: Camera, assets: Assets) -> Scene:
    """The bodies are the dynamic boxes; everything is cropped to where their masks ever are."""
    if clip.static_camera is False or np.asarray(camera.T_world_cam).ndim != 2:
        raise Refused("moving_camera", "one still camera is needed")
    if tuple(masks.size) != tuple(clip.size) or tuple(camera.size) != tuple(clip.size):
        raise Refused("sizes_differ", f"clip {clip.size}, masks {masks.size} and camera {camera.size} need one grid")
    if len(masks.frames) != len(clip) or np.any(masks.frames != np.arange(len(clip))):
        raise Refused("masks_missing", "a mask is needed for every frame")
    forms = {i: film.form_of(assets.get(i)) for i in masks.ids("dynamic")}
    odd = [i for i, form in forms.items() if form is None]
    if odd or not forms:
        raise Refused("not_a_box", f"only bodies that are one box can be followed: {odd or 'there is no dynamic body'}")
    bits = {i: masks.bits[i] for i in masks.ids()}
    ever = np.bitwise_or.reduce([np.bitwise_or.reduce(bits[i], 0) for i in forms])
    ever = np.unpackbits(ever, axis=-1, count=clip.size[0]).astype(bool)
    rows, columns = np.flatnonzero(ever.any(1)), np.flatnonzero(ever.any(0))
    if not len(rows):
        raise Refused("object_not_seen", "the masks of all bodies are empty")
    edge = 48
    y0, x0 = max(0, rows[0] - edge) // 8 * 8, max(0, columns[0] - edge) // 8 * 8
    y1, x1 = min(clip.size[1], rows[-1] + edge), min(clip.size[0], columns[-1] + edge)
    whole = clip.read()
    frames = np.array(whole[:, y0:y1, x0:x1])
    scene = Scene(frames, None, (int(y0), int(x0)), camera, forms, float(np.median(np.diff(clip.t))), bits,
                  tuple(i for i in bits if i not in forms), whole)  # fmt: skip
    scene.plates = plates(frames, lambda f: np.any([scene.mask(i, f) for i in forms], 0))
    scene.free = scene.uncovered()
    return scene


def stretch(start: Poses, ids: list[str], count: int, *, from_end: bool = False) -> tuple[int, int] | None:
    """The frames at the beginning (or end) of the clip for which `start` gives one and the same pose of every body."""
    order = range(count - 1, -1, -1) if from_end else range(count)
    row = {int(f): k for k, f in enumerate(start.frames)}
    known = [i for i in ids if order[0] in row and np.isfinite(start.pos[i][row[order[0]], 0])]
    if not known:
        return None
    last = order[0]
    for f in order:
        if f not in row:
            break
        a, b = row[order[0]], row[f]
        off = max(np.linalg.norm(start.pos[i][a] - start.pos[i][b]) + 0.05 * geom.quat_angle(start.quat[i][a], start.quat[i][b])
                  for i in known)  # fmt: skip
        if not off < 2e-4:
            break
        last = f
    return (min(order[0], last), max(order[0], last))


def quiet_end(crew: Crew, ids: list[str], first: tuple[int, int]) -> tuple[int, int] | None:
    """The frames at the end of the clip in which no body moves any more; None when there are fewer than ten."""
    count = len(crew.scene.frames)
    seen = [i for i in ids if crew.scene.mask(i, count - 1).any()]
    over = np.arange(count - 6, count)
    stops = crew.map(moves, [(i, over, range(count - 7, first[1], -1)) for i in seen])
    begin = max(stops, default=first[1]) + 1
    return (begin, count - 1) if count - begin >= 10 else None


def still(crew: Crew, start: Start, frames: tuple[int, int], shutter: Shutter) -> Found:
    """The best fit to the mean of the still `frames`."""
    pick = np.unique(np.linspace(*frames, MOST).round().astype(int))
    middle = int(pick[len(pick) // 2])
    return compete(crew, {middle: [replace(start, steps=steps) for steps in STILL]}, shutter, 1, over=pick)[middle]


def outlined(scene: Scene, i: str, f: int) -> list[Pose]:
    """The poses that the outline of a body's mask allows in frame `f`; none when too little of it is seen."""
    width, height = scene.camera.size
    shown = {j: np.unpackbits(bits[f], axis=-1, count=width).astype(bool) for j, bits in scene.bits.items()}
    if shown[i].sum() < LEAST * width * height:
        return []
    seen = outline(shown[i], np.any([mask for j, mask in shown.items() if j != i], 0))
    K, form = scene.camera.K, scene.forms[i]
    return [(pos, quat) for pos, quat, _ in lying(seen, form.size, K[0, 0], K[:2, 2], scene.camera.T(0), keep=8)]


def laid(crew: Crew, told: dict[str, Pose], frames: tuple[int, int], shutter: Shutter) -> Found | None:
    """Where the bodies rest in `frames`, None when none is seen. The outline of one that nobody `told` about can be read in several
    ways, and the picture says which is right."""
    scene, pick = crew.scene, np.unique(np.linspace(*frames, 4).round().astype(int))
    tries = [(i, pose) for i in scene.forms if i not in told for pose in outlined(scene, i, int(pick[-1]))]
    starts = [replace(_start(told | {i: pose}, 2.0), steps=STILL[1]) for i, pose in tries]
    found: dict[str, list[Found]] = {}
    for (i, _), one in zip(tries, crew.map(fit, [(int(pick[-1]), start, shutter, 1, pick) for start in starts])):
        found.setdefault(i, []).append(one)
    best = {i: min(some, key=lambda one: one.value.get(i, np.inf)).look[i].pose for i, some in found.items()}
    lies = told | {i: pose for i, pose in best.items() if inside(scene, i, pose)}
    return still(crew, _start(lies), frames, shutter) if lies else None


def solve(clip: Clip, masks: Masks, camera: Camera, assets: Assets, start: Poses, shutter: Shutter, *,
          still: tuple[int, int] | None = None, resting: tuple[int, int] | None = None, driver: tuple[int, int] | None = None,
          workers: int = 2) -> tuple[Poses, dict[str, Any]]:  # fmt: skip
    """The poses of all boxes and drivers in every frame, and numbers worth keeping. `still`, `resting`: first and last
    frame before anything moves and after everything rests; `driver`: of its constant motion, before it touches anything."""
    clock = time.perf_counter()
    scene = scene_of(clip, masks, camera, assets)
    ids, count = list(scene.forms), len(clip)
    first = still or stretch(start, ids, count)
    last = resting or stretch(start, ids, count, from_end=True)
    if first is None or first[0] != 0 or not _pick(start, ids, 0):
        raise Refused("no_start", "the start poses must begin with the first frame")
    if last and last[0] <= first[1]:
        last = None
    print(f"scene {time.perf_counter() - clock:.1f} s, still {first}, rest {last}", flush=True)
    crew = Crew(scene, workers)
    try:
        track, found = _solve(crew, start, first, last, shutter)
        out, notes = _poses(clip, camera, scene, track, found, shutter), {}
        for i in masks.ids("driver"):
            notes |= _drive(crew, clip, assets, start, i, out, driver or first)
    finally:
        crew.close()
    return out, notes


def _drive(crew: Crew, clip: Clip, assets: Assets, start: Poses, i: str, out: Poses, before: tuple[int, int]) -> dict:
    """Write the rows of the driver `i` into `out`; what is worth noting about its motion."""
    bodies = Poses(out.frames, out.t, *(dict(getattr(out, k)) for k in ("pos", "quat", "info", "state")), out.metric)
    done = turned(crew, clip, assets, start, i, bodies, before, out.readout_s)
    if done is None:
        raise Refused("driver_not_found", f"{i} does not turn about an upright axis in the start poses")
    out.pos[i], out.quat[i], out.info[i], out.state[i] = done.pos, done.quat, done.info, done.state
    off = np.degrees(done.late(np.asarray(clip.t)))
    after = off[before[1] + 1 :]
    after = np.abs(after[np.isfinite(after)])
    return {
        f"{i}_deg_at_0": np.round(np.degrees([done.constant[0], done.sigma[0]]), 3).tolist(),
        f"{i}_deg_per_s": np.round(np.degrees([done.constant[1], done.sigma[1]]), 3).tolist(),
        f"{i}_later_off_deg": np.round([np.median(after), after.max()], 3).tolist() if len(after) else None,
        f"{i}_scatter_deg": round(float(np.nanstd(off[before[0] : before[1] + 1])), 3),
        f"{i}_frames": int((done.state == 0).sum()),
    }


def coarsest(scene: Scene, poses: dict[str, Pose]) -> int:
    """How many times larger the pixels may be while the thinnest side of every body is still about ten of them wide."""
    eye = scene.camera.T(0)[:3, 3]
    thin = min(scene.forms[i].size.min() / np.linalg.norm(pose[0] - eye) for i, pose in poses.items())
    thin *= scene.camera.K[0, 0]
    return 4 if thin > 36 else 2 if thin > 18 else 1


def _start(poses: dict[str, Pose], wide: float = 1.0) -> Start:
    """The bodies lie still, and the start is right within `wide` times two millimetres and two degrees."""
    info = np.diag(1 / np.repeat([0.002 * wide, 0.035 * wide, 1e-4, 1e-3], 3) ** 2)
    beliefs = {i: Belief(pose, Motion(), info) for i, pose in poses.items()}
    return Start(poses, {i: Motion() for i in poses}, beliefs, resting=True)


def _pick(start: Poses, ids: list[str], frame: int) -> dict[str, Pose]:
    """The poses that `start` has for a frame; none when it does not know the frame."""
    return {i: (start.pos[i][k], start.quat[i][k]) for k in np.flatnonzero(start.frames == frame)[:1] for i in ids
            if np.isfinite(start.pos[i][k, 0])}  # fmt: skip


def _solve(crew: Crew, start: Poses, first, last, shutter: Shutter):
    scene, ids, count = crew.scene, list(crew.scene.forms), len(crew.scene.frames)
    clock = time.perf_counter()

    def say(what: str, found: dict[int, Found] | None = None) -> None:
        cost = f", score {sum(x.score for x in found.values()):.0f}" if found else ""
        print(f"{time.perf_counter() - clock:6.1f} s  {what}{cost}", flush=True)

    stand = still(crew, _start(_pick(start, ids, first[0])), first, shutter)
    told = _pick(start, ids, last[1]) if last else {}
    last = last or quiet_end(crew, list(stand.look), first)
    lie = laid(crew, told, last, shutter) if last else None
    say(f"standing {_short(stand)}" + (f", resting {_short(lie)}" if lie else ""))

    coarse = coarsest(scene, {i: one.pose for i, one in stand.look.items()})

    def way(step: int, rest: Rest) -> tuple[Track, dict[int, dict[str, float]]]:
        """Follow the bodies from one end."""
        track = Track.empty(ids, count)
        for f in range(count):
            track.put(f, {i: certain(pose) for i, pose in rest.known(f).items()})
        return track, follow(crew, track, moving(rest)[::step], rest, shutter, coarse)

    def moving(rest: Rest) -> range:
        return range(min(rest.first.values()), min(max(rest.last.values()), last[0] - 1 if last else count - 1) + 1)

    rest = _rest(crew, stand, lie, first, last)
    with ThreadPoolExecutor(2) as pool:
        both = tuple(pool.map(lambda step: way(step, rest), (1, -1) if lie else (1,)))
    say(f"moving from {rest.first} to {rest.last}")
    cost = dict(zip((1, -1), (one[1] for one in both)))
    track = join(scene, both[0][0], both[1][0], cost, moving(rest)) if lie else both[0][0]
    for f in range(count):  # what rests is known, also where only the way there was followed
        track.put(f, track.at(f) | {i: certain(pose) for i, pose in rest.known(f).items()})
    fits = [v for one in cost.values() for some in one.values() for v in some.values()]
    say(f"followed, misfit {np.mean(fits) if fits else 0:.2f}")

    found: dict[int, Found] = {}
    for by, tries in [(coarse, True)] * 3 + [(max(coarse // 2, 1), False)] * 2:
        found = sweep(crew, track, moving(rest), rest, shutter, by, tries)
        say(f"sweep at 1/{by}", found)
    slow = [f for f in found if max(found[f].smear.values(), default=0) < 3]
    found |= sweep(crew, track, slow, rest, shutter, 1, False, CLOSE)
    say("last look", {f: found[f] for f in slow})
    return track, _held(found, rest, stand, lie, count)


def _rest(crew: Crew, stand: Found, lie: Found | None, first, last) -> Rest:
    """When every body leaves its standing pose and when it has reached the resting one."""
    count = len(crew.scene.frames)
    jobs = [(i, np.linspace(*first, 8).astype(int), range(first[1] + 1, count)) for i in stand.look]
    if lie:
        jobs += [(i, np.linspace(*last, 8).astype(int), range(last[0] - 1, -1, -1)) for i in lie.look]
    frames, n = crew.map(moves, jobs), len(stand.look)
    poses = [{i: x.pose for i, x in one.look.items()} if one else {} for one in (stand, lie)]
    leaves = {
        i: max(f, first[1] + 1) for i, f in zip(stand.look, frames)
    }  # in the still frames it is where it was found
    arrives = {i: min(f, last[0] - 1) for i, f in zip(lie.look, frames[n:])} if lie else {}
    return Rest(*poses, leaves, dict.fromkeys(stand.look, count) | arrives)


def _held(
    found: dict[int, Found], rest: Rest, stand: Found, lie: Found | None, count: int
) -> dict[int, dict[str, tuple]]:
    """(info, share seen) of every body in every frame: a body at rest was measured in the mean of the still frames. A body
    that is drawn beside its mask was not seen."""

    def taken(one: Found, i: str) -> tuple[np.ndarray, float]:
        return one.info[i], one.seen[i] if one.agree.get(i, 1) > AGREE else 0.0

    out = {}
    for f in range(count):
        moving = {i: taken(found[f], i) for i in found[f].info} if f in found else {}
        out[f] = {i: (info / WIDER**2, seen) for i, (info, seen) in moving.items()}
        out[f] |= {i: taken(stand if f < rest.first[i] else lie, i) for i in rest.known(f)}
    return out


def _short(found: Found) -> str:
    return " ".join(f"{i} {v:.2f}" for i, v in found.misfit.items())


def _poses(
    clip: Clip, camera: Camera, scene: Scene, track: Track, found: dict[int, dict[str, tuple]], shutter: Shutter
) -> Poses:
    ids, count = list(scene.forms), len(clip)
    rows = {i: track.rows(i) for i in ids}
    pos, quat = {i: rows[i][0] for i in ids}, {i: rows[i][1] for i in ids}
    info = {i: np.zeros((count, 6, 6)) for i in ids}
    state = {i: np.full(count, 3) for i in ids}
    for i in ids:
        last, gone = None, scene.gone(i)  # the frame in which it was last seen
        for f in range(count):
            if np.isfinite(pos[i][f, 0]) and i in found[f] and found[f][i][1] > 0.05:
                info[i][f], state[i][f] = _spread(camera, pos[i][f], found[f][i][0]), 0
                if last is not None and quat[i][f] @ quat[i][last] < 0:
                    quat[i][f] *= -1
                last = f
                continue
            left = f >= gone or (last is not None and not inside(scene, i, (pos[i][last], quat[i][last]), 0.6))
            state[i][f] = 2 if left else 1 if np.isfinite(pos[i][f, 0]) else 3
            pos[i][f], quat[i][f] = np.nan, np.nan
    return Poses(np.arange(count), clip.t, pos, quat, info, state, metric=camera.metric, exposure_s=shutter.exposure_s,
                 readout_s=shutter.readout_s)  # fmt: skip


def _spread(camera: Camera, pos: np.ndarray, info: np.ndarray) -> np.ndarray:
    """Less information along the ray: a body that is a little larger or smaller than its asset looks nearer or farther."""
    away = np.zeros(6)
    away[:3] = SIZE * (pos - camera.T(0)[:3, 3])
    pull = info @ away
    out = info - np.outer(pull, pull) / (1 + away @ pull)
    return 0.5 * (out + out.T)
