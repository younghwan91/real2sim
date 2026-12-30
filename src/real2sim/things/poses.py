"""Every thing in every frame that shows it, as an artifact.

From the frames in which a thing lies still it is followed to both sides (`follow.Follower`). A few turning poses in a smear can be mistaken for
others with another side up, and each of them confirms the next; so all that a thing does in the air is laid on its one free way (`ways`), in every
turn that is possible. Then each frame is looked at again with what the frames around it say.
"""

from __future__ import annotations

import itertools
import os
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import POSE_STATES, Assets, Camera, Clip, Masks, Poses
from ..track.chain import certain
from ..track.outline import SIZE, Film, Pose, known
from ..track.rim import look_of
from ..track.shot import Shutter
from .bundle import HALO
from .conditions import refused
from .follow import LEAST, SUNK, SWEEPS, Follower, Place, Track, alike, lying
from .kinds import body_of
from .ways import Family

TRACKED, HIDDEN, OUT, LOST = range(len(POSE_STATES))
THREADS = "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"
SEEN = 0.3  # share of the outline that has to be found for a frame to count as measured


def tracked(
    clip: Clip, masks: Masks, camera: Camera, assets: Assets, still: Poses, shutter: Shutter, folder: Path
) -> tuple[Poses, dict[str, Any]]:
    """Each thing by a process of its own, which share the clip's pictures in `folder`. `still`: the poses in the frames in which everything lies
    still."""
    count, notes = len(clip), {}
    clock = {"exposure_s": shutter.exposure_s, "readout_s": shutter.readout_s}
    out = Poses(np.arange(count), clip.t, metric=camera.metric, **clock)
    things = [a.id for a in assets.items if a.role in ("dynamic", "driver") and a.id in masks.ids()]
    for i in things:
        if body_of(assets, i).kind != "sphere" and (i not in still.pos or not len(Track.of(still, i))):
            raise refused("never_at_rest", f"{i} is seen lying still in no frame, so nobody knows how it is turned")
    pictures = folder / "pictures.npy"
    np.save(pictures, clip.read())
    given = clip, masks, camera, assets, still, shutter, pictures
    workers = min(len(things), _cores())
    os.environ |= dict.fromkeys(THREADS, "1")  # for the processes to come: their matrices are small
    with ProcessPoolExecutor(max(workers, 1), mp_context=get_context("spawn")) as pool:
        for i, (rows, about) in zip(things, pool.map(_one, [given] * len(things), things)):
            write(out, i, rows)
            notes |= {f"{i}_{name}": value for name, value in about.items()}
    for a in assets.items:
        if a.role == "static" and a.id in still.pos:
            track = Track.of(still, a.id)
            write(out, a.id, dict.fromkeys(range(count), (*track.at(0), track.info[0], TRACKED)))
    return out, notes


def _cores() -> int:
    """How many the step was given, which its number of threads tells. A rented container shows all cores of the machine around it."""
    return min(int(os.environ.get(THREADS[0]) or os.cpu_count()), len(os.sched_getaffinity(0)))


def _one(given: tuple, i: str) -> tuple[dict[int, tuple], dict[str, Any]]:
    """{frame: (pos, quat, info, state)} of one thing, and what is worth noting."""
    clip, masks, camera, assets, still, shutter, pictures = given
    pictures = np.load(pictures, mmap_mode="r")
    film = Film(clip, masks, camera, shutter.readout_s, len(clip) - 1, soft=False, pictures=pictures)
    body, before = body_of(assets, i), Track.of(still, i)
    driven = assets.get(i).role == "driver"
    follower = Follower(film, i, body, look_of(assets, i), driven)
    at_rest = {int(f): before.at(k) for k, f in enumerate(before.rows)}
    places, lies = followed(follower, at_rest)
    rows = {int(f): (*before.at(k), before.info[k], TRACKED) for k, f in enumerate(before.rows)}
    for f in set(range(len(clip))) - set(rows):
        place = places.get(f)
        # What is inside the table is not seen: something covers a part of the thing that nobody has told us of, such as a pipe that it comes out of
        if place is None or place.coverage < SEEN or follower.lowest(place.pose) < -SUNK * follower.far:
            rows[f] = None, None, np.zeros((6, 6)), _unseen(follower, f)
            continue
        wide = 2 * float(follower.outline(f).reach.mean())
        info = known(film, place.pose, place.known, size=float(np.hypot(SIZE, 2 * HALO / wide)))
        rows[f] = *place.pose, info, TRACKED
    last = None
    for f in sorted(rows):
        pos, quat, *more = rows[f]
        if pos is not None:
            last = quat if last is None else body.steady(quat, last)
            rows[f] = pos, last, *more
    misfit = round(float(np.median([place.misfit for place in places.values()])), 2) if places else None
    return rows, {"frames": len(places), "edges_off_px2": misfit, "on_the_table": len(lies)}


def _unseen(follower: Follower, f: int) -> int:
    """Why it has no pose in frame f: it went over the border of the picture where it was last seen, or behind something, or it is there and
    could not be measured."""
    film, shown = follower.film, lambda k: follower.film.mask(follower.thing, k).sum() >= LEAST
    if shown(f):
        return LOST
    near = next((k for k in (*range(f, -1, -1), *range(f, film.last + 1)) if shown(k)), None)
    if near is None:
        return LOST
    mask, edge = film.mask(follower.thing, near), 3
    border = mask[:edge].any() or mask[-edge:].any() or mask[:, :edge].any() or mask[:, -edge:].any()
    return OUT if border else HIDDEN


def write(out: Poses, i: str, rows: Mapping[int, tuple]) -> None:
    """`rows`: position, quaternion, information and state by frame; the position is None where nobody knows it."""
    count = len(out.frames)
    out.pos[i], out.quat[i] = np.full((count, 3), np.nan), np.full((count, 4), np.nan)
    out.info[i], out.state[i] = np.zeros((count, 6, 6)), np.full(count, LOST)
    for f, (pos, quat, info, state) in rows.items():
        if pos is not None:
            out.pos[i][f], out.quat[i][f], out.info[i][f] = pos, quat, info
        out.state[i][f] = state


# --- one thing through all frames ------------------------------------------------------------------


def followed(follower: Follower, still: Mapping[int, Pose]) -> tuple[dict[int, Place], set[int]]:
    """A thing in all frames of the film but those of `still`, in which its pose is known; and the frames in which it lies on the table."""
    film, thing = follower.film, follower.thing
    known, found, count = dict(still), {}, film.last + 1
    if not known:
        best = max(range(count), key=lambda f: film.mask(thing, f).sum())
        found[best] = follower.find(best)
        known[best] = found[best].pose
    ends = [-1, *sorted(known), count]
    for before, after in ((a, b) for a, b in itertools.pairwise(ends) if b > a + 1):
        up = follower.along(known, range(before + 1, after)) if before in known else {}
        down = follower.along(known, range(after - 1, before, -1)) if after in known else {}
        for f in up.keys() | down.keys():
            found[f] = min((way[f] for way in (up, down) if f in way), key=lambda place: place.misfit)
    flown = _pushed_along(follower, found) if follower.driven else _through_the_air(follower, found)
    sure = {f: certain(pose) for f, pose in still.items()} | {f: place.belief for f, place in flown.items()}
    found = {f: place for f, place in found.items() if f not in flown}
    for _ in range(SWEEPS):
        found = follower.again(found, sure)
    every, lies = found | flown, set()
    if not follower.driven:
        lies = lying(follower, _track(follower, every, sorted(every))) - set(flown)
        found = follower.again(found, sure, dict.fromkeys(lies, 0.0)) if lies else found
    return found | flown, lies


def _through_the_air(follower: Follower, found: Mapping[int, Place]) -> dict[int, Place]:
    """The poses on its free way in every stretch of frames in which it falls, where that explains them about as well as a pose of its own for
    each frame does."""
    out: dict[int, Place] = {}
    clock = follower.film.clip.t
    for frames in follower.flights({f: place.pose for f, place in found.items()}):
        track = _track(follower, found, frames)
        ways = Family.of("flies", track.at(0), track, 1.0)
        x, covariance, misfit = ways.seen(follower, frames, track.t, ways.through(track))
        while goes_on := [
            f
            for f in (frames[0] - 1, frames[-1] + 1)
            if f in found and ways.places(follower, [f], clock[[f]], x, covariance)[f].misfit < alike(misfit)
        ]:
            frames = sorted([*frames, *goes_on])
            x, covariance, misfit = ways.met(follower, frames, clock[frames], x)
        if misfit < alike(np.mean([found[f].misfit for f in frames])):
            out |= ways.places(follower, frames, clock[frames], x, covariance)
    return out


def _pushed_along(follower: Follower, found: Mapping[int, Place]) -> dict[int, Place]:
    """The poses on the one even way of what something outside moves, where that explains all frames about as well."""
    frames = sorted(found)
    track = _track(follower, found, frames)
    ways = Family.of("pushes", track.at(0), track, 1.0)
    x, covariance, misfit = ways.met(follower, frames, track.t, ways.through(track))
    if misfit > alike(np.mean([place.misfit for place in found.values()])):
        return {}
    return ways.places(follower, frames, track.t, x, covariance)


def _track(follower: Follower, found: Mapping[int, Place], frames: list[int]) -> Track:
    pos, quat = (np.array([found[f].pose[k] for f in frames]).reshape(-1, 3 + k) for k in (0, 1))
    info = np.array([found[f].known for f in frames]).reshape(-1, 6, 6)
    return Track(np.array(frames, int), follower.film.clip.t[frames], pos, quat, info)
