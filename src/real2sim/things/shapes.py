"""What things are there, how large they are, where they lie, and the camera that sees it: from the frames in which they lie still.

The outlines of the masks tell roughly how everything lies (`first`), the edges in the light then settle camera, sizes and places together
(`bundle`). What came to lie elsewhere by the end is looked for there, now with a known camera and known sizes, and both ends together have the
last word.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Assets, Camera, Masks, Poses, Refused, geom
from ..register.start import Outline
from ..track.outline import SIZE, Film, known
from .bundle import HALO, Fitted, Sighting, fit, misfit
from .conditions import refused
from .first import LOG_FOCAL, LOG_HEIGHT, PITCH, ROLL, Ruler, Scene, Thing, Told, beside, otherwise, scenes, view
from .follow import ANYWHERE, LEAST, WORSE, Follower, Track, alike, lying
from .kinds import KINDS, Body, Given, usual_rounding
from .poses import TRACKED, write
from .table import end, top
from .ways import Family

SIZE_SIGMA = 0.04  # relative, of a size that somebody knows, unless the recipe says how well
USUAL = np.log(0.95), 0.35  # logarithm of a focal length in picture widths, and how far real lenses lie from it
DOWN = 0.65, 0.45  # rad and sigma: people look down on a table by 37 degrees, more or less
LEVEL = np.radians(2.0)  # sigma of the roll: people hold a camera level
LOWEST = np.radians(3.0)  # a camera that looks down by less sees no place on the table
AXIS = 0.01  # of the picture's width: how far the lens looks past the middle of the picture
# px, or this share of its radius in the picture if that is more: a thing whose edges lie further off is not what the recipe says it is. The mask of a
# real ball that touches others is off by 1 px of 35
OFF = 1.0, 0.05
NEAR = 0.013  # as a share of its distance: so near to the table a thing at rest lies on it
GUESSED = 0.15  # sigma of the logarithm of a size above which it is a guess more than a measurement
# px^2: in a frame in which a thing moves its edges have to be as near as this, or about as near as where all lies still; else the frame is left out
CLEAR = 0.3
TELLING = 6  # frames in which a thing moves that have a say in the camera and the sizes
UNSURE = 0.25  # by which share the first camera may put things too near or too far
APART = 0.05, 0.35  # widths of the picture, rad: two frames tell something new when a thing lies so far apart in them
ASKEW = 0.03  # the same while the lens is hardly known: so far from the table a thing on it may seem to lie


def things_of(objects: Sequence[Mapping[str, Any]], masks: Masks, models: Assets | None) -> list[Thing]:
    """What the recipe says of everything that has a mask and may be touched."""
    told = {o["id"]: o for o in objects}
    found = []
    for i in masks.ids("dynamic", "static", "driver"):
        said = told.get(i, {})
        kind = said.get("kind")
        if kind not in KINDS:
            raise refused("no_kind", f"{i}: `kind` is one of {', '.join(KINDS)}, not {kind!r}")
        given = None
        if kind == "mesh":
            if models is None or i not in [a.id for a in models.items]:
                raise Refused("no_model", f"{i} is a `mesh`, and `models` has no shape for it")
            given = Given.of(models, i)
        size, count = said.get("size_m"), len(KINDS[kind].sizes)
        if size is None and given is not None and models.metric:
            size, sigma = [given.longest], max(models.size_sigma, 1e-3)
        else:
            sigma = said.get("size_sigma", SIZE_SIGMA)
        if size is not None and (len(size) != count or min(size) <= 0):
            raise Refused(
                "bad_size", f"{i}: size_m of a {kind} is [{', '.join(KINDS[kind].sizes)}] in metres, not {size}"
            )
        known = size is not None
        if not known and i in masks.ids("driver"):
            raise refused(
                "no_scale", f"{i} comes from outside and lies nowhere, so only its own size tells how far away it is"
            )
        size = np.array(size if known else np.full(count, 0.05), float)
        rounding = float(said.get("rounding_m", usual_rounding(size) if kind == "box" else 0.0))
        body = Body(kind, size, rounding, said.get("wall_m"), given)
        found.append(Thing(i, body, sigma if known else None, said.get("on")))
    if not found:
        raise refused("nothing_there", "no thing that is dynamic, static or a driver has a mask")
    return found


def told_of(size: tuple[int, int], focal_px: Sequence[float], first: Camera | None, known: Mapping[str, Any]) -> Told:
    """What is known of the camera before anything is measured. `first`: a camera from one picture, with its sigmas beside its points."""
    eye = np.array([np.log(size[0]) + USUAL[0], size[0] / 2, size[1] / 2, DOWN[0], 0.0, np.log(0.5)])
    sigma = np.array([USUAL[1], AXIS * size[0], AXIS * size[0], DOWN[1], LEVEL, np.inf])
    if first is not None:
        with np.load(first.points) as beside:
            unsure = beside["sigma"].astype(float)
        up = first.T()[2]
        numbers = [np.log(first.K[0, 0]), np.arcsin(-up[2]), np.arctan2(-up[0], -up[1]), np.log(up[3])]
        for place, number, its in list(zip((LOG_FOCAL, PITCH, ROLL, LOG_HEIGHT), numbers, unsure))[: 3 + first.metric]:
            eye[place], sigma[place] = number, its
    if focal_px:
        eye[LOG_FOCAL], sigma[LOG_FOCAL] = np.log(focal_px[0]), focal_px[1] / focal_px[0]
    if not known:
        return Told(eye, sigma)
    places, size = np.array(known["px"], float), np.atleast_1d(np.array(known["m"], float))
    if (len(places), len(size)) not in ((2, 1), (4, 2)) or size.min() <= 0:
        say = "`known` is two places and how far they are apart, or the four corners of a sheet of paper one after the other and its two sides"
        raise Refused("bad_size", f"{say}, not {len(places)} places and {size.tolist()} m")
    return Told(eye, sigma, Ruler(places, size, known.get("sigma", SIZE_SIGMA)))


def at_least(told: Told, film: Film, things: Sequence[Thing], still: Sequence[tuple[int, int]]) -> Told:
    """With the least pitch at which a camera sees the table as far as this one does: where it ends it still lies below the horizon."""
    frame = max(still, key=lambda some: some[1] - some[0])[0]
    feet = [np.flatnonzero(film.mask(thing.id, frame).any(1)) for thing in things if thing.on is None]
    line = end(film.clip, film.masks, still, min((rows[-1] for rows in feet if len(rows)), default=film.clip.size[1]))
    if line is None:
        return told
    return replace(told, steep=float(np.arctan((told.eye[2] - line[:, 1].min()) / np.exp(told.eye[LOG_FOCAL]))))


class Solver:
    """The things of one film, and what is known of them so far."""

    def __init__(self, film: Film, things: Sequence[Thing], told: Told) -> None:
        self.film, self.things, self.told = film, list(things), told
        self.free = {i for i in film.masks.ids("driver")}  # what is moved from outside lies nowhere

    def lying(self, frame: int, others: Sequence[int] = ()) -> Fitted:
        """Camera, sizes and places from one frame in which everything that it shows lies still. `others`: more such frames. They choose the camera
        where this one leaves several, as two balls side by side do that may be seen from low down or from above."""
        shown = [thing for thing in self.things if self.film.mask(thing.id, frame).sum() >= LEAST]
        if not shown:
            raise refused("nothing_there", f"frame {frame} shows none of {', '.join(t.id for t in self.things)}")
        lies = [thing for thing in shown if thing.id not in self.free]
        if not any(thing.known and thing.on is None for thing in lies) and self.told.ruler is None:
            say = f"no thing that lies on the table in frame {frame} has a size_m, and no length on the table is known"
            raise refused("no_scale", say)
        outlines, size = self._outlines(shown, frame), self.film.clip.size
        likely = [self._settled(lies, one, frame) for one in scenes(lies, outlines, self.told, size)]
        if len(likely) > 1:
            low = max(LOWEST, self.told.steep)
            likely = sorted(likely, key=lambda one: (one[0].eye[PITCH] < low, *self._leaves(one[0], others)))
        fitted, scene = likely[0]
        for thing in lies:
            scene = _rim_wide(thing, self._lies_better(thing, outlines, fitted, scene, frame))
        scene = self._settled(lies, scene, frame)[1]
        for thing in (one for one in shown if one not in lies):  # first as if it lay there, then where it is
            scene = beside(thing, outlines, self.told, size, scene)
            follower = Follower(self.film, thing.id, scene.bodies[thing.id], None)
            scene.poses[thing.id] = follower.near(frame, scene.poses[thing.id], ANYWHERE)[0]
        return self._settled(shown, scene, frame)[0]

    def _leaves(self, fitted: Fitted, others: Sequence[int]) -> tuple[float, float]:
        """What this camera leaves unsaid in all still frames: how few things it finds in them, and px^2 beside their edges."""
        try:
            for frame in others:
                fitted = self.also(fitted, frame)
        except Refused:
            return np.inf, np.inf
        return -len(fitted.sightings), fitted.misfit

    def _lies_better(
        self, thing: Thing, outlines: Mapping[str, Outline], fitted: Fitted, scene: Scene, frame: int
    ) -> Scene:
        """The outline of a mask often fits a thing that stands as well as one that lies: the edges in the light choose."""
        best, least = scene, misfit([s for s in fitted.sightings if s.thing == thing.id])
        still = Told(scene.eye, np.zeros(6))
        for other in otherwise(thing, outlines, self.told, self.film.clip.size, scene):
            alone = [Sighting(thing.id, frame, other.poses[thing.id], other.floor(thing))]
            body = {thing.id: other.bodies[thing.id]}
            made = fit(self.film, [thing], still, scene.eye, body, alone, (5.0, 3.0, 2.5))
            if made.misfit < least / WORSE[0]:
                best, least = other, made.misfit
        return best

    def _settled(self, shown: Sequence[Thing], scene: Scene, frame: int) -> tuple[Fitted, Scene]:
        """Everything fitted to the edges, first to those of the masks."""
        for by, reach in (("mask", (12.0, 8.0, 5.0)), ("both", (5.0, 3.0)), ("both", (2.5, 2.5))):
            sightings = [
                Sighting(t.id, frame, scene.poses[t.id], None if t.id in self.free else scene.floor(t)) for t in shown
            ]
            fitted = fit(self.film, shown, self.told, scene.eye, scene.bodies, sightings, reach, by=by)
            poses = {s.thing: s.pose for s in fitted.sightings}
            scene = replace(scene, eye=fitted.eye, bodies=fitted.bodies, poses=poses)
        return fitted, scene

    def also(self, fitted: Fitted, frame: int) -> Fitted:
        """With what another frame shows, in which everything lies still as well, wherever it has come to lie."""
        self.film.camera = view(fitted.eye, self.film.clip.size, self.film.clip.t)
        sightings, bodies = list(fitted.sightings), dict(fitted.bodies)
        before = {s.thing: s.pose for s in fitted.sightings}
        shown = [thing for thing in self.things if self.film.mask(thing.id, frame).sum() >= LEAST]
        for thing in shown:
            if thing.id not in bodies:
                bodies[thing.id] = thing.body if thing.id in self.free else self._new(thing, fitted, frame)
            body = bodies[thing.id]
            follower = Follower(self.film, thing.id, body, body.look())
            place = follower.look(frame, before[thing.id], np.zeros(6)) if thing.id in before else None
            allowed = _allowed(follower, frame)
            if place is None or place.misfit > allowed / 2:
                place = follower.find(frame)
            if place.misfit < allowed:
                lies = thing.id not in self.free and abs(follower.lowest(place.pose)) < NEAR * follower.far
                sightings.append(Sighting(thing.id, frame, place.pose, 0.0 if lies else None))
        things = [thing for thing in self.things if thing.id in bodies]
        bodies = {thing.id: bodies[thing.id] for thing in things}
        return fit(self.film, things, self.told, fitted.eye, bodies, sightings, (4.0, 2.5, 2.5))

    def moving(self, fitted: Fitted, seen: Poses) -> Fitted:
        """With frames in which things move, at the poses in which they were tracked for the camera and the sizes of `fitted`: what slides
        through the picture on a level table tells the lens, and what turns shows its other sides. A frame in which a thing is too smeared to
        agree with the others has no say."""
        self.film.camera = view(fitted.eye, self.film.clip.size, self.film.clip.t)
        still, tracks = fitted.sightings, {thing.id: Track.of(seen, thing.id) for thing in self.things}
        more = [
            fall for thing in self.things for fall in self._falls(fitted.bodies[thing.id], thing.id, tracks[thing.id])
        ]
        falling = {(fall.thing, f) for fall in more for f in (fall.frame, *fall.falls)}
        more += [
            s for t in self.things for s in self._telling(t, fitted, tracks[t.id]) if (t.id, s.frame) not in falling
        ]
        clear = max(CLEAR, alike(float(np.median([misfit([s]) for s in still]))))
        while True:
            made = fit(
                self.film, self.things, self.told, fitted.eye, fitted.bodies, [*still, *more], (6.0, 4.0, 2.5, 2.5)
            )
            off = [misfit([now]) for now in made.sightings[len(still) :]]
            if max(off, default=0.0) < clear:
                return made
            more.pop(int(np.argmax(off)))  # the worst alone: it pulls the others away as well

    def _falls(self, body: Body, thing: str, track: Track) -> list[Sighting]:
        """Every stretch of frames through which it falls, from the way that comes nearest to its poses."""
        if thing in self.free:
            return []
        found, places = [], {int(f): track.at(k) for k, f in enumerate(track.rows)}
        for frames in Follower(self.film, thing, body, None).flights(places, UNSURE):
            some = track[slice(*np.searchsorted(track.rows, [frames[0], frames[-1] + 1]))]
            ways = Family.of("flies", some.at(0), some, 1.0)
            way = ways.way(ways.through(some))
            found.append(
                Sighting(thing, frames[0], (way.pos, way.quat), None, np.r_[way.vel, way.spin], tuple(frames[1:]))
            )
        return found

    def _telling(self, thing: Thing, fitted: Fitted, track: Track) -> list[Sighting]:
        """The frames in which it is seen at places and in turns that lie furthest apart, up to `TELLING`."""
        body = fitted.bodies[thing.id]
        touches = thing.on is None and thing.id not in self.free
        lies = lying(Follower(self.film, thing.id, body, None), track, ASKEW) if touches else set()
        place = self.film.camera.project(track.pos)[0] / self.film.clip.size[0] / APART[0]
        turned = lambda k: np.array([np.linalg.norm(body.shown(track.quat[k]) @ turn) for turn in geom.quat_to_rotvec(
            geom.quat_mul(track.quat, geom.quat_conj(track.quat[k])))]) / APART[1]  # fmt: skip
        far = lambda k: np.hypot(np.linalg.norm(place - place[k], axis=1), turned(k))
        before = [
            k for k, f in enumerate(track.rows) if any(s.thing == thing.id and s.frame == f for s in fitted.sightings)
        ]
        away = np.min([np.full(len(track), np.inf), *(far(k) for k in before)], 0)
        chosen, speed = [], track.speed()
        while len(chosen) < TELLING and len(track) and away.max() > 1:
            chosen.append(int(np.argmax(away)))
            away = np.minimum(away, far(chosen[-1]))
        return [
            Sighting(thing.id, int(track.rows[k]), track.at(k), 0.0 if track.rows[k] in lies else None, speed[k])
            for k in chosen
        ]

    def _new(self, thing: Thing, fitted: Fitted, frame: int) -> Body:
        """The sizes of a thing that no earlier frame has shown."""
        poses = {s.thing: s.pose for s in fitted.sightings}
        placed, outlines = Scene(fitted.eye, fitted.bodies, poses, {}), self._outlines([thing], frame)
        return beside(replace(thing, on=None), outlines, self.told, self.film.clip.size, placed).bodies[thing.id]

    def _outlines(self, shown: Sequence[Thing], frame: int) -> dict[str, Outline]:
        """Of the masks."""
        return {thing.id: Follower(self.film, thing.id, thing.body, None).outline(frame) for thing in shown}


def _allowed(follower: Follower, frame: int) -> float:
    """px^2, mean over its outline, by which the edges of a thing may be off in this frame."""
    least, share = OFF
    return max(least, share * float(follower.outline(frame).reach.mean())) ** 2


def _rim_wide(thing: Thing, scene: Scene) -> Scene:
    """The same outline with the wider end of a cup for its rim, when nobody has said how large it is: an outline does not show which end is open."""
    body, (pos, quat) = scene.bodies[thing.id], scene.poses[thing.id]
    if body.kind != "cup" or thing.known or body.size[0] >= body.size[1]:
        return scene
    over = geom.rotvec_to_quat([np.pi, 0, 0])
    way = replace(scene.ways[thing.id], rest=geom.quat_mul(scene.ways[thing.id].rest, over))
    return replace(
        scene,
        bodies=scene.bodies | {thing.id: replace(body, size=body.size[[1, 0, 2]])},
        poses=scene.poses | {thing.id: (pos, geom.quat_mul(quat, over))},
        ways=scene.ways | {thing.id: way},
    )


def solve(
    film: Film, things: Sequence[Thing], told: Told, still: Sequence[tuple[int, int]], seen: Poses | None
) -> Fitted:
    """`still`: frames, [first, stop), in which everything lies still, before and after the event, or only one of the two. `seen`: the poses in all
    frames, tracked with what this gives without them."""
    moments = [(first + stop - 1) // 2 for first, stop in still]
    solver = Solver(film, things, at_least(told, film, things, still))
    known = [sum(film.mask(t.id, f).sum() >= LEAST and t.known for t in things) for f in moments]
    first = moments[int(np.argmax(known))]
    fitted = solver.lying(first, [frame for frame in moments if frame != first])
    for frame in moments:
        if frame != first:
            fitted = solver.also(fitted, frame)
    lost = [thing for thing in things if thing.id not in fitted.bodies]
    if unknown := [thing.id for thing in lost if not (thing.known and thing.body.kind == "sphere")]:
        say = f"{', '.join(unknown)} cannot be seen in any frame in which everything lies still. A ball need not, when somebody says how large it is"
        raise refused("never_at_rest", say)
    if lost:
        bodies = fitted.bodies | {thing.id: thing.body for thing in lost}
        fitted = fit(film, things, told, fitted.eye, bodies, fitted.sightings, (2.5,))
    if seen is not None:
        fitted = solver.moving(fitted, seen)
    if fitted.eye[PITCH] < LOWEST:
        raise refused("no_start", "the camera seems to look at the edge of the table, or up")
    allowed = lambda s: _allowed(Follower(film, s.thing, fitted.bodies[s.thing], None), s.frame)
    off = {f"{s.thing}, frame {s.frame}": round(misfit([s]), 2) for s in fitted.sightings if misfit([s]) > allowed(s)}
    if off:
        raise refused("outline_off", f"px^2 between the edges of a thing and of the shape it is said to have: {off}")
    return fitted


def written(
    film: Film, things: Sequence[Thing], fitted: Fitted, windows: Sequence[tuple[int, int]], surfaces: Mapping[str, str], folder: Path
) -> tuple[Camera, Assets, Poses, dict[str, Any]]:  # fmt: skip
    """The artifacts, and what is worth noting. What was seen in one frame of a window, [first, stop), holds for all of it."""
    clip, (scale, unsure) = film.clip, _sigmas(things, fitted)
    left = round(float(np.sqrt(fitted.misfit)), 3)
    camera = view(fitted.eye, clip.size, clip.t)
    camera = replace(camera, metric=True, scale_anchor="known_size", scale_sigma=scale, residual_px=left)
    film.camera = camera
    poses = Poses(np.arange(len(clip)), clip.t, metric=True, readout_s=film.readout_s)
    items = []
    for thing in things:
        i, body = thing.id, fitted.bodies[thing.id]
        role = next(o.role for o in film.masks.objects if o.id == i)
        asset, middle = body.asset(i, role, surfaces.get(i, ""), folder)
        items.append(replace(asset, method=f"a {body.kind} fitted to its outline"))
        rows: dict[int, tuple] = {}
        for s, w in ((s, w) for s in fitted.sightings for w in windows if s.thing == i and w[0] <= s.frame < w[1]):
            pose = s.pose[0] + geom.quat_to_mat(s.pose[1]) @ middle, s.pose[1]
            wide = 2 * float(Follower(film, i, body, None).outline(s.frame).reach.mean())
            info = known(film, pose, s.info + s.touch, size=float(np.hypot(SIZE, 2 * HALO / wide)))
            rows |= dict.fromkeys([s.frame] if role == "driver" else range(*w), (*pose, info, TRACKED))
        write(poses, i, rows)
    largest = float(max(sigma.max() for sigma in unsure.values()))
    lying = np.array([s.pose[0] for s in fitted.sightings if s.floor is not None]).reshape(-1, 3)
    support = top(clip, film.masks, camera, windows, lying)
    assets = Assets(items, folder, metric=True, size_sigma=round(largest, 4), support=support)
    return camera, assets, poses, _notes(fitted, camera, unsure) | {"end_of_the_table": bool(support)}


def _sigmas(things: Sequence[Thing], fitted: Fitted) -> tuple[float, dict[str, np.ndarray]]:
    """Of the logarithms of the scale of everything, which is known as well as the best known size, and of the sizes of each thing beside the
    others: at best 0.2 %."""
    spread = {t.id: np.diag(fitted.covariance)[fitted.sizes(t.id)] for t in things}
    scale = min(float(one.min()) for one in spread.values())
    return float(np.sqrt(scale)), {i: np.sqrt(np.maximum(one - scale, 0.002**2)) for i, one in spread.items()}


def _notes(fitted: Fitted, camera: Camera, unsure: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Every number with its sigma, and the sizes that are guesses."""
    notes: dict[str, Any] = {}
    for i, body in fitted.bodies.items():
        notes[f"{i}_size_m"] = [[round(float(x), 5), round(float(x * u), 5)] for x, u in zip(body.size, unsure[i])]
        if guessed := [name for name, u in zip(KINDS[body.kind].sizes, unsure[i]) if u > GUESSED]:
            notes[f"{i}_guessed"] = guessed
    spread, up = np.sqrt(np.diag(fitted.covariance)), camera.T()[2]
    return notes | {
        "focal_px": np.round([camera.K[0, 0], camera.K[0, 0] * spread[LOG_FOCAL]], 1).tolist(),
        "pitch_deg": np.round(np.degrees([np.arcsin(-up[2]), spread[PITCH]]), 2).tolist(),
        "roll_deg": np.round(np.degrees([np.arctan2(-up[0], -up[1]), spread[ROLL]]), 2).tolist(),
        "height_m": np.round([up[3], up[3] * spread[LOG_HEIGHT]], 4).tolist(),
        "scale_sigma": round(camera.scale_sigma, 4),
        "edges_off_px2": {f"{s.thing}, frame {s.frame}": round(misfit([s]), 2) for s in fitted.sightings},
    }
