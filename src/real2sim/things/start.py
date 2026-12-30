"""How everything sets out: lying there, sliding, rolling, or through the air, told by the frames before its first touch and by no later one.

The tracked poses say when a thing's free way ends: it comes so near to another one that they may touch, or it leaves its way. The way itself is then
fitted to the frames up to there, in a film that ends with them, because a tracker looks at the frames around each frame.

What comes out are poses again: the way of every thing over the first moments of the simulation, as it would go on if nothing stood in it. An
outline does not show the spin of a ball: one that rolls is taken not to slip, and one that flies not to turn.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from ..contract import Assets, Camera, Clip, Masks, Poses, geom
from ..scene.start import on_table
from ..track.outline import Film, Pose
from ..track.rim import look_of
from .conditions import refused
from .first import far_from_table, reach
from .follow import FEWEST, Follower, Track, alike
from .kinds import body_of
from .touch import TABLE, Gap, Touch
from .ways import Family, Way

AHEAD = 0.25  # s of the free ways that are handed on
OFF_WAY = 5.0  # px at 1280 px width: two frames so far beside its way, and a thing has left it; hops of a real ball are 2 or 3
CLOSE = 0.004  # as a share of the distance to the table: things as near to each other as this may touch
# sigma, as a share of its distance, by which a thing may seem too near or too far beyond what its edges say
AFAR = 0.015
DEEP, FALLS = (
    0.05,
    3,
)  # as a share of the distance, and frames: so deep in the table for so long nothing seems to be that lies on it
SOON = 0.1  # s, after which what was seen last at the end of the table is over it
LEVEL_TOP = 0.999  # cosine: a place that carries something is level when it leans by less, 2.6 degrees
LATE = 3  # frames after the first one in which a thing may still come in
CALM = 1.0  # px at 1280 px width, by which a thing at rest may seem to move in its first frames
WEAK = np.repeat([1.0, 0.1], 3)  # information of 1 m and 3 rad: a direction that nobody has measured
LAID = np.repeat([1e4, 1e4], 3) ** 2  # information of poses that are handed on: they are not to be moved again


class Start:
    """Everything from the clip frame `first` on, at which the simulation begins."""

    def __init__(
        self, clip: Clip, masks: Masks, camera: Camera, assets: Assets, poses: Poses, first: int, folder: Path
    ) -> None:
        self.clip, self.masks, self.camera, self.assets, self.poses, self.first = (
            clip, masks, camera, assets, poses, first,
        )  # fmt: skip
        self.fine, self.far = camera.size[0] / 1280, far_from_table(camera)
        self.close = CLOSE * self.far
        self.touch = Touch(assets, folder)
        roles = {a.id: a.role for a in assets.items if a.id in poses.pos and a.role in ("dynamic", "static", "driver")}
        self.things = [i for i, role in roles.items() if role != "driver"]
        self.drivers = [i for i, role in roles.items() if role == "driver"]
        self.tracks = {i: self._as_known(Track.of(poses, i, first)) for i in roles}
        self.free: dict[str, Way] = {}
        self.unsure: dict[str, np.ndarray] = {}  # (6,) sigmas of the speed and the spin of what moves
        self.carrier: dict[str, str] = {}  # what each thing lies on, slides on or rolls on
        self.looked: dict[str, int] = {}  # the last clip frame that was asked how a thing sets out

    def _as_known(self, track: Track) -> Track:
        """The poses, each as unsure in its distance as `AFAR` says."""
        rays = track.pos - self.camera.T()[:3, 3]
        unsure = np.linalg.inv(track.info + np.diag(WEAK))
        unsure[:, :3, :3] += AFAR**2 * np.einsum("ni,nj->nij", rays, rays)
        return replace(track, info=np.linalg.inv(unsure))

    def set_out(self) -> None:
        """First what lies there, from the lowest up, then what moves, then what comes from outside."""
        for i in self.things:
            self._is_there(i)
            self.stays(i)
        moving = [i for i in self.things if self._moves(i)]
        lying = [i for i in self.things if i not in moving]
        for i in sorted(lying, key=lambda i: self.touch.gap(i, self.tracks[i].at(0), TABLE).wide):
            self._lie(i)
        self._part(lying)
        for i in moving:
            self._go(i)
        for i in self.drivers:
            self._come(i)

    def _is_there(self, i: str) -> None:
        rows = self.tracks[i].rows
        if not len(rows) or self.poses.frames[rows[0]] > self.first + LATE:
            when = f"only from frame {self.poses.frames[rows[0]]} on" if len(rows) else "in no frame"
            raise refused("comes_in_later", f"{i} is seen {when}, and the simulation begins at frame {self.first}")

    def stays(self, i: str) -> None:
        """Refuses what falls off the table: the engine knows no end of it. This looks at all frames, and says nothing else of them."""
        track, frames = self.tracks[i], self.poses.frames
        deep = [k for k in range(len(track)) if self.touch.gap(i, track.at(k), TABLE).wide < -DEEP * self.far]
        if len(deep) >= FALLS:
            raise refused("over_the_edge", f"{i} is below the table from frame {frames[track.rows[deep[0]]]} on")
        if len(track) > 1 and track.rows[-1] < len(frames) - 1:
            ahead = track.pos[-1] + SOON * track.speed()[-1, :3]
            if not geom.over(self.assets.support, ahead[None])[0]:
                raise refused(
                    "over_the_edge", f"{i} goes over the end of the table after frame {frames[track.rows[-1]]}"
                )

    def _moves(self, i: str) -> bool:
        """Whether what is seen of it goes through the picture in its first frames."""
        there = [self._outline(i, self.tracks[i].at(k)) for k in range(min(6, len(self.tracks[i])))]
        ways = [np.abs(outline - there[0]).max() for outline in there[1:]]
        return self.assets.get(i).role != "static" and bool(np.median(ways) > CALM * self.fine)

    def _outline(self, i: str, pose: Pose) -> np.ndarray:
        """px, how far it reaches in every direction of the picture."""
        points, radius = body_of(self.assets, i).hull()
        return reach(points @ geom.quat_to_mat(pose[1]).T + pose[0], radius, self.camera)

    # --- what lies there -----------------------------------------------------------------------------

    def _lie(self, i: str) -> None:
        """On what carries it, exactly: a hair of air would let it fall, and an overlap would push it away."""
        pose = self.tracks[i].at(0)
        self.free[i] = Way("rests", self.tracks[i].t[0], *(self._laid(i, pose) or pose), np.zeros(3), np.zeros(3))

    def _laid(self, i: str, pose: Pose) -> Pose | None:
        """The pose on the level place that carries it; None when there is none."""
        carrier, gap = self._under(i, pose)
        floor = np.array([0, 0, gap.place[2]])
        laid = on_table(self.assets.get(i), self.assets.meshes, pose[0] - floor, pose[1], self.tracks[i].info[0])
        if laid is None:
            return None
        self.carrier[i] = carrier
        return laid[0] + floor, laid[1]

    def _under(self, i: str, pose: Pose) -> tuple[str, Gap]:
        """The nearest of all things that lie below it, up to a slope of 45 degrees, or the table."""
        below = {
            j: self.touch.gap(i, pose, j, (way.pos, way.quat)) for j, way in self.free.items() if way.kind == "rests"
        }
        below = {j: gap for j, gap in below.items() if gap.way[2] < -0.7} | {TABLE: self.touch.gap(i, pose, TABLE)}
        return min(below.items(), key=lambda one: abs(one[1].wide))

    def _part(self, lying: Sequence[str]) -> None:
        """Things that seem to be in each other are moved apart along the level, each as far as its place is unsure."""
        for _ in range(20):
            deepest = 0.0
            for i, j in itertools.combinations(lying, 2):
                one, other = self.free[i], self.free[j]
                gap = self.touch.gap(i, (one.pos, one.quat), j, (other.pos, other.quat))
                if gap.wide >= 0 or abs(gap.way[2]) > 0.9:
                    continue
                deepest, along = min(deepest, gap.wide), gap.way[:2]
                pulls = [self._unsure(k) @ along for k in (i, j)]
                share = -gap.wide / max(along @ (pulls[0] + pulls[1]), 1e-12) * np.linalg.norm(along)
                self.free[i] = replace(one, pos=one.pos - np.r_[pulls[0] * share, 0])
                self.free[j] = replace(other, pos=other.pos + np.r_[pulls[1] * share, 0])
            if deepest > -1e-6:
                return

    def _unsure(self, i: str) -> np.ndarray:
        """(2, 2) m^2: covariance of its place along the level."""
        return np.linalg.inv(self.tracks[i].info[0])[:2, :2]

    # --- what moves ----------------------------------------------------------------------------------

    def _go(self, i: str) -> None:
        """On what seems to carry it; and when it does not keep to that, through the air, if that says more of its way."""
        pose = self.tracks[i].at(0)
        carrier, gap = self._under(i, pose)
        if gap.way[2] > -LEVEL_TOP and abs(gap.wide) < 3 * AFAR * self.far:
            raise refused("on_a_slope", f"{i} begins on a slope of {carrier}")
        laid = self._laid(i, pose)
        tries = [self._along(i, "rolls" if self._can_roll(i) else "slides", laid)] if laid else []
        if not any(whole for *_, whole in tries):
            tries.append(self._along(i, "flies", pose))
        free, ways, x, _ = max(tries, key=lambda one: len(one[0]))
        if len(free) < FEWEST:
            say = f"{i} moves freely in only {len(free)} frames before it may touch something; it takes {FEWEST}"
            raise refused("too_few_frames", say)
        frames = self.poses.frames[free.rows].tolist()
        x, covariance, _ = ways.seen(self._follower(i, frames[-1]), frames, free.t, x)
        self.free[i], self.looked[i] = ways.way(x), frames[-1]
        if self.free[i].kind == "flies":
            self.carrier.pop(i, None)
        sigma = np.zeros(len(ways.open))
        sigma[ways.open] = np.sqrt(np.diag(covariance))
        self.unsure[i] = np.r_[sigma[3:6], sigma[7:10]]

    def _along(self, i: str, kind: str, begin: Pose) -> tuple[Track, Family | None, np.ndarray | None, bool]:
        """The first frames in which it goes a free way of this kind, that way, and whether it only ends where the thing may touch something."""
        free, count = self._before_touch(i, None if kind == "flies" else self.carrier[i]), FEWEST
        if len(free) < FEWEST:
            return free, None, None, True
        ways = Family.of(kind, begin, free, body_of(self.assets, i).size[0] / 2)
        x = ways.through(free[:count])
        while count < len(free) and not self._leaves(i, ways.way(x), free[count : count + 2]):
            count += 1
            x = ways.through(free[:count])
        return free[:count], ways, x, count == len(free)

    def _come(self, i: str) -> None:
        """What something outside moves, on its even way until it may touch something."""
        free = self._before_touch(i, None)
        if len(free) <= FEWEST:
            say = f"{i} is seen in only {len(free)} frames before it may touch something; it takes {FEWEST + 1}"
            raise refused("too_few_frames", say)
        frames, speeds = self.poses.frames[free.rows].tolist(), free.speed()
        follower, ways = self._follower(i, frames[-1]), Family.of("pushes", free.at(0), free, 1.0)
        x, covariance, misfit = ways.met(follower, frames, free.t, ways.through(free))
        alone = float(np.mean([follower.look(f, free.at(k), speeds[k]).misfit for k, f in enumerate(frames)]))
        if misfit > alike(alone):
            say = f"{i} does not go evenly: its edges are {misfit:.2f} px^2 off such a way, and {alone:.2f} off its pose in each frame"
            raise refused("driver_not_steady", say)
        places = ways.places(follower, frames, free.t, x, covariance).values()
        pos, quat = ways.way(x).at(free.t)
        self.tracks[i] = replace(free, pos=pos, quat=quat, info=np.array([place.known for place in places]))

    def _can_roll(self, i: str) -> bool:
        """A ball, or a can that lies and goes across its axis."""
        body, track = body_of(self.assets, i), self.tracks[i]
        way, axis = track.pos[min(5, len(track) - 1)] - track.pos[0], geom.quat_to_mat(track.quat[0])[:, 2]
        across = abs(axis[2]) < 0.2 and abs(axis @ way) < 0.3 * np.linalg.norm(way)
        return body.kind == "sphere" or (body.kind == "cylinder" and across)

    def _before_touch(self, i: str, carrier: str | None) -> Track:
        """The first poses of a thing, until it may touch something new before the shutter has closed."""
        track, others = self.tracks[i], [j for j in (*self.things, *self.drivers) if j not in (i, carrier)]
        over = {} if carrier or i in self.drivers else {TABLE: None}
        after, wide = self._after(track), {}
        for k, row in enumerate(track.rows):
            there = over | {j: pose for j in others if (pose := self._there(j, row))}
            was, wide = wide, {j: self.touch.gap(i, track.at(k), j, pose).wide for j, pose in there.items()}
            closing = {j: max(was.get(j, gap) - gap, 0) / (track.t[k] - track.t[k - 1]) for j, gap in wide.items()}
            if any(gap - closing[j] * after[k] < self.close for j, gap in wide.items()):
                return track[:k]
        return track

    def _after(self, track: Track) -> np.ndarray:
        """(N,) s, how long after its time a frame still sees the thing: until the shutter has closed on the row that shows it."""
        late = (self.camera.project(track.pos)[0][:, 1] / self.camera.size[1] - 0.5) * (self.poses.readout_s or 0.0)
        return np.maximum(late, 0) + (self.poses.exposure_s or 0.0) / 2

    def _there(self, i: str, row: int) -> Pose | None:
        """Where a thing is in this frame: as it was laid until it moves, else as it was measured."""
        way, track = self.free.get(i), self.tracks[i]
        k = int(np.searchsorted(track.rows, row))
        if k < len(track) and track.rows[k] == row:
            return track.at(k)
        return (way.pos, way.quat) if way and way.kind == "rests" else None

    def _leaves(self, i: str, way: Way, some: Track) -> bool:
        """Whether all of these poses are beside its way."""
        ahead = [self._outline(i, pose) for pose in zip(*way.at(some.t))]
        far = [np.abs(there - self._outline(i, some.at(k))).max() for k, there in enumerate(ahead)]
        return min(far) > OFF_WAY * self.fine

    def _follower(self, i: str, last: int) -> Follower:
        """For a thing in a film that ends with the frame `last`: nothing that happens later has a say."""
        film = Film(self.clip, self.masks, self.camera, self.poses.readout_s, last=last, soft=False)
        return Follower(film, i, body_of(self.assets, i), look_of(self.assets, i))


def started(start: Start) -> tuple[Poses, dict[str, Any]]:
    """The ways of all things over the first moments, what is known of the drivers before they touch anything, and notes."""
    poses, count = start.poses, len(start.poses.frames)
    out = replace(poses, pos={}, quat={}, info={}, state={})
    begin = poses.t[poses.frames >= start.first][0]
    first = np.flatnonzero((poses.t >= begin) & (poses.t < begin + AHEAD))
    tables = {i: (first, *way.at(poses.t[first]), np.diag(LAID)) for i, way in start.free.items()}
    tables |= {
        i: (start.tracks[i].rows, *(getattr(start.tracks[i], k) for k in ("pos", "quat", "info")))
        for i in start.drivers
    }
    for i, (rows, pos, quat, info) in tables.items():
        out.pos[i], out.quat[i] = np.full((count, 3), np.nan), np.full((count, 4), np.nan)
        out.info[i], out.state[i] = np.zeros((count, 6, 6)), np.full(count, 3)  # nobody has looked
        out.pos[i][rows], out.quat[i][rows], out.info[i][rows], out.state[i][rows] = pos, quat, info, 0
    notes: dict[str, Any] = {}
    for i, way in start.free.items():
        notes[i] = {"sets_out": way.kind, "on": start.carrier.get(i)}
        if way.kind != "rests":
            sigma = start.unsure[i]
            notes[i] |= {"m_s": np.round([way.vel, sigma[:3]], 3).tolist()}
            notes[i] |= {"rad_s": np.round([way.spin, sigma[3:]], 2).tolist()}
            notes[i] |= {"slows_m_s2": round(float(way.slows), 2), "looked_until_frame": start.looked[i]}
    for i in start.drivers:
        rows = start.tracks[i].rows
        notes[i] = {"free_until_frame": int(poses.frames[rows[-1]]) if len(rows) else None}
    return out, notes
