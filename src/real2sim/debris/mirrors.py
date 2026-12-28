"""The door mirrors of a car that stops: they fold ahead about their hinges, knock against the car, and may lose cap and glass. For the eye alone.

Each mirror is a run of its own in MuJoCo. Its foot goes as the car carries it. The housing turns on a hinge that rubs; cap and glass sit on it by four clips
each, springs that let go where they are pulled too hard. What they knock against is the car's own surface as the big run has bent it, the ground, and what the
car runs into.

Left out: they do not act back on the door. All that folds weighs 1 kg, so while the car stops it pulls at the door with some 0.3 kN, and with a few kN for
a millisecond when it knocks against it, against some 500 kN that stop the car. How much it was stands in the notes, `pushes_kn`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import sparse
from scipy.interpolate import UnivariateSpline
from scipy.spatial import cKDTree

from ..car.look import Worn
from ..contract import Course, Obstacle, Refused, Rollout, Skin, geom
from ..contract.crash import STEP as TENTH
from .numbers import Mirror

PARTS = ("housing", "glass", "cap")
STEP = 5e-5  # s
HEAVY = 1e6  # kg and kg m2 of a foot, so that nothing moves it off its way
REACH, ASIDE, GRAIN = (
    0.04,
    0.03,
    0.015,
)  # m: how deep and how far beside its places the car's surface pushes, and between these
CLEAR = 0.010  # m before the car: what of a mirror is nearer from the start belongs to its foot
# m: what a mirror can meet of the car lies so near to its hinge, and so high above the ground
AROUND, ABOVE = 1.5, 0.45
POINTS = 48  # places of a piece that may knock against something
AIR, SLIPS = 1.2, 0.05  # kg/m3; m/s from which on something that rubs slips
MOVED = 2.0  # degrees
ROUNDED, FOOT = (
    TENTH / np.sqrt(12),
    0.05,
)  # m: how far a row of the course is off by its rounding; and half the breadth of a foot
STICKS = 'solreffriction="0.0001 1" solimpfriction="0.9999 0.9999 0.001 0.5 2"'  # else a load below the hinge's friction makes it creep


@dataclass(frozen=True)
class Lump:
    kg: float
    middle: np.ndarray  # (3,) m, own frame of the car at rest, as all that follows
    inertia: np.ndarray  # (3, 3) kg m2 about the middle
    x: np.ndarray  # (V, 3) corners
    faces: np.ndarray  # (T, 3)


def folded(skin: Skin, course: Course, obstacle: Obstacle, n: Mirror) -> tuple[Rollout, dict]:
    """How housing, glass and cap of every mirror go, at the times of the course and in its world, where `obstacle` stands. The frame of a body is that
    of the skin at rest. And per mirror what became of it."""
    if not skin.source.get("hinges"):
        raise Refused("no_mirrors", "the skin says of no mirror where its hinge is")
    worn, side = Worn(skin, course), _Side(skin, course, obstacle)
    pos, quat, notes = {}, {}, {}
    for mirror, hinge in skin.source["hinges"].items():
        its, notes[mirror] = _Run(worn, side, mirror, hinge, n).run()
        for part, (places, turns) in its.items():
            pos[f"{mirror}_{part}"], quat[f"{mirror}_{part}"] = places, turns
    made = Rollout(
        t=course.t,
        pos=pos,
        quat=quat,
        overlap=np.zeros(len(course.t)),
        engine=f"mujoco@{mujoco.__version__}",
        settings=n.plain(),
    )
    return made, notes


def weights(skin: Skin, mirror: str, n: Mirror) -> dict[str, Lump]:
    shapes = {part: _shape(skin, f"{mirror}_{part}") for part in PARTS}
    kg = {part: each * _areas(*shapes[part]).sum() for part, each in (("cap", n.cap_kg_m2), ("glass", n.glass_kg_m2))}
    kg["housing"] = (n.kg - sum(kg.values())) * (1 - n.foot)
    return {part: _lump(kg[part], *shapes[part]) for part in PARTS}


class _Run:
    """One mirror. Every body's frame lies in the hinge and stands like the car's own frame at rest."""

    def __init__(self, worn: Worn, side: _Side, mirror: str, hinge: dict, n: Mirror) -> None:
        self.worn, self.side, self.mirror, self.n = worn, side, mirror, n
        self.at, self.t = np.asarray(hinge["at"], float), worn.course.t
        self.lumps = weights(worn.skin, mirror, n)
        self.ahead = -np.sign(
            self.lumps["cap"].middle[1] - self.at[1]
        )  # about the upright axis: a mirror on the right folds counter-clockwise
        poses = [worn.pose(f"{mirror}_foot", t) for t in self.t]
        self.steps = np.concatenate(
            [_between(self.t[k], self.t[k + 1]) for k in range(side.first, len(self.t) - 1)] + [self.t[-1:]]
        )
        self.way = _way(self.t, *(np.stack(its) for its in zip(*poses)), self.at, self.steps)
        self.model = mujoco.MjModel.from_xml_string(_written(self.lumps, self.at, np.asarray(hinge["axis"], float), n))
        self.data = mujoco.MjData(self.model)
        self.body = {part: self.model.body(part).id for part in ("foot", *PARTS)}
        rest = worn.surface(side.t0).astype(float)
        self.touch = {part: self._knocks(part, rest) for part in PARTS}
        self.clips = {
            part: _Clips(self.lumps[part], self.lumps["housing"].middle, self.at, n) for part in ("glass", "cap")
        }

    def _knocks(self, part: str, now: np.ndarray) -> np.ndarray:
        """(P, 3) in the frame of the body: places that can knock against something, spread evenly."""
        its = np.flatnonzero(self.worn.skin.stiff == self.worn.skin.source["pieces"][f"{self.mirror}_{part}"])
        its = its[self.side.before(now[its]) > CLEAR]
        return self.worn.skin.rest[its[_spread(self.worn.skin.rest[its], POINTS)]].astype(float) - self.at

    def run(self) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
        m, d, first = self.model, self.data, self.side.first
        rows = {part: (np.empty((len(self.t), 3)), np.empty((len(self.t), 4))) for part in PARTS}
        for k in range(first + 1):
            R, shift = self.worn.pose(f"{self.mirror}_foot", self.t[k])
            for places, turns in rows.values():
                places[k], turns[k] = shift, geom.mat_to_quat(R)
        self._carry(0)
        for start in (8, 15):  # glass and cap begin where the foot is, and go with it
            d.qpos[start : start + 7] = d.qpos[:7]
        for start in (7, 13):
            d.qvel[start : start + 6] = d.qvel[:6]
        angle, momentum, off = np.zeros(len(self.t)), np.zeros((len(self.t), 3)), {}
        now = 0  # row of `steps`
        for k in range(first, len(self.t) - 1):
            m.opt.timestep = self.steps[now + 1] - self.steps[now]
            while self.steps[now] < self.t[k + 1]:
                self._carry(now)
                mujoco.mj_step1(m, d)
                self._push(k, now)
                mujoco.mj_step2(m, d)
                now += 1
            self._carry(now)
            mujoco.mj_forward(m, d)
            for part, (places, turns) in rows.items():
                body = self.body[part]
                R = d.xmat[body].reshape(3, 3)
                places[k + 1], turns[k + 1] = d.xpos[body] - R @ self.at, geom.mat_to_quat(R)
            for part, clips in self.clips.items():
                if clips.off and part not in off:
                    off[part] = self.t[k + 1]
            angle[k + 1] = np.degrees(self.ahead * d.qpos[7])
            momentum[k + 1] = sum(self.lumps[part].kg * self._moves(part)[1] for part in PARTS if part not in off)
        return rows, self._said(angle, momentum, off)

    def _said(self, angle: np.ndarray, momentum: np.ndarray, off: dict[str, float]) -> dict:
        made = {"most_degrees": round(float(angle.max()), 1)}
        if angle.max() > MOVED:
            made["begins_ms"] = round(1e3 * float(self.t[np.argmax(angle > MOVED)]), 1)
        whole = self.side.first + 1  # its first row has no speed yet, and what flies off takes its own along
        jumps = np.linalg.norm(np.diff(momentum[whole:], axis=0), axis=1) / np.diff(self.t[whole:])
        gone = np.isin(np.arange(whole + 1, len(self.t)), [np.searchsorted(self.t, at) for at in off.values()])
        made["pushes_kn"] = round(float(jumps[~gone].max(initial=0)) / 1e3, 2)
        return made | {f"{part}_off_ms": round(1e3 * float(at), 1) for part, at in off.items()}

    def _carry(self, now: int) -> None:
        """Puts the foot where the car has it at that step, with its speed."""
        d, (place, speed, _, R, turns, _) = self.data, (its[now] for its in self.way)
        d.qpos[:3], d.qpos[3:7], d.qvel[:3], d.qvel[3:6] = place, geom.mat_to_quat(R), speed, R.T @ turns

    def _moves(self, part: str) -> tuple[np.ndarray, np.ndarray]:
        """How a body turns, rad/s, and the speed of its middle, in the world."""
        both = np.empty(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.body[part], both, 0)
        return both[:3], both[3:]

    def _push(self, k: int, now: int) -> None:
        """What acts on the bodies besides the hinge and their weight, at a step in the span that begins with row k of the course."""
        d, n = self.data, self.n
        d.xfrc_applied[:] = 0
        d.xfrc_applied[self.body["foot"]] = HEAVY * np.r_[self.way[2][now], self.way[5][now]]
        turn = {part: d.xmat[self.body[part]].reshape(3, 3) for part in PARTS}
        place, moves = {part: d.xpos[self.body[part]] for part in PARTS}, {part: self._moves(part) for part in PARTS}

        def there(part: str, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x = own @ turn[part].T + place[part]
            return x, moves[part][1] + np.cross(moves[part][0], x - d.xipos[self.body[part]])

        def act(part: str, x: np.ndarray, force: np.ndarray) -> None:
            d.xfrc_applied[self.body[part], :3] += force.sum(0)
            d.xfrc_applied[self.body[part], 3:] += np.cross(x - d.xipos[self.body[part]], force).sum(0)

        for part, clips in self.clips.items():
            if clips.off:
                speed = moves[part][1]
                act(
                    part,
                    d.xipos[self.body[part]][None],
                    -0.5 * AIR * n.air * clips.shows(turn[part].T @ speed) * np.linalg.norm(speed) * speed[None],
                )
                continue
            (x, v), (y, u) = there(part, clips.places), there("housing", clips.places)
            force = clips.pull(x - y, v - u, turn["housing"])
            act(part, x, force)
            act("housing", y, -force)
        met = [there(part, own) for part, own in self.touch.items()]
        force = self.side.pushes(*(np.concatenate(its) for its in zip(*met)), k, self.steps[now], n)
        for part, (x, _), its in zip(self.touch, met, np.split(force, np.cumsum([len(x) for x, _ in met])[:-1])):
            if its.any():
                act(part, x, its)


class _Clips:
    """Four that hold a cap or a glass. The housing bears it from behind, so a clip only lets go when it is pulled off."""

    def __init__(self, lump: Lump, housing: np.ndarray, at: np.ndarray, n: Mirror) -> None:
        self.out = np.array(
            [np.sign(lump.middle[0] - housing[0]) or 1.0, 0.0, 0.0]
        )  # a cap comes off ahead, a glass to the back
        rim = lump.x[(lump.x - lump.x.min(0))[:, 0] < 0.02 + 1e-9] if self.out[0] > 0 else lump.x
        self.places = rim[_spread(rim, n.clips)] - at
        self.hold, self.hard = n.clip, n.clip / n.clip_gives
        self.loss = 2 * n.clip_loss * np.sqrt(self.hard * lump.kg / n.clips)
        self.holds = np.ones(n.clips, bool)
        out = np.cross(*(lump.x[lump.faces[:, k]] - lump.x[lump.faces[:, 0]] for k in (1, 2))) / 2
        self.sheets, self.box = out, np.ptp(lump.x, axis=0)[[1, 2, 0]] * np.ptp(lump.x, axis=0)[[2, 0, 1]]

    @property
    def off(self) -> bool:
        return not self.holds.any()

    def pull(self, away: np.ndarray, speed: np.ndarray, turn: np.ndarray) -> np.ndarray:
        """(C, 3) N on the piece, from how far each clip is stretched and how fast."""
        self.holds &= self.hard * (away @ turn @ self.out) <= self.hold
        return -(self.hard * away + self.loss * speed) * self.holds[:, None]

    def shows(self, own: np.ndarray) -> float:
        """m2 of the piece as one sees it along this way in its own frame. A bowl has two walls from the side, its box only one."""
        along = own / max(np.linalg.norm(own), 1e-9)
        return float(min(np.abs(self.sheets @ along).sum(), self.box @ np.abs(along)))


class _Side:
    """The surface of the car over time, the ground, and what the car runs into: how they push at places that come through them."""

    def __init__(self, skin: Skin, course: Course, obstacle: Obstacle) -> None:
        self.t, self.first, self.course = course.t, int(np.argmin(np.abs(course.t))), course
        self.t0 = float(self.t[self.first])
        sheet = skin.faces[(skin.stiff[skin.faces[:, 0]] < 0) & np.isneginf(skin.since) & np.isposinf(skin.until)]
        middle, hinges = skin.rest[sheet].mean(1), np.array([its["at"] for its in skin.source["hinges"].values()])
        near = (np.linalg.norm(middle[:, None] - hinges, axis=2).min(1) < AROUND) & (middle[:, 2] > ABOVE)
        sheet, middle = sheet[near], middle[near]
        _, some = np.unique(np.floor(middle / GRAIN).astype(int), axis=0, return_index=True)
        corners, at = np.unique(sheet[some], return_inverse=True)  # of one triangle in each cell of a grid
        self.corner = at.reshape(-1, 3)
        self.nodes, on = np.unique(skin.on[corners], return_inverse=True)
        each = np.arange(0, on.size + 1, skin.on.shape[1])
        shares = skin.shares[corners].ravel().astype(float)
        self.hang = sparse.csr_matrix((shares, on.ravel(), each), (len(corners), len(self.nodes)))
        self.rows: dict[int, tuple] = {}
        self.wall = _wall(obstacle)

    def _row(self, k: int) -> tuple[np.ndarray, np.ndarray, cKDTree]:
        """Places and normals of the triangles in a row of the course, and a tree of the places."""
        if k not in self.rows:
            self.rows = {j: row for j, row in self.rows.items() if j >= k - 1}
            x = self.hang @ self.course.nodes(self.t[k], self.nodes).astype(float)
            a, b, c = (x[self.corner[:, j]] for j in range(3))
            out, middle = np.cross(b - a, c - a), (a + b + c) / 3
            self.rows[k] = middle, out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12), cKDTree(middle)
        return self.rows[k]

    def before(self, x: np.ndarray) -> np.ndarray:
        """(P,) m that places lie before the surface at the touch; as far as one likes where there is none."""
        middle, out, tree = self._row(self.first)
        far, its = tree.query(x, distance_upper_bound=2 * REACH)
        near, made = np.isfinite(far), np.full(len(x), np.inf)
        made[near] = ((x[near] - middle[its[near]]) * out[its[near]]).sum(1)
        return made

    def pushes(self, x: np.ndarray, v: np.ndarray, k: int, t: float, n: Mirror) -> np.ndarray:
        """(P, 3) N on places x with the speeds v, at the time t between the rows k and k + 1."""
        (here, out, tree), there, span = self._row(k), self._row(k + 1)[0], self.t[k + 1] - self.t[k]
        force, share = np.zeros_like(x), (t - self.t[k]) / span
        if len(here):
            far, its = tree.query(x - share * (there - here).mean(0), distance_upper_bound=REACH + ASIDE)
            near = np.flatnonzero(np.isfinite(far))
            way = there[its[near]] - here[its[near]]
            force[near] = _knock(x[near] - here[its[near]] - share * way, v[near] - way / span, out[its[near]], n)
        force += _knock(x * [0, 0, 1], v, np.tile([0.0, 0.0, 1.0], (len(x), 1)), n)
        if self.wall:
            turn, place, (_, wide, high) = self.wall
            own = (x - place) @ turn
            inside = (np.abs(own[:, 1]) < wide / 2) & (own[:, 2] < high)
            force += _knock((own * [1, 0, 0]) @ turn.T, v, np.tile(-turn[:, 0], (len(x), 1)), n) * inside[:, None]
        return force


def _knock(before: np.ndarray, speed: np.ndarray, out: np.ndarray, n: Mirror) -> np.ndarray:
    """(P, 3) N on places from the way (P, 3) from the surface to them and their speed against it; `out`: its normals. It gives back `back` of the speed."""
    deep, rate = -(before * out).sum(1), -(speed * out).sum(1)
    aside = np.linalg.norm(before + deep[:, None] * out, axis=1)
    push = n.hard * deep * ((deep > 0) & (deep < REACH) & (aside < ASIDE)) * np.where(rate > 0, 1.0, n.back**2)
    slip = speed + rate[:, None] * out
    return push[:, None] * (out - n.rub * slip / np.maximum(np.linalg.norm(slip, axis=1), SLIPS)[:, None])


def _between(begin: float, end: float) -> np.ndarray:
    return np.linspace(begin, end, max(round((end - begin) / STEP), 1), endpoint=False)


def _way(
    t: np.ndarray, turns: np.ndarray, shifts: np.ndarray, at: np.ndarray, steps: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Where the foot of a mirror is at every step: its place, its speed, how fast that changes, and the same of its turn. A curve as smooth as the
    rounding of the course allows: every row is whole tenths of a millimetre, which would else shake the foot with 100 m/s2."""
    place = _smooth(t, turns @ at + shifts, ROUNDED)
    turn = _smooth(
        t, geom.quat_to_rotvec(geom.mat_to_quat(turns @ turns[0].T)), ROUNDED / FOOT
    )  # by some degrees at most
    v, w = turn(steps), turn(steps, 1)
    R = geom.quat_to_mat(geom.rotvec_to_quat(v)) @ turns[0]
    return place(steps), place(steps, 1), place(steps, 2), R, w + np.cross(v, w) / 2, turn(steps, 2)


def _smooth(t: np.ndarray, rows: np.ndarray, off: float) -> Callable[..., np.ndarray]:
    """The smoothest curve that stays as near to the rows as they are to the truth, `off`."""
    curves = [UnivariateSpline(t, its, k=5, s=len(t) * off**2) for its in rows.T]
    return lambda at, order=0: np.stack([curve(at, order) for curve in curves], -1)


def _wall(obstacle: Obstacle) -> tuple[np.ndarray, np.ndarray, tuple] | None:
    if obstacle.kind != "wall":
        return None
    T = np.asarray(obstacle.T_world, float)
    return T[:3, :3], T[:3, 3], tuple(obstacle.size_m)


def _shape(skin: Skin, name: str) -> tuple[np.ndarray, np.ndarray]:
    its = skin.faces[skin.stiff[skin.faces[:, 0]] == skin.source["pieces"][name]]
    used, faces = np.unique(its, return_inverse=True)
    return skin.rest[used].astype(float), faces.reshape(-1, 3)


def _areas(x: np.ndarray, faces: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]]), axis=1) / 2


def _lump(kg: float, x: np.ndarray, faces: np.ndarray) -> Lump:
    """A sheet that is equally heavy everywhere: the middles of a triangle's sides stand for it."""
    points = np.concatenate([(x[faces[:, k]] + x[faces[:, (k + 1) % 3]]) / 2 for k in range(3)])
    each = np.tile(_areas(x, faces), 3)
    each *= kg / each.sum()
    middle = each @ points / kg
    r = points - middle
    return Lump(kg, middle, np.eye(3) * (each @ (r**2).sum(1)) - (each[:, None] * r).T @ r, x, faces)


def _spread(x: np.ndarray, count: int) -> np.ndarray:
    """Rows of so many places that lie as far apart as they can."""
    if len(x) <= count:
        return np.arange(len(x))
    its = [int(np.linalg.norm(x - x.mean(0), axis=1).argmax())]
    far = np.linalg.norm(x - x[its[0]], axis=1)
    while len(its) < count:
        its.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(x - x[its[-1]], axis=1))
    return np.array(its)


def _written(lumps: dict[str, Lump], at: np.ndarray, axis: np.ndarray, n: Mirror) -> str:
    numbers = lambda values: " ".join(f"{v:.9g}" for v in values)

    def weighs(lump: Lump) -> str:
        J = lump.inertia
        full = (J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2])
        return f'<inertial pos="{numbers(lump.middle - at)}" mass="{lump.kg:.9g}" fullinertia="{numbers(full)}"/>'

    free = "".join(f'<body name="{part}"><freejoint/>{weighs(lumps[part])}</body>' for part in ("glass", "cap"))
    return f"""<mujoco><compiler balanceinertia="true"/><option timestep="{STEP}" gravity="0 0 -9.81" integrator="implicitfast"/><worldbody>
<body name="foot" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="{HEAVY}" diaginertia="{HEAVY} {HEAVY} {HEAVY}"/>
<body name="housing"><joint name="hinge" type="hinge" axis="{numbers(axis)}" frictionloss="{n.folds}" {STICKS}/>{weighs(lumps["housing"])}</body></body>
{free}</worldbody></mujoco>"""
