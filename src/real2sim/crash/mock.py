"""A crash by a formula. It looks like one and obeys no physics: for tests, and for whoever needs a `Course` before an engine has run.

The cabin slows down along half a cosine, from the speed of the impact to a slow rebound. What lies ahead of it is pressed against the
obstacle from the front end back and folds in waves; the hood folds up once in its middle; engine and wheels keep their shape. The tail
lifts and comes down again. Strain is what the folding makes, and lamps, bumper and windshield lose elements.
"""

from __future__ import annotations

import numpy as np

from ..contract import Course, Impact, Structure, geom

REBOUND = 2.5  # m/s
PULSE = 0.08  # s, from the first touch to the last, for the car as it is
PITCH, PITCH_S = np.deg2rad(3.0), 0.25  # how far the tail lifts, and when it is down again
YAW = np.deg2rad(20.0)  # how far a car turns that is hit on one side alone
PRESSED = 0.3  # length of what is folded up, over its length before
EASE = 0.06  # m, over which the folding fades out towards the cabin, and beside the obstacle
WAVE, FOLD = 0.16, 0.03  # m, length and height of the waves
HOLDS = ("front rails", "bumper beam", "engine mounts", "subframe")  # what holds the front up; experiments change it
# Part -> elements that it loses in any case
BREAKS = {"windshield": 8, "windshield_Top": 5, "fenderright": 1, "fenderleft": 1}


def course(car: Structure, impact: Impact, t: np.ndarray, t_strain: np.ndarray) -> Course:
    """`t` begins at or before 0, the first touch."""
    crash = Crash(car, impact)
    first = crash.nodes(t[0])
    move = np.empty((len(t), len(first), 3), np.int16)
    for k, now in enumerate(t):
        move[k] = Course.way(crash.nodes(now), first)
    strain = np.stack([crash.strain(now) for now in t_strain])
    return Course(
        t=t,
        x0=first.astype(np.float32),
        move=move,
        strain=np.rint(255 * strain).astype(np.uint8),
        t_strain=t_strain,
        gone=crash.gone(t_strain, strain),
        signals=crash.signals(t[-1]),
        engine="mock@1",
        car=car.digest(),
        told=impact.plain(),
        settings={"pulse_s": round(crash.pulse, 4), "crush_m": round(float(crash.travel(crash.pulse)), 4)},
    )


class Crash:
    """The formula, in the frame of the car's body as it stands at the first touch."""

    def __init__(self, car: Structure, impact: Impact) -> None:
        self.car, self.impact, self.speed = car, impact, impact.speed.value
        x, y, _ = car.nodes.astype(np.float64).T
        self.front, self.way = x.max(), impact.T_world_car[:3, :3].T @ impact.ahead()  # along the floor
        weight, made = np.array([part.mass_kg for part in car.parts]), impact.factors(car)
        its = car.rows(*(name for name in HOLDS if name in car.groups))
        its = its if len(its) else np.arange(len(car.parts))
        self.pulse = float(PULSE / np.sqrt(np.average((made["thickness"] * made["yield"])[its], weights=weight[its])))
        self.kg = weight.sum() + sum(load.kg for load in impact.load)

        size = impact.obstacle.size_m
        half = (size[0] if impact.obstacle.kind == "pole" else size[1]) / 2
        self.to_obstacle = geom.invert(impact.obstacle.T_world) @ impact.T_world_car
        beside = np.abs(geom.transform(self.to_obstacle, car.nodes)[:, 1]) - half
        self.hit = _step(-beside / EASE)  # (N,) 1 where the obstacle is straight ahead
        self.side = np.average(y - y.mean(), weights=self.hit + 1e-9) / np.abs(y).max()  # above 0: hit on its left

        part = np.zeros(len(x), int)
        part[car.shells] = car.shell_part[:, None]
        self.phase = 2.399963 * part  # the golden angle, so that neighbours fold differently
        self.along, self.bends = x.copy(), np.ones(len(x))
        for nodes in self._stiff():
            self.along[nodes], self.hit[nodes], self.bends[nodes] = x[nodes].mean(), self.hit[nodes].mean(), 0.0
        self.hood = car.nodes_of([row for row, its in enumerate(car.parts) if its.name in ("hood", "hoodinner")])
        self.bends[self.hood] = 0.0
        self.normal = _normals(car)

    def _stiff(self) -> list[np.ndarray]:
        """Rows of the nodes of every thing that keeps its shape: the engine, and each wheel."""
        engine = [self.car.nodes_of(self.car.groups.get("engine and gearbox", []))]
        pairs = [self.car.nodes_of(axle.parts) for axle in self.car.axles]
        wheels = [nodes[side] for nodes in pairs for left in [self.car.nodes[nodes, 1] > 0] for side in (left, ~left)]
        return [nodes for nodes in engine + wheels if len(nodes)]

    def travel(self, t: float) -> float:
        """m, how far the cabin has gone since the first touch."""
        within, change = min(t, self.pulse), self.speed + REBOUND
        way = self.speed * within - change / 2 * (within - self.pulse / np.pi * np.sin(np.pi * within / self.pulse))
        return way - REBOUND * 0.4 * (1 - np.exp(-(t - within) / 0.4))  # the tyres brake it on its way back

    def crush(self, t: float, most: bool = False) -> float:
        """m, by how much the front is shorter; `most`: the largest until then, which is what stays in the steel."""
        turns_back = self.pulse / np.pi * np.arccos(1 - 2 * self.speed / (self.speed + REBOUND))
        return self.travel(min(t, turns_back if most else self.pulse))

    def _pressed(self, crush: float, along: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far what stood at `along` is pushed back, m, and how much of the folding is done there, 0 to 1."""
        if crush <= 0:
            return np.zeros_like(along), np.zeros_like(along)
        full = crush / ((1 - PRESSED) * EASE)
        begins = self.front - EASE * (full + np.log(-np.expm1(-full)))
        ahead = (along - begins) / EASE
        return (1 - PRESSED) * EASE * np.logaddexp(0, ahead), _step(ahead)

    def nodes(self, t: float) -> np.ndarray:
        """(N, 3) m, world."""
        if t <= 0:
            return self.impact.before(self.car, t)
        crush = self.crush(t)
        x = self.impact.standing(self.car, self._rolls(t))
        back, folded = self._pressed(crush, self.along)
        x[:, 0] -= back * self.hit
        wave = FOLD * folded * self.hit * self.bends * np.sin(2 * np.pi / WAVE * self.along + self.phase)
        x += wave[:, None] * self.normal
        self._fold_hood(x, crush)
        x = geom.transform(self.impact.T_world_car, self._stopped(self._leant(x, t) + self.travel(t) * self.way))
        x[:, 2] = np.maximum(x[:, 2], 0.0)
        return x

    def _rolls(self, t: float) -> list[float]:
        """rad, how far each axle has turned: a wheel stops when the obstacle blocks it."""
        angles = []
        for axle in self.car.axles:
            radius = axle.place[2]
            free = self.front - axle.place[0] - radius
            angles.append((min(self.speed * t, free) if free < self.crush(self.pulse) else self.speed * t) / radius)
        return angles

    def _fold_hood(self, x: np.ndarray, crush: float) -> None:
        """Its front edge goes back, its rear edge stays, and what is too much between them goes up."""
        if not len(self.hood) or crush <= 0:
            return
        at = self.car.nodes[self.hood, 0]
        rear, long = at.min(), np.ptp(at)
        short = np.minimum(crush * self.hit[self.hood], 0.9 * long)
        share = (at - rear) / long
        x[self.hood, 0] = rear + share * (long - short)
        x[self.hood, 2] += np.sqrt(long**2 - (long - short) ** 2) / 2 * np.sin(np.pi * share)

    def _leant(self, x: np.ndarray, t: float) -> np.ndarray:
        """Turned about the place where the front wheels stand: nose down, and towards the side that is hit."""
        axle = self.car.axles[0].place[0] if self.car.axles else self.front - 0.8
        foot = np.array([axle - self._pressed(self.crush(t), np.array([axle]))[0][0], 0.0, 0.0])
        lean = PITCH * self.speed / 15.65 * np.sin(np.pi * min(t / PITCH_S, 1.0)) ** 2
        turn = YAW * self.side * (1 - np.cos(np.pi * min(t / (2 * self.pulse), 1.0))) / 2
        about = geom.quat_mul(geom.rotvec_to_quat([0, 0, turn]), geom.rotvec_to_quat([0, lean, 0]))
        return (x - foot) @ geom.quat_to_mat(about).T + foot

    def _stopped(self, x: np.ndarray) -> np.ndarray:
        """Nothing goes through the obstacle."""
        seen = geom.transform(self.to_obstacle, x)
        deep = np.where(self.hit > 0.5, np.maximum(seen[:, 0], 0.0), 0.0)
        return x - deep[:, None] * self.to_obstacle[0, :3]

    def strain(self, t: float) -> np.ndarray:
        """(F,) 0 to 1."""
        crush = self.crush(max(t, 0.0), most=True)
        wave = np.sin(2 * np.pi / WAVE * self.along + self.phase) ** 2
        at_node = 0.6 * self._pressed(crush, self.along)[1] * self.hit * self.bends * (0.15 + 0.85 * wave)
        if len(self.hood):
            at = self.car.nodes[self.hood, 0]
            crease = np.exp(-((((at - at.min()) / np.ptp(at) - 0.5) / 0.06) ** 2))
            at_node[self.hood] = 0.5 * min(crush / 0.5, 1.0) * crease * self.hit[self.hood]
        return at_node[self.car.shells].mean(1)

    def gone(self, t_strain: np.ndarray, strain: np.ndarray) -> np.ndarray:
        """(F,) s. Lamps and the bumper's cover break where they fold; the windshield cracks from its lower edge, one place first."""
        look = np.array([its.look for its in self.car.parts])[self.car.shell_part]
        name = np.array([its.name for its in self.car.parts])[self.car.shell_part]
        brittle = (look == "lamp") | (name == "bumperplastic")
        torn = (strain > 0.35) & brittle
        when = np.where(torn.any(0), t_strain[np.argmax(torn, 0)], np.inf)
        centre = self.car.nodes[self.car.shells].mean(1)
        for part, count in BREAKS.items():
            its = np.flatnonzero(name == part)
            if len(its):
                near = np.linalg.norm(centre[its] - centre[its][np.argmax(centre[its, 0])], axis=1)
                when[its[np.argsort(near)[:count]]] = np.linspace(0.6, 0.9, count) * self.pulse
        return when.astype(np.float32)

    def signals(self, end: float) -> dict[str, np.ndarray]:
        t = np.arange(round(end * 1e4) + 1) / 1e4
        change = self.speed + REBOUND

        def push(pulse: float) -> np.ndarray:
            return np.where(t < pulse, change * np.pi / (2 * pulse) * np.sin(np.pi * np.minimum(t / pulse, 1)), 0.0)

        cabin, ripple = push(self.pulse), 1 + 0.1 * np.sin(2 * np.pi * 90 * t)
        speed = self.speed - np.cumsum(cabin) / 1e4
        kinetic = 0.5 * self.kg * speed**2
        made = {"wall_force_x": self.kg * cabin * ripple, "energy:kinetic": kinetic}
        made |= {"energy:internal": 0.5 * self.kg * self.speed**2 - kinetic}
        for name in self.car.sensors:
            made[f"accel:{name}:x"] = -ripple * (push(self.pulse / 2) if name.startswith("engine") else cabin)
        return {name: np.stack([t, value]).astype(np.float32) for name, value in made.items()}


def _step(x: np.ndarray) -> np.ndarray:
    """0 far below 0 and 1 far above it."""
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def _normals(car: Structure) -> np.ndarray:
    """(N, 3) across the sheets at every node."""
    corners = car.nodes[car.shells].astype(np.float64)
    across = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    total = np.stack([np.bincount(car.shells.ravel(), np.repeat(across[:, k], 4), len(car.nodes)) for k in range(3)], 1)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
