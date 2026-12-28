"""What every physics engine has to get right, measured against closed-form answers.

Each check is `check(engine, **settings) -> {name: number}`: it writes a small scene, runs it through
`contract.load_engine` and returns errors. `LIMITS` says how large each may be. An engine's test file is

    @pytest.mark.parametrize("check", checks.CHECKS, ids=lambda c: c.__name__)
    def test_closed_form(check):
        checks.demand(check, "mujoco")

`demand` runs a check twice, the second time with `bounce=0.3`: every pair gets that restitution, as it does from a fit.
Nothing in these scenes may change by that, except where things fall.
"""

from __future__ import annotations

import dataclasses
import itertools
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from real2sim.contract import Asset, Assets, Params, Quantity, Rollout, Scene, Shape, geom, load_engine, mesh
from real2sim.scene import mjcf

G = geom.GRAVITY
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
BLOCK, ROUND = (0.015, 0.025, 0.075), 0.001  # m: the blocks of the first real clip
FLAT = (0.05, 0.05, 0.02)


@dataclasses.dataclass
class Thing:
    """One body of a test scene. Its surface is its kind of thing: all blocks share `block`, and so on."""

    shape: Shape
    pos: tuple
    quat: tuple = UPRIGHT
    linvel: tuple = (0.0, 0.0, 0.0)
    angvel: tuple = (0.0, 0.0, 0.0)
    role: str = "dynamic"
    surface: str = "block"
    motion: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None  # drivers: clip times -> pos, quat


def box(size=BLOCK, rounding: float = ROUND) -> Shape:
    return Shape("box", list(size), rounding=rounding)


def solid(shape: Shape) -> mesh.Mesh:
    if shape.kind == "box":
        return mesh.box(shape.size, shape.rounding)
    if shape.kind == "sphere":
        return mesh.sphere(shape.size[0])
    return mesh.cylinder(*shape.size)


def run(
    engine: str,
    things: Mapping[str, Thing],
    values: Mapping[str, float],
    seconds: float,
    bounce: float = 0.0,
    lean: tuple[float, float] = (0.0, 0.0),
    **settings,
) -> Rollout:
    """The free motion of the things. `values` leave out `/pairs/`: {"block__support:friction": 0.3}."""
    if bounce:
        values = {k.partition(":")[0] + ":restitution": bounce for k in values} | dict(values)
    with tempfile.TemporaryDirectory() as folder:
        scene = build(Path(folder), things, seconds)
        names = {f"/pairs/{k}": Quantity(float(v), "1", 0, 0, 5, "truth", "check") for k, v in values.items()}
        names |= {f"/tables/support:lean_{k}": Quantity(v, "1", 0, -1, 1, "truth", "check") for k, v in zip("xy", lean)}
        made = load_engine(engine, scene, Params(names), **settings).run([{}])[0]
    assert made is not None, "the simulation blew up"
    assert made.problems() == []
    return made


def build(folder: Path, things: Mapping[str, Thing], seconds: float) -> Scene:
    items = []
    for i, x in things.items():
        volume, _, inertia = mesh.solid(solid(x.shape))
        items.append(Asset(i, x.role, [x.shape], "", volume, list(np.diag(inertia)), surface=x.surface))
    mjcf.write(folder / "mjcf", Assets(items), {i: (x.pos, x.quat) for i, x in things.items()})
    dynamic = {i: x for i, x in things.items() if x.role == "dynamic"}
    clock = np.arange(-0.1, seconds + 0.1, 1 / 240)
    driven = {i: x.motion(clock) for i, x in things.items() if x.motion}
    scene = Scene(
        folder / "mjcf",
        roles={i: x.role for i, x in things.items()},
        surfaces={i: x.surface for i, x in things.items()},
        metric=True,
        duration=seconds,
        record_hz=480.0,
        pos0={i: np.array(x.pos, float) for i, x in dynamic.items()},
        quat0={i: np.array(x.quat, float) for i, x in dynamic.items()},
        linvel0={i: np.array(x.linvel, float) for i, x in dynamic.items()},
        angvel0={i: np.array(x.angvel, float) for i, x in dynamic.items()},
        driver_t={i: clock for i in driven},
        driver_pos={i: pos for i, (pos, _) in driven.items()},
        driver_quat={i: quat for i, (_, quat) in driven.items()},
    )
    assert scene.problems() == []
    return scene


def lean(quat: np.ndarray) -> np.ndarray:
    """Angle in radians between a body's z axis and the vertical."""
    return np.arccos(np.clip(geom.quat_to_mat(quat)[..., 2, 2], -1, 1))


# --- the checks ------------------------------------------------------------------------------------


def rest(engine: str, **settings) -> dict[str, float]:
    """A pile of three lying blocks stands still at the height of its parts."""
    size = (0.075, 0.025, 0.015)
    pile = {f"b{k}": Thing(box(size), (0, 0, (k + 0.5) * size[2])) for k in range(3)}
    made = run(engine, pile, {"block__support:friction": 0.4, "block__block:friction": 0.4}, 2.0, **settings)
    height = [abs(made.pos[i][-1, 2] - x.pos[2]) for i, x in pile.items()]
    drift = [np.abs(p[-1] - p[len(p) // 2]).max() for p in made.pos.values()]
    return {"height_mm": max(height) * 1e3, "drift_mm_per_s": max(drift) * 1e3}


def slide(engine: str, **settings) -> dict[str, float]:
    """A pushed box stops after v^2 / (2 mu g), in whatever direction it slides."""
    mu, speed, out = 0.3, 1.0, {}
    for degrees in (0, 30, 45):
        way = np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees)), 0])
        thing = Thing(box((0.05, 0.05, 0.02)), (0, 0, 0.01), linvel=tuple(speed * way))
        made = run(engine, {"box": thing}, {"block__support:friction": mu}, 0.8, **settings)
        path = made.pos["box"][-1] - made.pos["box"][0]
        out[f"distance_{degrees}_percent"] = 100 * (path @ way / (speed**2 / (2 * mu * G)) - 1)
        out[f"sideways_{degrees}_percent"] = 100 * np.linalg.norm(path[:2] - path @ way * way[:2]) / (path @ way)
    return out


def own_friction(engine: str, **settings) -> dict[str, float]:
    """Three boxes of different stuff slide side by side; each stops by its own friction with the table."""
    values, speed = {"wood": 0.3, "ice": 0.1, "rubber": 0.6}, 1.0
    row = {
        name: Thing(box((0.05, 0.05, 0.02), 0.0005 * k), (0, 0.2 * k, 0.01), linvel=(speed, 0, 0), surface=name)
        for k, name in enumerate(values, 1)
    }
    frictions = {
        f"{name}__support:friction" if name < "support" else f"support__{name}:friction": mu
        for name, mu in values.items()
    }
    frictions |= {f"{a}__{b}:friction": 0.9 for a, b in itertools.combinations(sorted(values), 2)}
    made = run(engine, row, frictions, 1.2, **settings)
    ways = {name: made.pos[name][-1, 0] for name in values}
    return {f"{name}_percent": 100 * (ways[name] / (speed**2 / (2 * mu * G)) - 1) for name, mu in values.items()}


def rebound(engine: str, **settings) -> dict[str, float]:
    """A dropped ball, and a block that lands flat, come back with `restitution` times their speed."""
    out = {}
    for name, shape, low in (("ball", Shape("sphere", [0.02]), 0.02), ("block", box((0.05, 0.05, 0.02)), 0.01)):
        for e in (0.3, 0.5, 0.8):
            drop = 0.2
            values = {"block__support:friction": 0.3, "block__support:restitution": e}
            made = run(engine, {"it": Thing(shape, (0, 0, low + drop))}, values, 0.75, **settings)
            height = made.pos["it"][:, 2] - low
            hit = int(np.argmax(height < drop * 0.02))
            up = hit + int(np.argmax(np.diff(height[hit:]) > 0))
            top = height[up : up + 1 + int(np.argmax(np.append(np.diff(height[up:]) < 0, True)))].max()
            out[f"{name}_{e}_percent"] = 100 * (np.sqrt(max(top, 0) / drop) / e - 1)
    return out


def tip(engine: str, **settings) -> dict[str, float]:
    """A block balanced on its rounded edge falls over beyond atan((w - 2r) / (h - 2r)) and back below it."""
    out = {}
    for radius in (0.0002, 0.001, 0.003):
        w, _, h = BLOCK
        a, b = w / 2 - radius, h / 2 - radius  # from the middle of the block to the middle of the rounding
        exact, steps = np.arctan2(a, b), np.radians(np.arange(-0.5, 0.501, 0.05) + 0.025)
        row = {}
        for k, angle in enumerate(exact + steps):
            up = radius + a * np.sin(angle) + b * np.cos(angle)
            row[f"b{k}"] = Thing(box(rounding=radius), (0, 0.1 * k, up), tuple(geom.rotvec_to_quat([0, angle, 0])))
        made = run(engine, row, {"block__support:friction": 0.8, "block__block:friction": 0.8}, 1.5, **settings)
        over = np.array([lean(made.quat[i][-1]) > np.pi / 4 for i in row])
        edge = steps[np.argmax(over)] - np.radians(0.025) if over.any() else np.inf
        assert np.all(np.diff(over.astype(int)) >= 0), "every block beyond the first that falls must fall too"
        out[f"angle_{radius * 1e3:g}mm_deg"] = float(np.degrees(edge))
    return out


def lean_and_slide(engine: str, **settings) -> dict[str, float]:
    """A block leans on a fixed edge and its foot slides away: both contacts slide, as in the second half of a domino
    fall. Compared with the integrated equation of motion, in shares of the way the foot goes."""
    out = {}
    for floor, edge in ((0.2, 0.1), (0.3, 0.05)):
        exact, start, rail = _leaning(floor, edge, angle=np.radians(30), edge_height=0.03)
        things = {
            "block": start,
            "rail": Thing(box((0.04, 0.2, rail), ROUND), (-0.02, 0, rail / 2), role="static", surface="rail"),
        }
        values = {"block__support:friction": floor, "block__rail:friction": edge}
        made = run(engine, things, values, exact.t[-1], **settings)
        angle = lean(made.quat["block"])
        foot = made.pos["block"][:, 0]
        want = exact.sol(np.minimum(made.t, exact.t[-1]))
        way = want[2] - want[2, 0]
        out[f"foot_{floor}_{edge}_percent"] = 100 * np.abs(foot - want[2]).max() / way.max()
        out[f"angle_{floor}_{edge}_percent"] = 100 * np.abs(angle - want[0]).max() / np.ptp(want[0])
    return out


def _leaning(floor: float, edge: float, angle: float, edge_height: float):
    """Solution (angle, its rate, x of the middle) of the block's motion, its start, and the height of the rail.

    In the x-z plane the block leans by `angle` towards -x, its side on the rounded edge of a rail that ends at x = 0
    and its lower edge on the table. One number describes that; both contacts slide with full friction.
    """
    w, _, h = BLOCK
    _, _, inertia = mesh.solid(mesh.box(BLOCK, ROUND))
    a, b, moment = w / 2 - ROUND, h / 2 - ROUND, inertia[1, 1]
    centre = np.array([-ROUND, edge_height - ROUND])  # of the rail's rounding

    def middle(q: float) -> np.ndarray:
        z = ROUND + a * np.sin(q) + b * np.cos(q)
        return np.array([((centre[1] - z) * np.sin(q) + w / 2 + ROUND) / np.cos(q) + centre[0], z])

    def rates(q: float, step: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
        low, mid, high = middle(q - step), middle(q), middle(q + step)
        return (high - low) / (2 * step), (high - 2 * mid + low) / step**2

    def forces(state: np.ndarray) -> np.ndarray:
        """Angular acceleration, and the normal forces of table and rail per mass."""
        q, speed, _ = state
        along, across = (
            np.array([-np.sin(q), np.cos(q)]),
            np.array([np.cos(q), np.sin(q)]),
        )  # up the block, off the rail
        first, second = rates(q)
        foot = np.array([-a * across[0] - b * along[0], -middle(q)[1]])  # contact points, seen from the middle
        side = centre + ROUND * across - middle(q)
        on_floor, on_rail = np.array([-floor, 1.0]), across + edge * along  # per unit of normal force
        torque = [p[0] * f[1] - p[1] * f[0] for p, f in ((foot, on_floor), (side, on_rail))]
        system = [
            [first[0], -on_floor[0], -on_rail[0]],
            [first[1], -on_floor[1], -on_rail[1]],
            [moment, -torque[0], -torque[1]],
        ]
        return np.linalg.solve(system, [-second[0] * speed**2, -G - second[1] * speed**2, 0])

    def motion(_, state: np.ndarray) -> list[float]:
        return [state[1], forces(state)[0], rates(state[0])[0][0] * state[1]]

    def comes_off(_, state: np.ndarray) -> float:
        """A contact is about to let go, or the rail reaches the last 5 mm of the side."""
        q = state[0]
        up = (centre + ROUND * np.array([np.cos(q), np.sin(q)]) - middle(q)) @ [-np.sin(q), np.cos(q)]
        return min(forces(state)[1:].min() - 0.05 * G, (b - 0.005 - up) * G / b)

    comes_off.terminal = True
    start = [angle, 0.0, middle(angle)[0]]
    solution = solve_ivp(motion, (0, 1), start, events=comes_off, rtol=1e-8, atol=1e-10, dense_output=True)
    x, z = middle(angle)
    return solution, Thing(box(), (x, 0, z), tuple(geom.rotvec_to_quat([0, -angle, 0]))), edge_height


def carried(engine: str, **settings) -> dict[str, float]:
    """A cube on a turning table goes round with it, and a block in front of a moving wall keeps the wall's speed."""
    rate, radius, high, half, seconds = np.radians(60), 0.05, 0.04, 0.01, 3.0

    def turn(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        spin = np.zeros((len(t), 3))
        spin[:, 2] = rate * t
        return np.tile([0, 0, high / 2], (len(t), 1)), geom.rotvec_to_quat(spin)

    table = Thing(Shape("cylinder", [0.08, high]), (0, 0, high / 2), role="driver", surface="turntable", motion=turn)
    cube = Thing(box((0.02, 0.02, 0.02)), (radius, 0, high + half), linvel=(0, rate * radius, 0), angvel=(0, 0, rate))
    made = run(engine, {"table": table, "cube": cube},
               {"block__turntable:friction": 0.4, "block__support:friction": 0.4}, seconds, **settings)  # fmt: skip
    end, quat = made.pos["cube"][-1], made.quat["cube"][-1]
    lag = np.angle(np.exp(1j * (np.arctan2(end[1], end[0]) - rate * seconds)))
    out = {
        "lag_deg": abs(np.degrees(lag)),
        "outward_mm": 1e3 * abs(np.hypot(*end[:2]) - radius),
        "twist_deg": np.degrees(geom.quat_angle(quat, geom.rotvec_to_quat([0, 0, rate * seconds]))),
    }

    def push(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.stack([0.1 * t - 0.02, np.zeros(len(t)), np.full(len(t), 0.02)], -1), np.tile(UPRIGHT, (len(t), 1))

    wall = Thing(box((0.01, 0.06, 0.02), 0.0), (-0.02, 0, 0.02), role="driver", surface="wall", motion=push)
    block = Thing(box((0.02, 0.04, 0.04)), (0.0, 0, 0.02))
    made = run(engine, {"wall": wall, "block": block},
               {"block__support:friction": 0.3, "block__wall:friction": 0.3}, 1.0, **settings)  # fmt: skip
    gap = made.pos["block"][:, 0] - made.pos["wall"][:, 0] - 0.015
    return out | {"gap_to_wall_mm": 1e3 * np.abs(gap[made.t > 0.5]).max()}


def above(engine: str, **settings) -> dict[str, float]:
    """Things of every shape that fall 0.4 m at an angle never get through the table: a contact that lets the 4 mm tile in
    by half its thickness may push it out on the wrong side."""
    tilt = tuple(geom.rotvec_to_quat([0.5, 0.3, 0.2]))
    things = {
        "block": Thing(box(), (0, 0, 0.45), tilt),
        "tile": Thing(box((0.05, 0.05, 0.004), 0.0005), (0.2, 0, 0.45), tilt),
        "ball": Thing(Shape("sphere", [0.02]), (0.4, 0, 0.45)),
        "can": Thing(Shape("cylinder", [0.02, 0.06]), (0.6, 0, 0.45), tilt),
    }
    made = run(engine, things, {"block__support:friction": 0.4, "block__block:friction": 0.4}, 1.5, **settings)
    low = []
    for i, x in things.items():
        points = solid(x.shape).vertices
        low.append((np.einsum("tj,vj->tv", geom.quat_to_mat(made.quat[i])[:, 2], points) + made.pos[i][:, 2:]).min(1))
    deep = np.minimum(np.array(low), 0).min(0)
    return {"at_rest_mm": -1e3 * deep[-1], "for_10ms_mm": 1e3 * _lasting(-deep, round(0.01 * 480))}


def _lasting(values: np.ndarray, samples: int) -> float:
    """The largest value that is reached or exceeded for more than `samples` samples in a row."""
    windows = np.lib.stride_tricks.sliding_window_view(values, samples + 1)
    return float(windows.min(-1).max())


def turn_and_slide(engine: str, **settings) -> dict[str, float]:
    """A flat tile slides and spins at once. Friction at each corner points against that corner's own way, so the two
    motions share it: a tile that spins slides further."""
    mu, speed, spin, size, r = 0.3, 0.6, 20.0, (0.06, 0.06, 0.004), 0.0005
    corners = (size[0] / 2 - r) * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1]])
    _, _, inertia = mesh.solid(mesh.box(size, r))

    def motion(_, s: np.ndarray) -> list[float]:
        c, d = np.cos(s[2]), np.sin(s[2])
        at = corners @ np.array([[c, d], [-d, c]])
        way = s[3:5] + s[5] * np.stack([-at[:, 1], at[:, 0]], -1)
        way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-5)
        load = np.full(4, G / 4)
        for _ in range(4):  # friction below the middle of the tile presses its front corners down
            pull = -mu * load[:, None] * way
            load = G / 4 - at @ pull.sum(0) * size[2] / 2 / (4 * corners[0, 0] ** 2)
        return [*s[3:], *pull.sum(0), (at[:, 0] * pull[:, 1] - at[:, 1] * pull[:, 0]).sum() / inertia[2, 2]]

    exact = solve_ivp(motion, (0, 1), [0, 0, 0, speed, 0, spin], method="LSODA", rtol=1e-8, atol=1e-10).y[:, -1]
    tile = Thing(box(size, r), (0, 0, size[2] / 2), linvel=(speed, 0, 0), angvel=(0, 0, spin))
    made = run(engine, {"tile": tile}, {"block__support:friction": mu}, 1.0, **settings)
    quat = made.quat["tile"]
    turned = np.unwrap(2 * np.arctan2(quat[:, 3], quat[:, 0]))[-1]
    return {
        "way_percent": 100 * (made.pos["tile"][-1, 0] / exact[0] - 1),
        "turn_percent": 100 * (turned / exact[2] - 1),
        "aside_mm": 1e3 * (made.pos["tile"][-1, 1] - exact[1]),
    }


def slide_apart(engine: str, **settings) -> dict[str, float]:
    """The lower of two blocks is given a speed: it slides out from under the upper one until both go at one speed. Then
    they slide on together, and the upper one, held by half of what friction can do, must not creep."""
    table, top, speed = 0.1, 0.2, 0.5
    pile = {"low": Thing(box(FLAT), (0, 0, 0.01), linvel=(speed, 0, 0)), "high": Thing(box(FLAT), (0, 0, 0.03))}
    made = run(engine, pile, {"block__support:friction": table, "block__block:friction": top}, 0.6, **settings)
    rate = 2 * (top + table) * G  # at which the two speeds approach each other
    apart = made.pos["low"][:, 0] - made.pos["high"][:, 0]
    one_speed = float(np.interp(speed / rate, made.t, apart))
    return {
        "slip_percent": 100 * (one_speed / (speed**2 / (2 * rate)) - 1),
        "creep_mm": 1e3 * (apart[-1] - one_speed),
        "height_mm": 1e3 * (made.pos["high"][-1, 2] - 0.03),
    }


def pushed_out(engine: str, **settings) -> dict[str, float]:
    """A wall pushes the lower of two blocks away. The upper one is dragged along by friction alone: it has gone
    mu g t^2 / 2 as long as it slips, however hard the wall hits."""
    top, speed, seconds = 0.2, 0.25, 0.1

    def push(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = speed * np.maximum(t, 0) - 0.03
        return np.stack([x, np.zeros(len(t)), np.full(len(t), 0.0085)], -1), np.tile(UPRIGHT, (len(t), 1))

    wall = Thing(box((0.01, 0.06, 0.013), 0.0), (-0.03, 0, 0.0085), role="driver", surface="wall", motion=push)
    things = {"low": Thing(box(FLAT), (0, 0, 0.01)), "high": Thing(box(FLAT), (0, 0, 0.03)), "wall": wall}
    values = {"block__support:friction": 0.1, "block__block:friction": top, "block__wall:friction": 0.1}
    made = run(engine, things, values, seconds, **settings)
    assert speed / (top * G) > seconds, "the upper block must still slip at the end"
    gap = made.pos["low"][:, 0] - made.pos["wall"][:, 0] - 0.03
    return {
        "way_percent": 100 * (made.pos["high"][-1, 0] / (top * G * seconds**2 / 2) - 1),
        "gap_to_wall_mm": 1e3 * np.abs(gap[made.t > seconds / 2]).max(),
    }


def stays_on(engine: str, **settings) -> dict[str, float]:
    """A cube slides down a board of 30 degrees as far as it should and never leaves it."""
    angle, friction, middle = np.radians(30), 0.23, np.array([0.5, 0.0, 0.4])
    tilt = geom.rotvec_to_quat([0, angle, 0])
    down, _, up = geom.quat_to_mat(tilt).T
    things = {
        "board": Thing(box((1.0, 0.2, 0.02), 0), tuple(middle), tuple(tilt), role="static", surface="board"),
        "cube": Thing(box((0.05,) * 3, 0), tuple(middle + 0.035 * up - 0.3 * down), tuple(tilt)),
    }
    pairs = ("block__board", "block__support", "board__support")
    made = run(engine, things, {f"{p}:friction": friction for p in pairs}, 0.5, **settings)
    off = made.pos["cube"] - middle
    way = G / 2 * (np.sin(angle) - friction * np.cos(angle)) * made.t[-1] ** 2
    return {"way_percent": 100 * ((off[-1] @ down + 0.3) / way - 1), "lift_mm": 1e3 * (off @ up - 0.035).max()}


def glancing_blow(engine: str, bounce: float = 0.0, **settings) -> dict[str, float]:
    """A ball hits a block beside its middle and slides along its side. The table is smooth, so the blow alone decides
    how the block moves on: the touched point leaves with the ball's speed (more, if it bounces), and friction pulls it
    sideways with mu times the blow."""
    mu, along, aside, size, ball, off = 0.3, 0.02, 0.02, (0.03, 0.05, 0.02), 0.005, -0.012
    hit, gone = 24 / 240, 27 / 240  # s

    def pass_by(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = size[0] / 2 + ball + along * np.where(t < gone, hit - t, hit + t - 2 * gone)
        return np.stack([x, off + aside * (t - hit), np.full(len(t), 0.01)], -1), np.tile(UPRIGHT, (len(t), 1))

    start = tuple(pass_by(np.zeros(1))[0][0])
    things = {
        "block": Thing(box(size), (0, 0, 0.01)),
        "ball": Thing(Shape("sphere", [ball]), start, role="driver", surface="ball", motion=pass_by),
    }
    values = {"block__support:friction": 0.0, "ball__block:friction": mu}
    made = run(engine, things, values, 0.3, bounce=bounce, **settings)
    turn = mesh.solid(mesh.box(size, 0.001))[2][2, 2]
    blow = along * (1 + bounce) / (1 + (off**2 + mu * off * size[0] / 2) / turn)  # per mass
    spin = blow * (off + mu * size[0] / 2) / turn
    a, b = np.searchsorted(made.t, [0.2, 0.3 - 1e-9])
    seconds = made.t[b] - made.t[a]
    way = (made.pos["block"][b] - made.pos["block"][a]) / seconds
    turned = 2 * (np.arctan2(*made.quat["block"][b, [3, 0]]) - np.arctan2(*made.quat["block"][a, [3, 0]])) / seconds
    return {
        "speed_percent": 100 * (way[0] / -blow - 1),
        "aside_percent": 100 * (way[1] / (mu * blow) - 1),
        "spin_percent": 100 * (turned / spin - 1),
    }


CHECKS = [
    rest, slide, own_friction, rebound, tip, lean_and_slide, carried, above, turn_and_slide, slide_apart, pushed_out,
    stays_on, glancing_blow,
]  # fmt: skip
LIMITS: dict[str, dict[str, float]] = {  # by the start of the number's name
    "rest": {"height_mm": 0.5, "drift_mm_per_s": 0.05},
    "slide": {"distance": 3.0, "sideways": 1.0},
    "own_friction": {"wood": 3.0, "ice": 3.0, "rubber": 3.0},
    "rebound": {"ball": 10.0, "block": 10.0},
    "tip": {"angle": 0.2},
    "lean_and_slide": {"foot": 3.0, "angle": 3.0},
    "carried": {"lag_deg": 1.0, "outward_mm": 0.5, "twist_deg": 1.0, "gap_to_wall_mm": 0.5},
    "above": {"at_rest_mm": 0.5, "for_10ms_mm": 2.0},
    "turn_and_slide": {"way": 3.0, "turn": 3.0, "aside": 1.0},
    "slide_apart": {"slip": 3.0, "creep": 1.0, "height": 0.5},
    "pushed_out": {"way": 3.0, "gap_to_wall_mm": 1.0},
    "stays_on": {"way_percent": 3.0, "lift_mm": 0.5},
    "glancing_blow": {"speed": 5.0, "aside": 5.0, "spin": 5.0},
}


def demand(
    check: Callable[..., dict[str, float]], engine: str, bounces: Sequence[float] = (0.0, 0.3), **settings
) -> dict[str, float]:
    """Run a check, plain and with things that bounce, and fail with the numbers that are over their limit."""
    numbers = {}
    for bounce in bounces:
        numbers |= {f"{k}, bouncing" if bounce else k: v for k, v in check(engine, bounce=bounce, **settings).items()}
    limits = LIMITS[check.__name__]
    over = {k: round(float(v), 3) for k, v in numbers.items() if not abs(v) <= _limit(k, limits)}
    assert not over, f"{check.__name__} on {engine}: {over} over {limits}"
    return numbers


def _limit(name: str, limits: Mapping[str, float]) -> float:
    return next(x for start, x in limits.items() if name.startswith(start))


if __name__ == "__main__":
    import sys

    for check in CHECKS:
        limits, name = LIMITS[check.__name__], (sys.argv[1:] or ["mujoco"])[0]
        for bounce in (0.0, 0.3):
            print(check.__name__, "with restitution" if bounce else "")
            for k, v in check(name, bounce=bounce).items():
                print(
                    f"  {'ok  ' if abs(v) <= _limit(k, limits) else 'OVER'} {k:28s} {v:8.3f}  (limit {_limit(k, limits)})"
                )
