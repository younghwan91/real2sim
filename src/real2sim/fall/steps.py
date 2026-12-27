"""SuperDex, stepped finely while things hit and coarsely while they settle. Runs only in the image of `engines.superdex`.

A ball stays in a pillow for some 60 ms and hops for a second; afterwards nothing happens that needs small steps. The engine's adapter
takes one step for a whole run, so this loop drives the adapter's own `World`. It adds nothing to the physics: no force, no pose, no look
at the clip.

What is lost in a push is a share of its work, however long it lasts, and the engine wants a damping time: 0.1 x loss x the length of the
push. An implicit step damps by itself, and that is taken off. For one vibration it damps like a damping time of its own length, but a ball that
hits a pillow is braked by all that has to get out of its way, and there a step counts twice. Measured on one impact with a loss of 0.47, the
height of the hop from its lowest point (tennis ball, 2 m/s, cover 6 kN/m):

    step      with the rest of the loss for one length    with nothing added
    1/240 s   -                                           10.5 cm
    1/480 s   11.9 cm                                     13.4 cm
    1/960 s   12.7 cm                                     15.3 cm

The first column goes to 13.4 cm for a step of no length. So steps of 1/480 s with nothing added are right for a push of 80 ms, and longer ones brake
too much. Later on they do less harm: 1/60 s is what a push of two thirds of a second loses, such as a ball that rolls to its place.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..contract import Params, Rollout, Scene, geom, mesh

FALLING = 0.08  # s, the push that `loss` speaks of when a thing falls, as in the adapter
REST = 0.01, 0.5  # m/s and rad/s: what is slower has come to rest. In a view from 0.7 m that is half a pixel in a frame
QUIET = 0.25  # s for which everything has to be at rest, or beside the pillows, before a run ends early
AROUND = 0.05  # m around the place where a thing comes down, in which the height of the cover counts
OFF = 0.03  # m from the nearest node of a cover, seen from above: a thing is no longer over a pillow


def lossy(loss: float, dt: float) -> float:
    """What is left of `loss` for the material when each step of `dt` s damps by itself, see above."""
    return max(loss - 2 * dt / (0.1 * FALLING), 0.0)


def times(t0: float, schedule: Sequence[Sequence[float]]) -> np.ndarray:
    """`schedule` [[until s, step s], ...] of the clip's clock. What ends before it begins has no steps."""
    out = [float(t0)]
    for until, step in schedule:
        begin = out[-1]
        out += [begin + step * k for k in range(1, max(round((until - begin) / step), 0) + 1)]
    return np.array(out)


def flown(scene: Scene, until: float) -> Scene:
    """The same scene at a later time at which nothing has touched yet: what falls has gone on along its parabola."""
    d = until - scene.t0
    pos = {i: p + scene.linvel0[i] * d - np.array([0, 0, geom.GRAVITY * d**2 / 2]) for i, p in scene.pos0.items()}
    vel = {i: v - np.array([0, 0, geom.GRAVITY * d]) for i, v in scene.linvel0.items()}
    quat = {i: geom.quat_mul(geom.rotvec_to_quat(scene.angvel0[i] * d), q) for i, q in scene.quat0.items()}
    return dataclasses.replace(scene, t0=until, duration=scene.duration - d, pos0=pos, quat0=quat, linvel0=vel)


def numbers(
    scene: Scene, params: Params, settings: Mapping[str, Any], dt: float
) -> tuple[dict[str, float], Any, dict[str, float]]:
    """(values, settings of the adapter, the loss that was asked for)."""
    from ..engines.superdex import load

    values = {name: q.value for name, q in params.values.items()}
    asked = {name: x for name, x in values.items() if name.endswith(":loss")}
    values |= {name: lossy(loss, dt) for name, loss in asked.items()}
    return (
        values,
        load(scene, params, **{"dt": dt, **settings}).settings,
        asked,
    )  # refuses what the engine does not know


def at_rest(
    scene: Scene, values: Mapping[str, float], settings: Any, settle: int | None = None
) -> tuple[dict[str, tuple[np.ndarray, ...]], float]:
    """The shapes with which the pillows stand still as they are seen, found by the adapter. It does not depend on the steps of a run.
    `settle`: how many steps of 0.1 s it waits at the end for a loose filling to come to rest, if not as many as it does by itself."""
    from ..engines.superdex import world

    usual = world.REST, world.PATIENCE
    try:
        if settle is not None:
            world.REST, world.PATIENCE = settle, 0
        return world.World.start(scene, values, settings)
    finally:  # whoever comes next in this process waits as usual
        world.REST, world.PATIENCE = usual


def lifts(scene: Scene, found: Mapping[str, Any]) -> dict[str, float]:
    """{thing: m by which the engine's cover lies higher, where that thing comes down, than the one that is seen}. The shape with which a pillow
    stands still is never quite the one that was asked for. What falls starts higher by as much, so that its way down is as long as it is."""
    out = {}
    for i, p in scene.pos0.items():
        at = (p + 0.07 * scene.linvel0[i])[:2]
        far, higher = [], []
        for j, seen in scene.cover0.items():
            upper = seen[:, 2] > (seen[:, 2].max() + seen[:, 2].min()) / 2
            far.append(np.linalg.norm(seen[upper, :2] - at, axis=1))
            higher.append(np.asarray(found[j][2])[: len(seen)][upper, 2] - seen[upper, 2])
        k = int(np.argmin([d.min() for d in far]))  # the pillow below it
        near = far[k] <= max(AROUND, np.sort(far[k])[:4][-1])
        out[i] = float(higher[k][near].mean())
    return out


def run(
    scene: Scene,
    values: Mapping[str, float],
    settings: Any,
    found: tuple[Mapping[str, Any], float],
    schedule: Sequence[Sequence[float]],
    whole: bool = False,
) -> tuple[Rollout, dict[str, np.ndarray], dict[str, Any]]:
    """One free run from the first state of `scene`: the rollout; how far the engine has moved every node of each cover since the start,
    (T, N, 3) at `soft_hz`; and how it went. It ends when everything rests or has left the pillows, or with the schedule, and always with it when
    `whole`. All places are told from the shapes that are seen: what the engine's own start lies beside them is taken off. Raises `Lost`."""
    from ..engines.superdex import NAME, VERSION
    from ..engines.superdex.world import TOUCH, World, _between, _nodes, _nodes_at_start, _place

    shapes, low = found
    up = lifts(scene, shapes)
    lifted = dataclasses.replace(scene, pos0={i: x + [0, 0, up[i]] for i, x in scene.pos0.items()})
    world = World(lifted, values, settings, shapes, low)
    skins = {j: world.named[j][0] for j in world.fillings}  # what others touch: the cover, or a filling without one
    clock = times(scene.t0, schedule)
    cells = {i: np.asarray(scene.cells[i], int) for i in scene.soft}
    rest = {i: mesh.sizes(shapes[i][0], c) for i, c in cells.items()}
    states = {i: [np.concatenate(_place(a))] for i, a in world.moving.items()}
    filling = {i: [_nodes_at_start(a)] for i, a in world.fillings.items()}
    cover = {i: [_nodes_at_start(a)] for i, a in world.covers.items()}
    pushes = lambda skin, a: float(np.linalg.norm(list(skin.get_contact_force_from_actor_world(a)))) > TOUCH
    first: dict[tuple[str, str], float] = {}
    last: dict[str, float] = {}
    looked, overlap, squeeze, unsolved, quiet, tries = [scene.t0], [0.0], [1.0], 0, 0.0, []
    began, worked = time.perf_counter(), {}
    for k in range(len(clock) - 1):
        now, after = float(clock[k]), float(clock[k + 1])
        unsolved += not world.step(after - now)  # raises `Lost`
        tries.append(world.world.get_solver_stats().max_non_linear_iters)
        for table, actors in ((filling, world.fillings), (cover, world.covers)):
            for i, a in actors.items():
                table[i].append(_nodes(a).astype(np.float32))
        settled = True
        for i, a in world.moving.items():
            states[i].append(np.concatenate(_place(a)))
            held = [j for j, skin in skins.items() if pushes(skin, a)]
            for j in held:
                first.setdefault(tuple(sorted((i, j))), after)
                last[i] = after
            v, w = _speeds(states[i][-2], states[i][-1], after - now)
            still = i in last and v < REST[0] and w < REST[1]
            settled &= still or (not held and _beside(states[i][-1], [x[-1] for x in cover.values()]))
        squeeze.append(min(float((mesh.sizes(x[-1], cells[i]) / rest[i]).min()) for i, x in filling.items()))
        if after - looked[-1] > 1 / 31:  # there are thousands of points
            looked.append(after)
            overlap.append(
                max([0.0, *(-p.distance for skin in skins.values() for p in skin.get_contact_points_world())])
            )
        length = f"1/{1 / (after - now):.0f} s"
        many, spent = worked.get(length, (0, 0.0))
        worked[length] = many + 1, spent + time.perf_counter() - began
        began = time.perf_counter()
        quiet = quiet + after - now if settled else 0.0
        if quiet >= QUIET and not whole:
            clock = clock[: k + 2]
            break
    carried = {i: [j for j, skin in skins.items() if pushes(skin, a)] for i, a in world.moving.items()}
    left = {i: not carried[i] and _beside(x[-1], [y[-1] for y in cover.values()]) for i, x in states.items()}
    world.close()

    end = float(clock[-1])
    even = lambda hz: scene.t0 + np.arange(int((end - scene.t0) * hz + 1e-6) + 1) / hz
    fine, slow = even(scene.record_hz), even(scene.soft_hz)
    pos, quat = {}, {}
    for i, series in states.items():
        x = np.asarray(series)
        x[:, 3:] *= np.cumprod(np.append(1, np.where((x[1:, 3:] * x[:-1, 3:]).sum(1) < 0, -1, 1)))[:, None]
        turn = _between(clock, x[:, 3:], fine)
        pos[i] = _between(clock, x[:, :3], fine) - [0, 0, up[i]]
        quat[i] = turn / np.linalg.norm(turn, axis=1, keepdims=True)
    beside = {i: x[0] - scene.soft0[i] for i, x in filling.items()}
    soft = {i: _between(clock, np.asarray(x) - beside[i], slow).astype(np.float32) for i, x in filling.items()}
    moved = {}
    for i, start in scene.cover0.items():
        x = np.asarray(cover[i])[:, : len(start)]  # the nodes as they were given
        moved[i] = _between(clock, x - x[0], slow).astype(np.float32)
    touch = {i: min((t for pair, t in first.items() if i in pair), default=end) for i in scene.cover0}
    spread = lambda x: [round(1e3 * float(q), 2) for q in np.quantile(np.linalg.norm(x, axis=1), (0.5, 0.95, 1))]
    note = {
        "unsolved_share": round(unsolved / len(tries), 4), "newton_steps": round(float(np.mean(tries)), 2), "steps": len(tries),
        "seconds_per_step": {length: [many, round(spent / many, 3)] for length, (many, spent) in worked.items()},
        # mm, half of the nodes, 95 of 100 and the farthest one. A pillow that stands still has next to nothing in the second
        "start_beside_mm": {i: spread(x) for i, x in beside.items()},
        "moved_before_the_touch_mm": {i: spread(_until(cover[i], clock, t)) for i, t in touch.items()},
        "started_higher_mm": {i: round(1e3 * v, 2) for i, v in up.items()},
        "carried_by": carried, "left": left, "last_touch_s": last, "ended_s": round(end, 3),
        "deepest_overlap_mm": round(1e3 * max(overlap), 2), "smallest_cell": round(min(squeeze), 4),
    }  # fmt: skip
    kept = dataclasses.asdict(settings) | note | {
        "dt": [[float(a), float(b)] for a, b in schedule], "integrator": "backward euler, driven by fall.steps",
        "support": "as given" if scene.support else "endless", "left_out": ["restitution", "touch between the covers of two pillows"],
    }  # fmt: skip
    roll = Rollout(
        fine, pos, quat, np.interp(fine, looked, overlap), [{"t": t, "a": a, "b": b} for (a, b), t in first.items()],
        f"{NAME}@{VERSION}", kept, soft_t=slow, soft=soft, cover={i: (scene.cover0[i] + x).astype(np.float32) for i, x in moved.items()},
        unloaded={i: x[0] for i, x in shapes.items()}, squeeze=_between(clock, np.asarray(squeeze), fine),
    )  # fmt: skip
    return roll, moved, note


def _speeds(before: np.ndarray, after: np.ndarray, dt: float) -> tuple[float, float]:
    """m/s and rad/s between two states [place, quaternion]."""
    angle = float(geom.quat_angle(before[None, 3:], after[None, 3:])[0])
    return float(np.linalg.norm(after[:3] - before[:3])) / dt, angle / dt


def _beside(state: np.ndarray, covers: Sequence[np.ndarray]) -> bool:
    """Whether the middle of a thing is not over any pillow."""
    return min(float(np.linalg.norm(x[:, :2] - state[:2], axis=1).min()) for x in covers) > OFF


def _until(places: Sequence[np.ndarray], clock: np.ndarray, touched: float) -> np.ndarray:
    """(N, 3) m: how far every node has gone from the start when something touches it."""
    k = max(int(np.searchsorted(clock, touched)) - 1, 0)
    return np.asarray(places[k]) - places[0]
