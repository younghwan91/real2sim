"""What happens when things fall on pillows: one free run with the best numbers, and many with numbers and starts drawn from their doubts.

    for draw in draws(...):
        did = one(scene, params, camera, readout, draw, by_litre, how)

Nothing in here looks at the clip.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.stats import norm, qmc

from ..contract import Camera, Params, Quantity, Refused, Scene, geom

FULLEST = 2.5  # sigma: no pillow is taken to hold more or less than this


def draws(
    params: Params,
    start: Mapping[str, Sequence[float]],
    things: Sequence[str],
    litres: tuple[float, float],
    count: int,
    seed: int,
    middle: Mapping[str, float] | None = None,
    material: Sequence[Mapping[str, Any]] = (),
) -> list[dict[str, Any]]:
    """`count` sets of numbers, spread evenly over all doubts at once (a scrambled Sobol sequence), and before them the best guess.

    `start` {what: sigma per axis} for each falling thing. `middle` and `material` are numbers that somebody else has drawn, see `material`:
    the best guess of them, and one row for each run, which then stand in place of those of the same names. Rows of a set that ends in
    `_only` ask what one thing does alone: in their runs everything else is at its best."""
    fixed = set(middle or ()) | {n for m in material for n in m["values"]}
    names = [n for n, q in params.values.items() if q.sigma > 0 and n not in fixed]
    axes = [(i, what, k) for i in things for what, sigma in start.items() for k in range(len(sigma))]
    wide = 1 + len(names) + len(axes)
    u = qmc.Sobol(wide, seed=seed).random(max(2 ** int(np.ceil(np.log2(max(count, 1)))), 1))[:count]
    out = []
    for n, row in enumerate(np.concatenate([np.full((1, wide), 0.5), np.clip(u, 1e-4, 1 - 1e-4)])):
        plain = {"set": "drawn" if n else "best", "values": middle or {}}
        drawn = material[(n - 1) % len(material)] if material and n else plain
        z = [0.0] * wide if drawn["set"].endswith("_only") else norm.ppf(row).tolist()
        more = float(np.clip(z.pop(0), -FULLEST, FULLEST) * litres[1])
        values: dict[str, float] = {}
        moved: dict[str, dict[str, list[float]]] = {i: {} for i in things}
        for name in names:
            q, by = params.values[name], z.pop(0)
            x = q.value * np.exp(q.sigma * by) if q.log else q.value + q.sigma * by
            values[name] = float(np.clip(x, q.lo, q.hi))
        for i, what, k in axes:
            moved[i].setdefault(what, [0.0] * len(start[what]))[k] = float(start[what][k] * z.pop(0))
        out.append({"set": drawn["set"], "litres_more": more, "values": values | dict(drawn["values"]), "start": moved})
    return out


def material(
    table: Mapping[str, Any], take: Mapping[str, int], alike: Sequence[str]
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """The numbers of a material that somebody else has drawn: the middle of the first set, and rows of `take` {set: how many}, each with
    the set it is from. `table`: {names, fixed, sets: {set: rows}, ...} with the names of the contract. What it says of one thing holds
    for all things in `alike`, which are of the same make."""

    def row(values: Sequence[float]) -> dict[str, float]:
        numbers = dict(table["fixed"]) | dict(zip(table["names"], values))
        own = {n: x for n, x in numbers.items() if n.startswith("/objects/")}
        others = {f"/objects/{i}:{n.partition(':')[2]}": x for n, x in own.items() for i in alike}
        return {n: float(x) for n, x in (numbers | others).items()}

    if lost := [name for name, count in take.items() if count > len(table["sets"].get(name, []))]:
        raise Refused("too_few_draws", f"the table has not enough rows of {', '.join(lost)}")
    sets = table["sets"]
    rows = [{"set": name, "values": row(x)} for name, count in take.items() for x in sets[name][:count]]
    return row(sets["middle"][0]), rows


def begin(scene: Scene, draw: Mapping[str, Any], by_litre: Mapping[str, np.ndarray]) -> Scene:
    """The first state of one draw. A fuller pillow is higher: camera, pillows and what falls move together."""
    more = draw["litres_more"]
    soft0 = {i: x + more * by_litre.get(f"nodes/{i}", 0.0) for i, x in scene.soft0.items()}
    cover0 = {i: x + more * by_litre.get(f"cover/{i}", 0.0) for i, x in scene.cover0.items()}
    pos, quat, vel, spin = (dict(x) for x in (scene.pos0, scene.quat0, scene.linvel0, scene.angvel0))
    for i in pos:
        by = draw["start"].get(i, {})
        turn = np.array(by.get("turn", [0.0] * 3)) + more * by_litre.get(f"turn/{i}", np.zeros(3))
        pos[i] = pos[i] + more * by_litre.get(f"place/{i}", 0.0) + by.get("place", 0.0)
        vel[i] = vel[i] + more * by_litre.get(f"speed/{i}", 0.0) + by.get("speed", 0.0)
        quat[i] = geom.quat_mul(geom.rotvec_to_quat(turn), quat[i])
        spin[i] = spin[i] + by.get("spin", 0.0)
    return dataclasses.replace(scene, soft0=soft0, cover0=cover0, pos0=pos, quat0=quat, linvel0=vel, angvel0=spin)


def one(
    scene: Scene,
    params: Params,
    camera: Camera,
    readout: float,
    draw: Mapping[str, Any],
    by_litre: Mapping[str, np.ndarray],
    how: Mapping[str, Any],
) -> dict[str, Any]:
    """One free run with the numbers of `draw`. `how`: `flies_until` (s, nothing touches before it), `schedule` of the steps, `settings` of
    the adapter, `settle` (see `steps.at_rest`), `frames` of the outlines, `keep` the whole rollout, `halved_until` (s: once more with
    half the steps up to there, or None), `alone_until` (s: once more up to there with nothing that falls on the pillows, or None).

    Returns `told` (`told.tell`), `halved` and `alone` if they were asked for, `ways` of the falling things, `solver`, `seconds`, and `rollout` when it is kept. A run in which the engine
    gives up, or whatever else goes wrong, has only `gave_up` and `seconds`: it is counted and does not take the others with it."""
    began = time.perf_counter()
    try:
        out = _run(scene, params, camera, readout, draw, by_litre, how)
    except Exception as error:  # noqa: BLE001 - the reason is told, and the other runs go on
        out = {"gave_up": f"{type(error).__name__}: {error}"[:400]}
    return out | {"seconds": round(time.perf_counter() - began, 1)}


def _run(
    scene: Scene, params: Params, camera: Camera, readout: float, draw: Mapping[str, Any], by_litre: Mapping[str, np.ndarray],
    how: Mapping[str, Any],
) -> dict[str, Any]:  # fmt: skip
    from . import steps, told

    drawn = dict(params.values)
    for name, x in draw["values"].items():
        q = drawn.get(name) or Quantity(x, "", 0.0, x, x, "estimated", "drawn with the material")
        drawn[name] = dataclasses.replace(q, value=x, lo=min(q.lo, x), hi=max(q.hi, x))
    numbers, schedule = Params(drawn), how["schedule"]
    first = steps.flown(begin(scene, draw, by_litre), how["flies_until"])
    if not how["keep"]:  # a sample for each frame is enough to tell what it did
        first = dataclasses.replace(first, soft_hz=float(round(1 / np.diff(camera.t).mean())))
    dt = min(step for _, step in schedule)
    values, settings, asked = steps.numbers(first, numbers, how["settings"], dt)
    clock = [time.perf_counter()]
    found = steps.at_rest(first, values, settings, how.get("settle"))
    clock.append(time.perf_counter())
    roll, moved, solver = steps.run(first, values, settings, found, schedule)
    clock.append(time.perf_counter())
    tell = lambda r, m, s: told.tell(first, r, m, s, camera, readout, how["frames"])
    out = {"told": tell(roll, moved, solver), "solver": solver | {"loss_asked": asked}}
    ways = {k: {i: x[::4].astype(np.float32) for i, x in getattr(roll, k).items()} for k in ("pos", "quat")}
    out |= {
        "ways": {"t": roll.t[::4], **ways},
        "search_s": round(clock[1] - clock[0], 1),
        "run_s": round(clock[2] - clock[1], 1),
    }
    # What follows are checks of the run above. Whatever happens to them, that run is done
    if how.get("halved_until"):  # does it hang on the step?
        half = [[min(until, how["halved_until"]), step / 2] for until, step in schedule]
        try:
            finer, own, _ = steps.numbers(first, numbers, how["settings"], dt / 2)
            out["halved"] = tell(*steps.run(first, finer, own, found, half))["numbers"]
        except Exception as error:  # noqa: BLE001
            out["check_gave_up"] = f"{type(error).__name__}: {error}"[:400]
    if how.get("alone_until"):  # what do the pillows do when nothing falls on them?
        away = dataclasses.replace(first, pos0={i: x + [5.0, 0, 0] for i, x in first.pos0.items()})
        cut = [[min(until, how["alone_until"]), step] for until, step in schedule]
        try:
            still, crept, _ = steps.run(away, values, settings, found, cut, True)
            out["alone"] = told.sinks(first, still, crept, camera, how["frames"])
        except Exception as error:  # noqa: BLE001
            out["check_gave_up"] = f"{type(error).__name__}: {error}"[:400]
    return out | ({"rollout": roll} if how["keep"] else {})
