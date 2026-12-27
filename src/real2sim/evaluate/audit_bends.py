"""Ways to a good score with a soft thing that are no simulation, one check for each. `audit.py` has those for rigid things and calls these.

A soft thing hides more: nodes that follow the video, a node that somebody holds, a hand that knows where the weight has to end, a weight
that is led along its measured way. Every check answers with a `Finding`, as there.
"""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from ..contract import Assets, Camera, Clip, Frames, Params, Poses, Rollout, Scene, geom
from . import bends, seam
from .audit_finding import Finding
from .motion import soft_tables

HAND_MM = 2.0  # how far the upper end of a rope may be from where its rule puts it
TAUT_MM, BAND = (
    2.0,
    0.05,
)  # a rope that carries is as long as it is; a band pulls by its length, to this share of the weight
GIVE = 5e-3  # m that a strap which is no band gets longer under the whole weight
SWING = (
    1.0,
    2.0,
)  # px at 640 and deg between a parked run and a pendulum: nothing brakes a turn about the rope, so that drifts
PULL = 0.02  # of the weight: so well gravity, rope and the push of the pillow explain how the weight moves
START = (
    2.0,
    0.5,
    5.0,
)  # mm, deg, mm/s and deg/s between the scene and one built again from the frames before the contact
STILL, MOVING = (
    1e-5,
    1e-3,
)  # m: a node that moves less than the first, in a thing whose nodes move more than the second, is held
SHAPE_MM = 1.0  # between the nodes at the start and the shape of the assets, both moved onto each other
CORD_PX = 1.0  # at 640 px width: the drawn cord from the simulated one


def is_result(scene: Scene, rollout: Rollout, assets: Assets) -> Finding:
    """A weight led along its measured way, to ask the engine for a force. That is a question to an engine and never a result."""
    roles = {a.id: a.role for a in assets.items}
    led = sorted(i for i, role in scene.roles.items() if role == "driver" and roles.get(i, "driver") != "driver")
    if led:
        return Finding(
            False, f"{', '.join(led)} is led as a driver and is none: this run asks for a force, it shows no result"
        )
    if asked := sorted(i for i in rollout.driver_force if roles.get(i) != "driver"):
        return Finding(
            False, f"the rollout holds the force on {', '.join(asked)}: it asks for a force, it shows no result"
        )
    return Finding(True, "nothing that moves by itself is led")


def led_hands(scene: Scene, rollout: Rollout, params: Params) -> list[str]:
    """What the report has to say of hands that lay something down: from the first touch on they are no outside drivers any more."""
    said = []
    for i, clock in scene.driver_t.items():
        leads = params.values.get(f"/drivers/{i}:leads")
        if leads is None or not leads.value:
            continue
        held = {i, *(name for name, what in scene.soft.items() if i in what.patches)}
        touches = [c["t"] for c in rollout.contacts if len(held & {c["a"], c["b"]}) == 1]
        if not touches:
            said.append(f"the hand {i} would be led sideways by what it holds, but that never touches anything")
            continue
        way = np.stack([np.interp(rollout.t, clock, x) for x in scene.driver_pos[i].T], 1)
        off = 1e3 * float(np.linalg.norm((rollout.pos[i] - way)[:, :2], axis=1).max())
        said.append(
            f"the hand {i} is an outside driver only until its first touch, at {min(touches):.2f} s. From then on what it lays down leads "
            f"it sideways, {leads.value:g} m/s for every newton, by up to {off:.0f} mm from its own way, and it slows down before it arrives"
        )
    return said


def nobody_holds(scene: Scene, rollout: Rollout) -> Finding:
    """Nodes that stay in place while the thing around them moves."""
    held: dict[str, int] = {}
    for i, table, nodes in soft_tables(rollout):
        moved = np.linalg.norm(nodes - nodes[0], axis=-1).max(0)
        free = nodes[0][:, 2] > nodes[0][:, 2].min() + 5e-3  # cloth that lies on the table may stand still
        if np.median(moved) > MOVING and (n := int(((moved < STILL) & free).sum())):
            held[i if table == "soft" else f"{i}'s {table}"] = n
    used = {(r.body, r.patch) for r in scene.ropes}
    loose = sorted(f"{i}/{name}" for i, s in scene.soft.items() for name in s.patches if (i, name) not in used)
    said = (
        f"{', '.join(f'{n} nodes of {i}' for i, n in held.items())} never move"
        if held
        else "every node above the table moves"
    )
    return Finding(not held, said + (f"; patches that no rope holds: {', '.join(loose)}" if loose else ""))


def _weight(rope_body: str, params: Params, assets: Assets) -> float:
    """N, of what hangs on a rope."""
    name = f"/objects/{rope_body}:density"
    return (params.get(name) if name in params.values else 1000.0) * assets.get(rope_body).volume * bends.G


def rope_pulls_as_it_is(scene: Scene, rollout: Rollout, params: Params, assets: Assets) -> Finding:
    """A weight that is moved by something else than the rope it hangs on: the ends of a rope that carries are as far apart as it is long, and
    those of a rubber band say how hard it pulls."""
    worst, said = 0.0, []
    for rope in scene.ropes:
        top, low = rollout.rope_top[rope.id], rollout.rope_low[rope.id]
        far, share = np.linalg.norm(top - low, axis=1), rollout.rope_pull[rope.id] / _weight(rope.body, params, assets)
        if rope.stretch > 1:
            own = params.values.get(f"/ropes/{rope.id}:stretch")
            band = replace(rope, stretch=own.value) if own else rope
            off = max(abs(band.pull(a, b) - s) for a, b, s in zip(top[::8], low[::8], share[::8]))
            said.append(f"{rope.id} pulls as its length says, to {off:.1%} of the weight")
            worst = max(worst, off / BAND)
        else:
            carries = share > 0.05
            off = 1e3 * max(float(np.abs(far - far[0])[carries].max(initial=0)), float((far - far[0]).max()))
            said.append(f"{rope.id} keeps its length to {off:.1f} mm while it carries")
            worst = max(worst, off / TAUT_MM)
    return Finding(worst <= 1, "; ".join(said), {"rope_off_share_of_limit": worst})


def forces_explain(scene: Scene, rollout: Rollout, params: Params, assets: Assets) -> Finding:
    """A weight that goes along a way of its own, or without gravity. Before its first contact gravity and rope alone move it, and
    from then on the rest is a push upwards, because a pillow does not pull."""
    worst_free, worst_pull = 0.0, 0.0
    for rope in scene.ropes:
        if rope.body not in rollout.pos:
            continue
        t, step = rollout.t, float(rollout.t[1] - rollout.t[0])
        over = 2 * round(0.05 / step) + 1
        up = savgol_filter(rollout.pos[rope.body][:, 2], over, 2, deriv=2, delta=step) / bends.G
        along = rollout.rope_top[rope.id] - rollout.rope_low[rope.id]
        weight = _weight(rope.body, params, assets)
        lifted = (
            savgol_filter(rollout.rope_pull[rope.id] * along[:, 2] / np.linalg.norm(along, axis=1), over, 0) / weight
        )
        push = 1 + up - lifted
        touch = min((c["t"] for c in rollout.contacts if rope.body in (c["a"], c["b"])), default=np.inf)
        inside = slice(over, -over)
        free = np.abs(push[inside][t[inside] < touch - 0.1])
        worst_free = max(worst_free, float(free.max(initial=0)))
        worst_pull = max(worst_pull, float(-push[inside][t[inside] > touch + 0.1].min(initial=0)))
    said = f"before the contact gravity and rope explain the way to {worst_free:.1%} of the weight; after it nothing pulls down by more than {worst_pull:.1%}"
    return Finding(
        max(worst_free, worst_pull) <= PULL, said, {"unexplained_share": worst_free, "pulled_down_share": worst_pull}
    )


def hand_keeps_its_rule(scene: Scene, rollout: Rollout, params: Params, assets: Assets) -> Finding:
    """A rope whose upper end goes where the result needs it. The rule knows the measured way before the contact, one speed, and how
    much the rope carries; the recorded pull has to give the recorded way. The rule goes by the plain mean of that pull over the last
    0.1 s. An engine that lets the mean fade with that time instead has not read the contract, but it hides nothing."""
    plain, fading = {}, {}
    for rope in scene.ropes:
        own = params.values.get(f"/ropes/{rope.id}:let_go")
        rope = replace(rope, let_go=own.value) if own else rope
        step = max(float(rollout.settings.get("dt") or 0), float(rollout.t[1] - rollout.t[0]))
        t = rollout.t[0] + np.arange(int((rollout.t[-1] - rollout.t[0]) / step + 1e-6) + 1) * step
        share = np.interp(t, rollout.t, rollout.rope_pull[rope.id]) / _weight(rope.body, params, assets)
        there = np.stack([np.interp(t, rollout.t, x) for x in rollout.rope_top[rope.id].T], 1)
        touch = min((c["t"] for c in rollout.contacts if rope.body in (c["a"], c["b"])), default=np.inf)
        for table, felt in zip((plain, fading), _smoothed(share, step)):
            top, far = there[0], 0.0
            for k in range(len(t) - 1):
                top = rope.next(top, float(t[k]), step, float(felt[k]), bool(t[k] < touch))
                far = max(far, 1e3 * float(np.linalg.norm(top - there[k + 1])))
            table[rope.id] = far
    if not plain:
        return Finding(True, "nothing hangs on a rope")
    worst, other = max(plain.values()), max(fading.values())
    numbers = {f"{i}/hand_off_mm": mm for i, mm in plain.items()}
    numbers |= {f"{i}/hand_off_fading_mm": mm for i, mm in fading.items()}
    if worst > HAND_MM >= other:
        said = (
            f"the hand follows another smoothing than the contract, {worst:.1f} mm at most, and no short cut: with a mean that fades with "
            f"0.1 s instead of the plain one its rule and the recorded pull put it {other:.1f} mm away"
        )
        return Finding(True, said, numbers)
    said = f"the hand is at most {worst:.1f} mm from where its rule and the recorded pull put it"
    return Finding(worst <= HAND_MM, said, numbers)


def _smoothed(share: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """What the hand feels at the start of each step, from the pulls before it: their mean over 0.1 s, and one that fades with that
    time. At first the rope carries the whole thing."""
    count = max(1, round(0.1 / step))
    total = np.cumsum(np.r_[0.0, np.ones(count), share])
    fading = np.ones(len(share) + 1)
    for k, now in enumerate(share):
        fading[k + 1] = fading[k] + (now - fading[k]) * step / 0.1
    return (total[count:] - total[:-count])[: len(share)] / count, fading[:-1]


def pendulum(
    scene: Scene, params: Params, assets: Assets, body: str, hz: float = 960.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """t, pos and quat of a rigid thing that swings and turns on its rope while the hand stands still, by gravity and rope alone. No engine."""
    import mujoco

    rope = next(r for r in scene.ropes if r.body == body)
    model = mujoco.MjModel.from_xml_path(str(scene.xml)).body(body)
    weight = _weight(body, params, assets)
    mass, middle = weight / bends.G, np.array(model.ipos)
    axes = geom.quat_to_mat(np.array(model.iquat))
    inertia = axes @ np.diag(model.inertia * mass / model.mass[0]) @ axes.T
    quat, top, step = np.array(scene.quat0[body], float), rope.upper(scene.t0), 1 / hz
    pos = np.asarray(scene.pos0[body], float) + geom.quat_to_mat(quat) @ middle
    speed, spin = np.zeros(3), np.zeros(3)  # the spin in the body's own axes
    arm = np.asarray(rope.point, float) - middle
    long = float(np.linalg.norm(top - pos - geom.quat_to_mat(quat) @ arm)) - GIVE
    count = round(scene.duration * hz) + 1
    places, turns = np.empty((count, 3)), np.empty((count, 4))
    for k in range(count):
        turn = geom.quat_to_mat(quat)
        places[k], turns[k] = pos - turn @ middle, quat
        low = pos + turn @ arm
        far = float(np.linalg.norm(top - low))
        along = (top - low) / far
        longer = -float((speed + turn @ np.cross(spin, arm)) @ along)
        if rope.stretch > 1:
            share = rope.pull(top, low, longer)
        else:  # it gives a little, as the engines let it
            share = max(0.0, (far - long) / GIVE + 0.5 * longer / np.sqrt(GIVE * bends.G))
        force = weight * share * along
        back = rope.twist(weight * share, far, rope.turned(scene.quat0[body], quat)) * along
        speed = speed + step * (force / mass - np.array([0, 0, bends.G]))
        torque = np.cross(arm, turn.T @ force) + turn.T @ back - np.cross(spin, inertia @ spin)
        spin = spin + step * np.linalg.solve(inertia, torque)
        pos = pos + step * speed
        quat = geom.quat_mul(quat, geom.rotvec_to_quat(step * spin))
        quat = quat / np.linalg.norm(quat)
    return scene.t0 + np.arange(count) * step, places, turns


def swings_freely(scene: Scene, rollout: Rollout, params: Params, assets: Assets, camera: Camera) -> Finding:
    """What a run with the parked `scene` shows of the things that hang: they start in their measured lean, so they swing, but only as a
    pendulum does."""
    px, deg, own = 0.0, 0.0, 0.0
    for body in (r.body for r in scene.ropes if r.point is not None):
        t, places, turns = pendulum(scene, params, assets, body)
        touch = min((c["t"] for c in rollout.contacts if body in (c["a"], c["b"])), default=np.inf)
        clock = rollout.t[rollout.t < touch]
        near = np.clip(np.searchsorted(t, clock - 1e-9), 0, len(t) - 1)
        pos, quat = rollout.at(body, clock)
        free, seen, first = (camera.project(x)[0] for x in (places[near], pos, places[:1]))
        wide = bends.WIDTH / camera.size[0]
        px = max(px, float(np.linalg.norm(free - seen, axis=1).max()) * wide)
        own = max(own, float(np.linalg.norm(free - first, axis=1).max()) * wide)
        deg = max(deg, float(np.degrees(geom.quat_angle(turns[near], quat).max())))
    said = f"what hangs swings by {own:.2g} px and is at most {px:.2g} px and {deg:.2g} deg from a free pendulum"
    return Finding(px <= SWING[0] and deg <= SWING[1], said, {"pendulum_px": px, "pendulum_deg": deg, "swing_px": own})


def built_from_the_start(scene: Scene, camera: Camera, assets: Assets, poses: Poses, rope_frames: list[int]) -> Finding:
    """A start that knows how it ends: the scene is built again from the poses up to the last frame before the contact."""
    from ..scene.build import scene as build

    cut = poses.frames <= rope_frames[1]
    known = replace(
        poses, frames=poses.frames[cut], t=poses.t[cut],
        **{name: {i: x[cut] for i, x in getattr(poses, name).items()} for name in ("pos", "quat", "info", "state")},
    )  # fmt: skip
    rope = scene.ropes[0]
    long = rope.length or float(np.linalg.norm(rope.upper(scene.t0) - scene.held(rope)))
    with tempfile.TemporaryDirectory() as folder:
        made, _ = build(
            camera,
            assets,
            known,
            Path(folder),
            scene.t0,
            scene.record_hz,
            scene.soft_hz,
            None,
            rope_frames,
            long,
            rope.stretch,
            rope.width,
        )
    mm = [np.linalg.norm(made.pos0[i] - scene.pos0[i]) for i in scene.pos0]
    for ours, theirs in ((made.soft0, scene.soft0), (made.cover0, scene.cover0)):
        mm += [np.linalg.norm(ours[i] - theirs[i], axis=1).max() for i in theirs]
    mm += [np.linalg.norm(np.subtract(a.upper(scene.t0), b.upper(scene.t0))) for a, b in zip(made.ropes, scene.ropes)]
    deg = [np.degrees(geom.quat_angle(made.quat0[i], scene.quat0[i])) for i in scene.quat0]
    fast = [1e3 * np.linalg.norm(made.linvel0[i] - scene.linvel0[i]) for i in scene.linvel0]
    fast += [np.degrees(np.linalg.norm(made.angvel0[i] - scene.angvel0[i])) for i in scene.angvel0]
    fast += [1e3 * abs(a.speed - b.speed) for a, b in zip(made.ropes, scene.ropes)]
    found = 1e3 * float(max(mm)), float(max(deg)), float(max(fast))
    said = f"built again from frames up to {rope_frames[1]}: {found[0]:.2g} mm, {found[1]:.2g} deg and {found[2]:.2g} mm/s or deg/s away"
    numbers = dict(zip(("rebuilt_mm", "rebuilt_deg", "rebuilt_speed"), found))
    return Finding(all(f <= limit for f, limit in zip(found, START)), said, numbers)


def starts_as_shaped(scene: Scene, assets: Assets) -> Finding:
    """Nodes that were bent on their way from the shape to the scene, or a cover that was moved against its filling."""
    off = {}
    for i, nodes in scene.soft0.items():
        a, b = (
            np.concatenate([x, c[i]]) if i in c else x
            for x, c in ((assets.nodes[i], assets.cover_nodes), (nodes, scene.cover0))
        )
        a, b = a - a.mean(0), b - b.mean(0)
        u, _, v = np.linalg.svd(a.T @ b)
        turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v
        off[i] = 1e3 * float(np.linalg.norm(a @ turn - b, axis=1).max())
    said = (
        f"at the start every node lies within {max(off.values()):.2g} mm of the shape in the assets, moved as a whole"
    )
    return Finding(max(off.values()) <= SHAPE_MM, said, {f"{i}/start_off_mm": mm for i, mm in off.items()})


def fit_saw(params: Params, until: int) -> Finding:
    """A fit that has seen the frames on which it is tested."""
    last = params.fit.get("last_frame")
    if last is None:
        return Finding(None, "the params do not say which frame their fit saw last (`fit.last_frame`)")
    return Finding(
        last <= until,
        f"the fit saw frames up to {last}, the test begins after {until}",
        {"fit_last_frame": float(last)},
    )


def drawn_cord(have: dict, file: str) -> Finding:
    """`cord_where_simulated` from the inputs of the audit."""
    from .video import moments_of

    rollout, scene, assets, camera = (have[name] for name in ("rollout", "scene", "assets", "camera"))
    weight, thing, rope = bends.who(rollout, scene, "")
    rules = bends.Rules.read(file)
    film = bends.Film(rules, have["clip"], have["masks"], have["poses"], camera, thing, weight)
    run = bends.Run(rollout, film, bends.Look(assets, camera, film.columns, thing, weight, rope))
    return cord_where_simulated(
        have["frames"], moments_of(have["clip"], have["frames"], rules.crop), have["clip"], film, run
    )


def cord_where_simulated(frames: Frames, rows: np.ndarray, clip: Clip, film: bends.Film, run: bends.Run) -> Finding:
    """A renderer that draws the film's pillow. The cord is found in the drawn pictures by the code that finds it in the film."""
    shown = np.flatnonzero(rows > film.contact + 5)
    if not len(shown):
        return Finding(None, "no drawn frame shows the pillow after the contact")
    ours, theirs = [], []
    for k in shown[np.unique(np.linspace(0, len(shown) - 1, 5).astype(int))]:
        state = run.look.state(run.rollout, float(clip.t[rows[k]]))
        seen = seam.in_picture(frames.read(int(k), int(k) + 1)[0][:, : film.columns].astype(np.float32), state.mask)
        real = film.state([int(rows[k])]).cord
        if np.isfinite(seen).mean() < 0.5:
            return Finding(None, "the cord cannot be found in the drawn frames")
        for table, line in ((ours, state.cord), (theirs, real)):
            table.append(float(np.median(seam.both_ways(seen, line)) * bends.WIDTH / film.camera.size[0]))
    said = f"the drawn cord lies {np.median(ours):.2f} px from the simulated one and {np.median(theirs):.2f} px from the film's"
    numbers = {"cord_from_simulation_px": float(np.median(ours)), "cord_from_film_px": float(np.median(theirs))}
    return Finding(max(ours) <= CORD_PX, said, numbers)
