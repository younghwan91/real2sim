"""What `world.World` launches around Newton's solver in every step. Container only."""

from __future__ import annotations

import numpy as np

from ...contract import Rope, Scene, geom
from . import newton_kernels
from .geometry import between, one_side

newton_kernels.install()
import warp as wp
from newton import Contacts
from newton.solvers import SolverVBD

GIVE = 2e-3  # m, what a strap that is no rubber band stretches when it carries the whole thing

# --- the solver ------------------------------------------------------------------------------------


@wp.kernel
def first_guess(
    dt: float,
    gravity: wp.array[wp.vec3],
    world: wp.array[wp.int32],
    x: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    before: wp.array[wp.vec3],
    inv_mass: wp.array[float],
    force: wp.array[wp.vec3],
    inertia: wp.array[wp.vec3],
    way: wp.array[wp.vec3],
):
    i = wp.tid()
    if inv_mass[i] == 0.0:
        inertia[i] = x[i]
        way[i] = wp.vec3(0.0)
        return
    a = gravity[world[i]] + force[i] * inv_mass[i]
    inertia[i] = x[i] + dt * v[i] + dt * dt * a
    share = wp.clamp(wp.dot(v[i] - before[i], a) / (dt * wp.max(wp.length_sq(a), 1.0e-12)), 0.0, 1.0)
    way[i] = dt * v[i] + dt * dt * share * a


@wp.kernel
def calm(share: float, v: wp.array[wp.vec3]):
    i = wp.tid()
    v[i] = share * v[i]


class Solver(SolverVBD):
    """`SolverVBD` with another first guess. As shipped every step begins from free fall, and with few sweeps a stiff
    thing keeps a part of that fall: a beam sagged a hundred times too far. Here a node begins with the share of
    gravity that it really followed in the step before, so that what stands still stays so after any number of sweeps
    (adaptive initialisation, Chen et al. 2024, Vertex Block Descent)."""

    def __init__(self, model, **options) -> None:
        super().__init__(model, **options)
        self.before = wp.zeros_like(model.particle_qd)

    def _initialize_particles(self, state_in, state_out, contacts, dt) -> None:
        m = self.model
        if m.particle_count == 0:
            return
        wp.launch(
            first_guess, dim=m.particle_count, device=self.device,
            inputs=[dt, m.gravity, m.particle_world, state_in.particle_q, state_in.particle_qd, self.before]
            + [m.particle_inv_mass, state_in.particle_f],
            outputs=[self.inertia, self.particle_displacements],
        )  # fmt: skip
        wp.copy(self.before, state_in.particle_qd)
        self._penetration_free_truncation(state_in, contacts)


class Touch:
    """Contacts of nodes with rigid shapes: Newton's own kernel without its machinery for body against body."""

    def __init__(self, model, pairs: np.ndarray, kernel, reach: float = 0.004) -> None:
        self.model, self.kernel, self.reach = model, kernel, reach
        self.pairs = wp.array(pairs.astype(np.int32), dtype=wp.vec2i, device=model.device)
        self.contacts = Contacts(0, len(pairs), device=model.device)

    def find(self, state) -> Contacts:
        m, c = self.model, self.contacts
        c.soft_contact_count.zero_()
        wp.launch(
            self.kernel, dim=len(self.pairs), device=m.device,
            inputs=[self.pairs, state.particle_q, m.particle_radius, m.particle_flags, m.particle_world, state.body_q]
            + [m.shape_transform, m.shape_body, m.shape_type, m.shape_scale, m.shape_source_ptr]
            + [m._shape_mesh_properties, m.shape_world, None, None, m.shape_gap, self.reach, m.shape_margin]
            + [len(self.pairs), m.shape_flags, m.shape_heightfield_index]
            + [m.heightfield_data, m.heightfield_elevations, False],
            outputs=[c.soft_contact_count, c.soft_contact_particle, c.soft_contact_indices, c.soft_contact_barycentric]
            + [c.soft_contact_shape, c.soft_contact_body_pos, c.soft_contact_body_vel, c.soft_contact_normal]
            + [c.soft_contact_tids],
        )  # fmt: skip
        return c


# --- the hand and the driver -----------------------------------------------------------------------


@wp.struct
class Strap:
    body: int
    point: wp.vec3  # where it holds the body, in the body's frame, from its centre of mass
    weight: float
    length: float  # m, unstretched; of a strap that is no band, less what it gives
    stiffness: float  # N/m, of a strap that is no band
    full: float  # of a band: l - 1/l^2 under the whole weight; 0: it is none
    damping: float  # N s/m
    speed: float
    start: float  # s after t0
    let_go: float
    drift: wp.vec3


@wp.kernel
def pull(
    s: Strap,
    dt: float,
    way_t: wp.array[float],
    way: wp.array[wp.vec3],
    touched: wp.array[wp.int32],
    clock: wp.array[wp.int32],
    q: wp.array[wp.transform],
    qd: wp.array[wp.spatial_vector],
    top: wp.array[wp.vec3],
    felt: wp.array[float],
    f: wp.array[wp.spatial_vector],
    low_out: wp.array[wp.vec3],
    top_out: wp.array[wp.vec3],
    pull_out: wp.array[float],
):
    """`contract.Rope`: the band pulls, then its upper end goes on for one step."""
    k = clock[0]
    now = float(k) * dt
    low = wp.transform_point(q[s.body], s.point)
    arm = low - wp.transform_get_translation(q[s.body])
    v = wp.spatial_top(qd[s.body]) + wp.cross(wp.spatial_bottom(qd[s.body]), arm)
    share = float(0.0)  # noqa: UP018 (Warp: this number changes in a loop)
    for i in range(felt.shape[0]):
        share += felt[i]
    share = share / float(felt.shape[0])
    move = wp.vec3(0.0)
    if now >= s.start:
        move = wp.vec3(0.0, 0.0, -s.speed * wp.clamp((share - s.let_go) / 0.15, 0.0, 1.0))
        if touched[s.body] == 0:
            move += s.drift
    elif way_t.shape[0] > 1:
        i = int(0)  # noqa: UP018, RUF046
        while i < way_t.shape[0] - 2 and way_t[i + 1] <= now:
            i += 1
        move = (way[i + 1] - way[i]) / (way_t[i + 1] - way_t[i])
    line = low - top[0]
    far = wp.length(line)
    e = line / far
    force = 0.0
    if far > s.length:
        force = s.stiffness * (far - s.length)
        if s.full > 0.0:
            l = far / s.length
            force = s.weight * (l - 1.0 / (l * l)) / s.full
        force = wp.max(0.0, force + s.damping * wp.dot(v - move, e))
    low_out[k] = low
    top_out[k] = top[0]
    pull_out[k] = force
    felt[k % felt.shape[0]] = force / s.weight
    top[0] = top[0] + move * dt
    f[s.body] = f[s.body] + wp.spatial_vector(-force * e, wp.cross(arm, -force * e))


class Hand:
    """One strap, the hand on it, and what both did."""

    def __init__(self, model, rope: Rope, scene: Scene, body: int, weight: float, count: int, dt: float) -> None:
        self.model, self.rope, self.dt = model, rope, dt
        self.first = np.asarray(rope.upper(scene.t0), float)
        far = float(np.linalg.norm(self.first - scene.held(rope)))
        s = self.strap = Strap()
        s.body, s.point, s.weight = body, wp.vec3(*map(float, rope.point)), weight
        if rope.stretch > 1:
            s.full, s.length = rope.stretch - rope.stretch**-2, rope.length / rope.stretch
            slope = weight * (1 + 2 / rope.stretch**3) / s.full / s.length
            s.damping = 2 * 0.01 * np.sqrt(slope * weight / geom.GRAVITY)
        else:
            s.full, s.length, s.stiffness = 0.0, far - GIVE, weight / GIVE
            s.damping = 0.4 * np.sqrt(s.stiffness * weight / geom.GRAVITY)
        s.speed, s.start, s.let_go = rope.speed, rope.start - scene.t0, rope.let_go
        s.drift = wp.vec3(*map(float, rope.drift), 0.0)
        way = np.asarray(rope.path, float).reshape(-1, 4)
        make = lambda x, kind: wp.array(x, dtype=kind, device=model.device)
        self.way_t, self.way = make(way[:, 0] - scene.t0, float), make(way[:, 1:], wp.vec3)
        self.top, self.felt = make(self.first[None], wp.vec3), make(np.ones(round(0.1 / dt)), float)
        self.low_out, self.top_out = (wp.zeros(count + 1, dtype=wp.vec3, device=model.device) for _ in range(2))
        self.pull_out = wp.zeros(count + 1, dtype=float, device=model.device)

    def act(self, state, clock: wp.array, touched: wp.array) -> None:
        wp.launch(
            pull, dim=1, device=self.model.device,
            inputs=[self.strap, self.dt, self.way_t, self.way, touched, clock, state.body_q, state.body_qd],
            outputs=[self.top, self.felt, state.body_f, self.low_out, self.top_out, self.pull_out],
        )  # fmt: skip

    def reset(self) -> None:
        self.top.assign(self.first[None].astype(np.float32))
        self.felt.fill_(1.0)

    def read(self) -> np.ndarray:
        """(T, 7) lower end, upper end, pull; what holds after the last step is what held before it."""
        out = np.concatenate([self.low_out.numpy(), self.top_out.numpy(), self.pull_out.numpy()[:, None]], 1)
        out[-1] = out[-2]
        return out.astype(float)


@wp.kernel
def lead(ways: wp.array2d[wp.transform], clock: wp.array[wp.int32], q: wp.array[wp.transform]):
    """A driver goes to where it is at the end of the step."""
    i = wp.tid()
    there = ways[clock[0] + 1, i]
    if wp.length_sq(wp.transform_get_rotation(there)) > 0.0:
        q[i] = there


def ways(model, scene: Scene, moving: list[str], times: np.ndarray) -> wp.array:
    """Where every driver is at every step; rows without a turn belong to bodies that go their own way."""
    out, when = np.zeros((len(times) + 1, len(moving), 7), np.float32), np.append(times, times[-1])
    for k, i in enumerate(moving):
        if scene.roles[i] == "driver":
            turn = between(scene.driver_t[i], one_side(scene.driver_quat[i]), when)
            turn /= np.linalg.norm(turn, axis=1, keepdims=True)
            out[:, k] = np.concatenate([between(scene.driver_t[i], scene.driver_pos[i], when), np.roll(turn, -1, 1)], 1)
    return wp.array(out, dtype=wp.transform, device=model.device)


# --- what is written down --------------------------------------------------------------------------


@wp.kernel
def look(
    count: wp.array[wp.int32],
    clock: wp.array[wp.int32],
    shape: wp.array[wp.int32],
    node: wp.array[wp.int32],
    point: wp.array[wp.vec3],
    normal: wp.array[wp.vec3],
    shape_body: wp.array[wp.int32],
    owner: wp.array[wp.int32],
    x: wp.array[wp.vec3],
    radius: wp.array[float],
    q: wp.array[wp.transform],
    touched: wp.array[wp.int32],
    first: wp.array2d[wp.int32],
    overlap: wp.array[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    at = point[i]
    body = shape_body[shape[i]]
    if body >= 0:
        at = wp.transform_point(q[body], at)
    far = wp.dot(x[node[i]] - at, normal[i])
    if far < radius[node[i]]:
        wp.atomic_min(first, owner[node[i]], shape[i], clock[0])
        wp.atomic_max(overlap, clock[0], -far)
        if body >= 0:
            touched[body] = 1


@wp.kernel
def keep(clock: wp.array[wp.int32], q: wp.array[wp.transform], poses: wp.array2d[wp.transform]):
    i = wp.tid()
    poses[clock[0], i] = q[i]


@wp.kernel
def tick(clock: wp.array[wp.int32]):
    clock[0] = clock[0] + 1


@wp.kernel
def add_up(
    count: wp.array[wp.int32],
    clock: wp.array[wp.int32],
    shape: wp.array[wp.int32],
    shape_body: wp.array[wp.int32],
    wrench: wp.array[wp.spatial_vector],
    total: wp.array2d[wp.vec3],
):
    i = wp.tid()
    if i < count[0] and shape_body[shape[i]] >= 0:
        wp.atomic_add(total, clock[0], shape_body[shape[i]], wp.spatial_top(wrench[i]))


class Notes:
    """Poses, overlap, first touches and forces of every step, on the card until the run is over."""

    def __init__(self, model, count: int, spans: list[list[int]], shapes: int) -> None:
        self.model, d, bodies = model, model.device, max(model.body_count, 1)
        owner = np.zeros(model.particle_count, np.int32)
        for k, (a, b) in enumerate(spans):
            owner[a:b] = k
        self.owner = wp.array(owner, device=d)
        self.clock = wp.zeros(1, dtype=wp.int32, device=d)
        self.touched = wp.zeros(bodies, dtype=wp.int32, device=d)
        self.poses = wp.zeros((count + 4, bodies), dtype=wp.transform, device=d)
        self.first = wp.full((len(spans), shapes), 2**30, dtype=wp.int32, device=d)
        self.overlap = wp.zeros(count + 4, dtype=float, device=d)
        self.force = wp.zeros((count + 4, bodies), dtype=wp.vec3, device=d)
        self.count = count

    def reset(self, state) -> None:
        """`state` is the first one."""
        for x in (self.clock, self.touched, self.poses, self.overlap, self.force):
            x.zero_()
        self.first.fill_(2**30)
        self._keep(state)

    def _keep(self, state) -> None:
        m = self.model
        if m.body_count:
            wp.launch(keep, dim=m.body_count, inputs=[self.clock, state.body_q], outputs=[self.poses], device=m.device)

    def before(self, state, c: Contacts) -> None:
        m = self.model
        wp.launch(
            look, dim=c.soft_contact_max, device=m.device,
            inputs=[c.soft_contact_count, self.clock, c.soft_contact_shape, c.soft_contact_particle]
            + [c.soft_contact_body_pos, c.soft_contact_normal, m.shape_body, self.owner]
            + [state.particle_q, m.particle_radius, state.body_q],
            outputs=[self.touched, self.first, self.overlap],
        )  # fmt: skip

    def after(self, state, c: Contacts, watched) -> None:
        m = self.model
        wp.launch(tick, dim=1, outputs=[self.clock], device=m.device)
        self._keep(state)
        if watched is not None:
            wp.launch(
                add_up, dim=c.soft_contact_max, device=m.device,
                inputs=[c.soft_contact_count, self.clock, c.soft_contact_shape, m.shape_body, watched.contact_f],
                outputs=[self.force],
            )  # fmt: skip

    def read(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self.count + 1
        overlap = np.maximum(self.overlap.numpy()[:n], 0).astype(float)
        return self.poses.numpy()[:n].astype(float), overlap, self.first.numpy(), self.force.numpy()[:n].astype(float)
