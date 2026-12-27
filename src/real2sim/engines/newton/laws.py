"""What a filling and a cloth push back with, for Newton's vertex block descent. Container only.

Newton 1.9.0 (Apache-2.0) has stable neo-Hookean cells and a neo-Hookean sheet, the same in every direction.
`newton_kernels.py` lets its two functions for cells and its one for sheets call these instead. Each gives the force
on one node, which is exact, and that node's 3x3 block, exact but for parts below 0, which are left out: a solver that
goes node by node needs no more.

- **Filling**, docs/contract.md: W = mu/2 (Ic - 3 - 2 ln J) + U(J) with -dU/dJ = la/n (J^-n - 1); for n = 0 that is
  -la ln J. Below a twentieth of its volume the energy goes on as a parabola, so that a cell never pushes with an
  endless force.
- **Slack cloth**: on triangles that are too coarse to show its wrinkles cloth pulls and does not push. Pulled one way
  it is a strip that is free to get narrower. 2 % of its stiffness against squeezing stay, so that its nodes are not
  lost.
- **Woven cloth**, docs/contract.md, is stiff along its two yarns and gives way between them, as in Baraff and Witkin
  1998. Newton has such triangles in its solver for cloth alone, `SolverStyle3D`, which knows no cells; its vertex
  block descent does not read their numbers.
"""

import warp as wp

LEAST = wp.constant(0.05)
NARROW = 0.3  # Poisson's ratio of cloth that is alike in all directions
LEFT = 0.02  # share of its stiffness with which slack cloth pushes
STEP, FINE = 4096.0, 16.0  # how the exponent travels in the damping, see `mix`


def mix(damping: float, exponent: float) -> float:
    """Newton hands three numbers of a cell to its kernels. The third carries damping and exponent: the exponent in
    steps of 1/16, the damping (Pa s, below 4096) to 0.06."""
    if not (0 <= damping < STEP and 0 <= exponent <= 10):
        raise ValueError(f"damping {damping} and exponent {exponent} cannot be handed over")
    return round(exponent * FINE) * STEP + max(damping, 0.0)


def sheet(pull: float, shear: float | None, damping: float, slack: bool) -> tuple[float, float, float]:
    """The three numbers of a triangle of cloth: its two Lame numbers and a damping in N s/m, or, when it is woven and
    has a `shear`, that, the pull of a yarn and the damping below 0. The second one below 0: slack."""
    one, two = pull / (2 * (1 + NARROW)), pull * NARROW / (1 - NARROW**2)
    if shear is not None:
        one, two, damping = shear, pull, -damping
    return one, -two if slack else two, damping


@wp.func
def unmix(mixed: float) -> wp.vec2:
    """Damping and exponent."""
    steps = wp.floor(mixed / STEP)
    return wp.vec2(mixed - steps * STEP, steps / FINE)


@wp.func
def filling(J: float, mu: float, la: float, exponent: float) -> wp.vec2:
    """First and second derivative by J of -mu ln J + U(J)."""
    small = wp.max(J, LEAST)
    turn = 1.0 / small
    power = 1.0
    pressure = float(-la * wp.log(small))
    if exponent > 0.0:
        power = wp.pow(turn, exponent)
        pressure = la * (power - 1.0) / exponent
    curve = (mu * turn + la * power) * turn
    return wp.vec2(-mu * turn - pressure + curve * (J - small), curve)


@wp.func
def slack_cloth(f0: wp.vec3, f1: wp.vec3, a0: float, a1: float, mu: float, la: float):
    """Force and block per area. f0, f1: columns of the deformation gradient; a0, a1: how they change with the node."""
    mixed = wp.dot(f0, f1)
    half = 0.5 * (wp.dot(f0, f0) + wp.dot(f1, f1))
    off = 0.5 * (wp.dot(f0, f0) - wp.dot(f1, f1))
    root = wp.sqrt(off * off + mixed * mixed)
    s1 = wp.sqrt(half + root)
    s2 = wp.sqrt(wp.max(half - root, 1.0e-6))
    turn = 0.0
    if root > 1.0e-9:
        turn = 0.5 * wp.atan2(mixed, off)
    c = wp.cos(turn)
    s = wp.sin(turn)
    b1 = c * a0 + s * a1
    b2 = c * a1 - s * a0
    u1 = (c * f0 + s * f1) / s1
    u2 = (c * f1 - s * f0) / s2
    e1 = s1 - 1.0
    e2 = s2 - 1.0
    whole = la + 2.0 * mu
    strip = 4.0 * mu * (la + mu) / whole
    narrow = la / whole
    left = LEFT * strip
    free = e2 + narrow * e1  # below 0: narrower than a strip that is pulled this far wants to be
    top = float(left)
    if e1 > 0.0:
        top = strip
    t1 = float(top * e1 + left * narrow * free)
    t2 = float(left * free)
    k11 = float(top + left * narrow * narrow)
    k12 = float(left * narrow)
    k22 = float(left)
    if free > 0.0 and e1 > 0.0:
        t1 = whole * e1 + la * e2
        t2 = whole * e2 + la * e1
        k11 = whole
        k12 = la
        k22 = whole
    flip = float(k11 - k12)
    if s1 - s2 > 1.0e-4:
        flip = wp.max((t1 - t2) / (s1 - s2), 0.0)
    twist = wp.max((t1 + t2) / (s1 + s2), 0.0)
    n = wp.normalize(wp.cross(u1, u2))
    across = wp.max(t1, 0.0) / s1 * b1 * b1 + wp.max(t2, 0.0) / s2 * b2 * b2 + 0.02 * mu * (a0 * a0 + a1 * a1)
    block = (k11 * b1 * b1 + 0.5 * (flip + twist) * b2 * b2) * wp.outer(u1, u1)
    block = block + (k22 * b2 * b2 + 0.5 * (flip + twist) * b1 * b1) * wp.outer(u2, u2)
    block = block + (k12 + 0.5 * (flip - twist)) * b1 * b2 * (wp.outer(u1, u2) + wp.outer(u2, u1))
    return -(t1 * b1 * u1 + t2 * b2 * u2), block + across * wp.outer(n, n)


@wp.func
def woven(f0: wp.vec3, f1: wp.vec3, a0: float, a1: float, pull: float, shear: float):
    """The same for W = k/2 (e0^2 + e1^2) + shear (1 - cos a), docs/contract.md: f0 and f1 are what has become of a
    metre of either yarn, e = |f| - 1, a is the angle by which the two have left the right angle, k = |pull|, all in
    N/m. `pull` below 0 marks slack cloth: a yarn that is squeezed keeps only LEFT of its stiffness."""
    k = wp.abs(pull)
    l0 = wp.max(wp.length(f0), 1.0e-6)
    l1 = wp.max(wp.length(f1), 1.0e-6)
    k0 = k
    k1 = k
    if pull < 0.0 and l0 < 1.0:
        k0 = LEFT * k
    if pull < 0.0 and l1 < 1.0:
        k1 = LEFT * k
    u0 = f0 / l0
    u1 = f1 / l1
    sine = wp.dot(u0, u1)
    cosine = wp.max(wp.sqrt(wp.max(1.0 - sine * sine, 0.0)), 0.05)
    b0 = a0 / l0
    b1 = a1 / l1
    turn = (b0 * (u1 - sine * u0) + b1 * (u0 - sine * u1)) / cosine  # how a changes with the node's place
    force = -(k0 * (l0 - 1.0) * a0 * u0 + k1 * (l1 - 1.0) * a1 * u1 + shear * sine * turn)
    t0 = wp.max(0.0, 1.0 - 1.0 / l0)  # what a pulled yarn holds sideways
    t1 = wp.max(0.0, 1.0 - 1.0 / l1)
    every = k0 * a0 * a0 * t0 + k1 * a1 * a1 * t1
    across = 2.0 * shear * sine / cosine * (b0 * b1 - 0.5 * sine * (b0 * b0 + b1 * b1))
    across = wp.max(across, -every) + 0.008 * k * (a0 * a0 + a1 * a1)  # and as much more as Newton's sheet keeps
    n = wp.normalize(wp.cross(f0, f1))
    block = k0 * a0 * a0 * (1.0 - t0) * wp.outer(u0, u0) + k1 * a1 * a1 * (1.0 - t1) * wp.outer(u1, u1)
    block = block + shear * cosine * wp.outer(turn, turn) + every * wp.identity(n=3, dtype=float)
    return force, block + across * wp.outer(n, n)
