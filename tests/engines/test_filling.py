"""The law of a soft solid, its cells and its cover against formulas, without an engine around them."""

import numpy as np
import pytest
from scipy.optimize import brentq, minimize

from real2sim.contract import mesh
from real2sim.engines.mujoco.filling import Cover, Filling, Law

G = 9.81


def grid(size: tuple, count: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and tetrahedra of a box that stands on z = 0: six per cube, neighbours mirrored so that no diagonal is favoured."""
    axes = [np.linspace(0, s, n + 1) - (s / 2 if k < 2 else 0) for k, (s, n) in enumerate(zip(size, count))]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    number = np.arange(len(nodes)).reshape([n + 1 for n in count])
    cells = []
    for corner in np.ndindex(*count):
        for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            at, walk = np.zeros(3, int), [np.zeros(3, int)]
            for axis in order:
                at[axis] = 1
                walk.append(at.copy())
            cells.append([number[tuple(c + (1 - w if c % 2 else w) for c, w in zip(corner, step))] for step in walk])
    cells = np.array(cells)
    turned = mesh.sizes(nodes, cells) < 0
    cells[turned] = cells[turned][:, [0, 2, 1, 3]]
    return nodes, cells


def bar(law: Law, long: float) -> tuple[float, float]:
    """Force per unloaded area and stretch of the sides of a bar with free sides that is squeezed or pulled to `long`.

    By hand from the energy of docs/contract.md. The sides carry nothing: f w'(t) t + 2 ... = 0 with J = long t^2."""
    share = lambda x: law.tension if x > 1 else 1.0
    spring = lambda x: share(x) * law.mu * (x - 1 / x)
    press = lambda J: share(J) * law.la * ((J**-law.exponent - 1) / law.exponent if law.exponent else -np.log(J))
    side = brentq(lambda t: spring(t) - press(long * t * t) * long * t, 0.3, 4) if law.la else 1.0
    return spring(long) - press(long * side**2) * side**2, side


@pytest.mark.parametrize("tension", [1.0, 0.1])
@pytest.mark.parametrize("exponent", [0.0, 1.0, 3.0])
@pytest.mark.parametrize("poisson", [0.0, 0.1, 0.35])
def test_a_bar_follows_the_formula_down_to_a_fifth(poisson: float, exponent: float, tension: float) -> None:
    law, (nodes, cells) = Law(3000.0, poisson, exponent, tension), grid((0.1, 0.1, 0.1), (2, 2, 2))
    filling = Filling(cells, len(nodes))
    filling.rest(nodes)
    for long in (1.3, 0.95, 0.75, 0.5, 0.3, 0.2):
        stress, side = bar(law, long)
        push = filling.forces(nodes * [side, side, long], law)
        assert push[nodes[:, 2] > 0.099, 2].sum() == pytest.approx(-stress * 0.01, rel=1e-6)
        assert np.abs(push[nodes[:, 0] > 0.049, 0].sum()) < 1e-6 * abs(stress) * 0.01, "the sides are free"
        assert filling.squeeze == pytest.approx(long * side**2)


def test_young_and_poisson_say_how_it_answers_to_small_loads() -> None:
    for tension in (1.0, 0.3):
        law = Law(3000.0, 0.2, 3.0, tension)
        stress, side = bar(law, 1 - 1e-6)
        # The sides get wider, which is a pull: 2 k mu s = la (e - 2 s) for a squeeze e. For k = 1 that is Poisson's ratio.
        wide = law.la / (2 * (tension * law.mu + law.la))
        assert (side - 1) / 1e-6 == pytest.approx(wide, rel=1e-3)
        assert stress / -1e-6 == pytest.approx(2 * law.mu + law.la * (1 - 2 * wide), rel=1e-3)
        if tension == 1:
            assert (wide, 2 * law.mu + law.la * (1 - 2 * wide)) == pytest.approx((0.2, 3000))
    assert bar(Law(3000.0, 0.0, 0.0, 0.01), 1.1)[0] == pytest.approx(0.01 * bar(Law(3000.0, 0.0, 0.0), 1.1)[0])


@pytest.mark.parametrize("tension", [1.0, 0.01])
def test_the_forces_are_the_slope_of_the_energy_and_know_no_turning(tension: float) -> None:
    law, (nodes, cells) = Law(3000.0, 0.2, 3.0, tension), grid((0.1, 0.1, 0.1), (3, 3, 3))
    rng = np.random.default_rng(0)
    filling, cover = Filling(cells, len(nodes)), Cover(mesh.surface(cells), len(nodes), slack=0.02)
    filling.rest(nodes), cover.rest(nodes)
    bent = nodes * [1.1, 0.95, 0.6] + 0.004 * rng.normal(size=nodes.shape)
    step = 1e-7 * rng.normal(size=nodes.shape)
    for forces, energy in (
        (filling.forces(bent, law), lambda x: filling.energy(x, law)),
        (cover.forces(bent, 500.0), lambda x: cover.energy(x, 500.0)),
    ):
        assert (forces * step).sum() == pytest.approx(-(energy(bent + step) - energy(bent - step)) / 2, rel=1e-5)
        assert np.abs(forces.sum(0)).max() < 1e-9 * np.abs(forces).max()
        assert np.abs(np.cross(bent, forces).sum(0)).max() < 1e-9 * np.abs(forces).max()
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn *= np.linalg.det(turn)
    assert filling.forces(bent @ turn.T, law) == pytest.approx(filling.forces(bent, law) @ turn.T, abs=1e-9)
    assert np.abs(filling.forces(nodes @ turn.T, law)).max() < 1e-9


def test_a_cell_that_is_turned_inside_out_is_pushed_back() -> None:
    nodes, cells = grid((0.1, 0.1, 0.1), (1, 1, 1))
    filling, law = Filling(cells, len(nodes)), Law(3000.0, 0.1, 3.0)
    filling.rest(nodes)
    push = filling.forces(nodes * [1, 1, -0.1], law)
    assert np.isfinite(push).all() and push[nodes[:, 2] > 0.05, 2].min() > 0


def test_a_cover_pulls_and_never_pushes() -> None:
    nodes, cells = grid((0.2, 0.1, 0.1), (4, 2, 2))
    end = nodes[:, 0] > 0.099
    for slack in (0.0, 0.05):
        cover = Cover(mesh.surface(cells), len(nodes), slack)
        cover.rest(nodes)
        assert np.abs(cover.forces(nodes * [0.8, 0.9, 1.0], 500.0)).max() < 1e-12
        # Pulled along x by a fifth: four strips of 0.1 m, each `slack` wider when it was cut.
        pull = 500 * (1.2 / (1 + slack) - 1) * 4 * 0.1 * (1 + slack)
        assert -cover.forces(nodes * [1.2, 1, 1], 500.0)[end, 0].sum() == pytest.approx(pull, rel=1e-9)


def settle(filling: Filling, law: Law, nodes: np.ndarray, held: np.ndarray, load: np.ndarray) -> np.ndarray:
    """Where the nodes come to rest under a load, some of them held."""

    def cost(x: np.ndarray) -> tuple[float, np.ndarray]:
        at = nodes.copy()
        at[~held] = x.reshape(-1, 3)
        return filling.energy(at, law) - (load * (at - nodes)).sum(), -(filling.forces(at, law) + load)[~held].ravel()

    found = minimize(cost, nodes[~held].ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 4000, "maxfun": 5000})
    out = nodes.copy()
    out[~held] = found.x.reshape(-1, 3)
    return out


def test_a_hanging_strip_gets_longer_by_the_formula() -> None:
    size, density, law = (0.04, 0.04, 0.3), 100.0, Law(2e4, 0.0, 0.0)
    nodes, cells = grid(size, (2, 2, 12))
    filling = Filling(cells, len(nodes))
    filling.rest(nodes)
    load = np.outer(density * G * filling.around, [0, 0, -1])
    low = settle(filling, law, nodes, nodes[:, 2] > 0.299, load)[nodes[:, 2] < 1e-9, 2]
    assert -low.mean() == pytest.approx(density * G * size[2] ** 2 / (2 * law.young), rel=0.01)


def test_a_cantilever_bends_by_beam_theory() -> None:
    """Plain tetrahedra of this size are 16 % too stiff here."""
    (a, b, c), density, law = (0.3, 0.06, 0.06), 50.0, Law(5e5, 0.3, 0.0)
    nodes, cells = grid((a, b, c), (20, 4, 4))
    filling = Filling(cells, len(nodes))
    filling.rest(nodes)
    load = np.outer(density * G * filling.around, [0, 0, -1])
    bent = settle(filling, law, nodes, nodes[:, 0] < 1e-9 - a / 2, load)
    tip = (nodes - bent)[nodes[:, 0] > a / 2 - 1e-9, 2].mean()
    weight, shear = density * G * b * c, 10 * (1 + 0.3) / (12 + 11 * 0.3) * law.mu * b * c
    assert tip == pytest.approx(weight * a**4 / (8 * law.young * b * c**3 / 12) + weight * a**2 / (2 * shear), rel=0.03)
