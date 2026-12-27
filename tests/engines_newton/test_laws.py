"""The laws of filling and cloth against their energies, and a square of woven cloth pulled along its yarns and along
the bias."""

import numpy as np
import pytest
import warp_in_numpy

from real2sim.engines.newton import newton_kernels

LAWS = warp_in_numpy.laws()
CLOTH, NARROW = 3000.0, 0.3  # N/m, Poisson's ratio
MU, LA = CLOTH / (2 * (1 + NARROW)), CLOTH * NARROW / (1 - NARROW**2)


def slopes(energy, step: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """First and second derivative of a function of a place, by differences."""
    e = np.eye(3) * step
    first = np.array([energy(a) - energy(-a) for a in e]) / (2 * step)
    second = [[energy(a + b) - energy(a - b) - energy(b - a) + energy(-a - b) for a in e] for b in e]
    return first, np.array(second) / (4 * step**2)


@pytest.mark.parametrize("exponent", [0.0, 1.0, 3.0])
@pytest.mark.parametrize("volume", [0.02, 0.2, 0.7, 1.0, 1.3])
def test_the_filling_has_the_law_of_the_contract(volume: float, exponent: float) -> None:
    mu, la, low = 800.0, 500.0, 0.05

    def slope(j: float) -> float:
        push = la / exponent * (j**-exponent - 1) if exponent else -la * np.log(j)
        return -mu / j - push

    first, second = LAWS.filling(volume, mu, la, exponent)
    bent = (slope(low + 1e-6) - slope(low - 1e-6)) / 2e-6
    wanted = slope(volume) if volume > low else slope(low) + bent * (volume - low)  # below it a parabola goes on
    assert first == pytest.approx(wanted, rel=1e-6)
    step = 1e-6
    if volume > low:
        assert second == pytest.approx((slope(volume + step) - slope(volume - step)) / (2 * step), rel=1e-6)


def test_damping_and_exponent_travel_in_one_number_of_32_bits() -> None:
    for damping in (0.0, 0.4, 37.5, 4095.0):
        for exponent in (0.0, 0.5, 3.0, 10.0):
            back = LAWS.unmix(float(np.float32(LAWS.mix(damping, exponent))))
            assert back[0] == pytest.approx(damping, abs=0.07) and back[1] == exponent
    with pytest.raises(ValueError):
        LAWS.mix(5000.0, 3.0)


def test_the_numbers_of_a_triangle_of_cloth() -> None:
    assert LAWS.sheet(CLOTH, None, 0.75, False) == pytest.approx((MU, LA, 0.75))
    assert LAWS.sheet(CLOTH, None, 0.75, True) == pytest.approx((MU, -LA, 0.75))
    assert LAWS.sheet(CLOTH, 100.0, 0.75, True) == (100.0, -CLOTH, -0.75)


def slack_energy(f0: np.ndarray, f1: np.ndarray) -> float:
    s = np.linalg.svd(np.stack([f0, f1], 1), compute_uv=False)
    e1, e2 = s - 1
    whole, strip = LA + 2 * MU, 4 * MU * (LA + MU) / (LA + 2 * MU)
    free = e2 + LA / whole * e1
    if free > 0 and e1 > 0:
        return whole / 2 * (e1**2 + e2**2) + LA * e1 * e2
    return (strip if e1 > 0 else 0.02 * strip) / 2 * e1**2 + 0.02 * strip / 2 * free**2


def woven_energy(f0: np.ndarray, f1: np.ndarray, pull: float, shear: float) -> float:
    out = shear * (1 - np.sqrt(1 - (f0 @ f1) ** 2 / (f0 @ f0) / (f1 @ f1)))
    for long in (np.linalg.norm(f0), np.linalg.norm(f1)):
        out += (0.02 if pull < 0 and long < 1 else 1) * abs(pull) / 2 * (long - 1) ** 2
    return out


@pytest.mark.parametrize("law", ["slack", "woven", "woven and slack"])
@pytest.mark.parametrize("pulls", [(1.03, 1.02), (1.03, 0.96), (0.97, 0.95), (1.0005, 0.9999)])
def test_forces_and_blocks_of_cloth_are_the_slopes_of_its_energy(pulls: tuple[float, float], law: str) -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        frame = np.linalg.qr(rng.normal(size=(3, 3)))[0][:, :2]
        t = rng.uniform(0, np.pi)
        f = frame @ np.diag(pulls) @ [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]
        a = rng.normal(size=2)
        if "slack" in law and np.abs(np.linalg.norm(f, axis=0) - 1).min() < 2e-4:
            continue  # the energy has a kink where a yarn begins to pull
        if law == "slack":
            force, block = LAWS.slack_cloth(f[:, 0], f[:, 1], *a, MU, LA)
            energy = lambda x: slack_energy(f[:, 0] + a[0] * x, f[:, 1] + a[1] * x)  # noqa: B023
        else:
            pull = -CLOTH if "slack" in law else CLOTH
            force, block = LAWS.woven(f[:, 0], f[:, 1], *a, pull, 100.0)
            energy = lambda x: woven_energy(f[:, 0] + a[0] * x, f[:, 1] + a[1] * x, pull, 100.0)  # noqa: B023
        first, second = slopes(energy)
        assert np.abs(force + first).max() < 1e-4 * CLOTH * (a @ a) ** 0.5 * 0.05
        assert np.allclose(block, block.T) and np.linalg.eigvalsh(block)[0] >= -1e-9
        # never softer than the energy, and at most as much too stiff as the parts that push would take away
        gap = np.linalg.eigvalsh(block - second)
        assert gap[0] > -4e-3 * CLOTH * (a @ a) and gap[-1] < 0.12 * CLOTH * (a @ a)


def square(edges: int, along: float, shear: float, pull: float) -> float:
    """N per metre and strain with which a square of woven cloth answers that is pulled at two sides, solved node by
    node as Newton does it; its yarns run at the angle `along` to the pull."""
    n = edges + 1
    x = np.stack([*np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), np.zeros((n, n))], -1).reshape(-1, 3) / edges
    at = np.arange(n * n).reshape(n, n)
    a, b, c, d = (at[i : n - 1 + i, j : n - 1 + j].ravel() for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)))
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    turn = np.array([[np.cos(along), np.sin(along)], [-np.sin(along), np.cos(along)]])
    flat = x[:, :2] @ turn.T
    cut = np.stack([flat[faces[:, 1]] - flat[faces[:, 0]], flat[faces[:, 2]] - flat[faces[:, 0]]], -1)
    back, area = np.linalg.inv(cut), np.abs(np.linalg.det(cut)) / 2
    shapes = np.stack([-back.sum(1), back[:, 0], back[:, 1]], 1)  # (F, 3 nodes, 2 yarns)
    load, share = np.zeros_like(x), np.full(n, 1.0 / edges)
    share[[0, -1]] /= 2
    load[at[0], 0], load[at[-1], 0] = -pull * share, pull * share
    around = [np.argwhere(faces == i) for i in range(len(x))]
    for _ in range(400):
        most = 0.0
        for i in range(len(x)):
            force, block = load[i].copy(), 1e-2 * np.eye(3)
            for f, k in around[i]:
                f0, f1 = shapes[f].T @ x[faces[f]]
                one = LAWS.woven(f0, f1, *shapes[f, k], CLOTH, shear)
                force, block = force + area[f] * one[0], block + area[f] * one[1]
            step = 1.6 * np.linalg.solve(block, force)
            x[i] += step
            most = max(most, np.abs(step).max())
        if most < 1e-7:
            break
    longer = x[at[-1], 0].mean() - x[at[0], 0].mean() - 1
    return pull / longer


@pytest.mark.parametrize("shear", [45.0, 200.0])
def test_a_square_of_woven_cloth_gives_way_along_the_bias_only(shear: float) -> None:
    assert square(2, 0.0, shear, 3.0) == pytest.approx(CLOTH, rel=1e-3)
    assert square(2, np.pi / 4, shear, 0.02 * shear) == pytest.approx(4 / (2 / CLOTH + 1 / shear), rel=0.02)


def test_newtons_kernels_are_changed_only_when_they_are_the_known_ones() -> None:
    known = "\n".join(old * times for old, _, times in newton_kernels.CHANGES)
    text = newton_kernels.changed(known)
    assert text.count("r2s.filling") == 2 and text.count("r2s.woven") == text.count("r2s.slack_cloth") == 1
    with pytest.raises(RuntimeError, match="not the kernels"):
        newton_kernels.changed(known + newton_kernels.CHANGES[-1][0])
