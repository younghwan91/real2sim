"""The adapter with Newton itself, on a CPU. Newton and Warp are only there in a container; elsewhere these tests are
left out.

    uv run python scripts/dev/offload.py --cpu 2 --mem 4 --timeout 600 --spike newton \\
        --pip newton==1.9.0,warp-lang==1.20.1,pytest -- tests/engines_newton/test_newton.py
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq
from small import HIGH, ball, cube, params, scene

from real2sim.contract import geom, load_engine, mesh

pytestmark = pytest.mark.skipif(not importlib.util.find_spec("newton"), reason="Newton is only there in the container")

CLOTH, DENSITY = 3000.0, 0.135  # N/m, kg/m2
SMALL = {
    "device": "cpu", "hz": 300, "fine": 0.012, "before": 0.012, "coarse": 0.025, "reach": 0.05, "folds": 0.015,
    "corrections": 2,
}  # fmt: skip


@pytest.mark.parametrize("angle", [0.0, np.pi / 4])
@pytest.mark.parametrize("shear", [None, 45.0])
def test_a_pulled_square_of_cloth(shear: float | None, angle: float) -> None:
    """Woven cloth pulls with its whole stiffness along a yarn and with 4 / (2 / k + 1 / shear) along the bias; cloth
    that is alike in every direction pulls the same everywhere."""
    from real2sim.engines.newton import geometry, laws, steps, world

    wp, newton = world.wp, world.newton
    n, side = 5, 0.2
    grid = np.stack(np.meshgrid(*[np.linspace(0, side, n)] * 2, indexing="ij"), -1)
    x, at = np.c_[grid.reshape(-1, 2), np.zeros(n * n)], np.arange(n * n).reshape(n, n)
    a, b, c, d = (k.ravel() for k in (at[:-1, :-1], at[1:, :-1], at[1:, 1:], at[:-1, 1:]))
    faces = np.concatenate([np.stack([a, b, c], -1), np.stack([a, c, d], -1)])
    flat = x[:, :2] @ [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    build = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    build.add_cloth_mesh(
        pos=wp.vec3(0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0), vertices=[wp.vec3(*v) for v in
        x.tolist()], indices=faces.ravel().tolist(), density=0.0, edge_ke=0.0, edge_kd=0.0, particle_radius=1e-3,
    )  # fmt: skip
    edges, area = geometry.panels(flat, faces)
    build.tri_poses[:], build.tri_areas[:] = np.linalg.inv(edges).tolist(), area.tolist()
    build.tri_materials[:] = [(*laws.sheet(CLOTH, shear, 0.75, False), 0.0, 0.0)] * len(faces)
    build.particle_mass[:] = np.bincount(faces.ravel(), np.repeat(area * DENSITY / 3, 3)).tolist()
    build.color(include_bending=True)
    model = build.finalize(device="cpu")
    solver = steps.Solver(
        model,
        iterations=10,
        particle_enable_self_contact=True,
        particle_self_contact_margin=2e-3,
        particle_self_contact_gap=2e-3,
    )
    wanted = 4 / (2 / CLOTH + 1 / shear) if shear and angle else CLOTH
    share, load = np.full(n, side / (n - 1)), np.zeros_like(x, np.float32)
    share[[0, -1]] /= 2
    load[at[0], 0], load[at[-1], 0] = -0.01 * wanted * share, 0.01 * wanted * share
    states = model.state(), model.state()
    for k in range(600):
        one, other = states[k % 2], states[1 - k % 2]
        one.clear_forces()
        one.particle_f.assign(load)
        wp.launch(steps.calm, dim=len(x), inputs=[0.95], outputs=[one.particle_qd], device=model.device)
        solver.step(one, other, model.control(), None, 1 / 600)
    ends = states[0].particle_q.numpy()[:, 0]
    pulled = 0.01 * wanted / ((ends[at[-1]].mean() - ends[at[0]].mean()) / side - 1)
    print(f"shear {shear} N/m, {np.degrees(angle):.0f} degrees: {pulled:.1f} N/m, formula {wanted:.1f}")
    assert pulled == pytest.approx(wanted, rel=0.03)


@pytest.mark.parametrize(("poisson", "exponent"), [(0.0, 0.0), (0.3, 3.0)])
def test_a_squeezed_cube_follows_the_formula(poisson: float, exponent: float, tmp_path: Path) -> None:
    side, young, clock = 0.1, 1000.0, np.linspace(-0.1, 1.2, 40)
    down = np.stack([0 * clock, 0 * clock, side + 0.0115 - 0.03 * np.clip(clock, 0, 1)], -1)
    still = np.tile([1.0, 0, 0, 0], (len(clock), 1))
    way = {k: {"plate": x} for k, x in (("driver_t", clock), ("driver_pos", down), ("driver_quat", still))}
    made = scene(tmp_path, 1.0, cube(side, 3), roles={"plate": "driver"}, **way)
    numbers = {
        "young": young,
        "poisson": poisson,
        "exponent": exponent,
        "loss": 0.0,
        "cover": None,
        "rub": None,
        "bending": None,
    }
    smooth = {f"/pairs/down__{k}:friction": 0.0 for k in ("support", "steel")} | {"/objects/pillow:density": 1.0}
    run = load_engine("newton", made, params(**numbers, **smooth), **SMALL).run([{}])[0]
    assert run.problems() == []
    mu, la = young / (2 * (1 + poisson)), young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    swell = lambda j: la / exponent * (1 - j**-exponent) if exponent else la * np.log(j)  # dU/dJ
    end, top = run.soft["pillow"][-1], made.soft0["pillow"][:, 2] > side - 1e-6
    long = (end[top, 2].mean() - end[made.soft0["pillow"][:, 2] < 1e-6, 2].mean()) / side
    wide = brentq(lambda b: mu * (b - 1 / b) + swell(long * b * b) * long * b, 0.8, 1.5)
    force = -(side**2) * (mu * (long - 1 / long) + swell(long * wide**2) * wide**2)
    found = run.driver_force["plate"][-1, 2]
    print(f"poisson {poisson:g}: {found:.3f} N at {long:.3f} of its height, formula {force:.3f}")
    assert 0.65 < long < 0.8
    assert found == pytest.approx(force, rel=0.03)
    assert {(c["a"], c["b"]) for c in run.contacts} == {("pillow", "plate"), ("pillow", "support")}


@pytest.mark.parametrize(
    ("shear", "band"), [(None, {}), (45.0, {"stretch": 1.34, "length": 0.5})], ids=["strap", "woven, band"]
)
def test_a_ball_let_down_on_a_sewn_pillow(shear: float | None, band: dict, tmp_path: Path) -> None:
    made = scene(tmp_path, 1.5, **ball(2 * HIGH + 0.06, **band))
    # the nodes of this cloth stand farther apart than in earnest, so each of them carries more
    run = load_engine("newton", made, params(cover_shear=shear), **SMALL, contact=800.0).run([{}])[0]
    assert run.problems() == []
    assert np.abs(run.soft["pillow"][0] - made.soft0["pillow"]).max() < 2e-4
    assert np.abs(run.cover["pillow"][0] - made.cover0["pillow"]).max() < 1e-5
    weight = 1000 * mesh.solid(mesh.sphere(0.05))[0] * geom.GRAVITY
    pull, at = run.rope_pull["strap"] / weight, run.pos["ball"]
    down, deep = 1e3 * (at[0] - at[-1])[2], 1e3 * run.overlap.max()
    print(f"pull at the end {pull[-1]:.3f}, down {down:.1f} mm, overlap {deep:.2f} mm")
    print(run.settings)
    assert pull[run.t < 0.045] == pytest.approx(1, abs=0.05), "it hangs still before the hand begins"
    # The hand stops when it feels no more than 0.2. On the strap a tenth of the weight is a fifth of a millimetre.
    assert pull[-1] == pytest.approx(0.2, abs=0.05 if band else 0.1)
    if band:
        far = np.linalg.norm(run.rope_top["strap"][-1] - run.rope_low["strap"][-1])
        assert far == pytest.approx(made.ropes[0].reach(pull[-1]), abs=3e-3)
    assert np.abs(at[-1] - at[-60]).max() < 2e-3 and np.linalg.norm(at[-1, :2]) < 0.01
    sunk = 2 * HIGH - (at[-1, 2] - 0.05)
    assert 0.005 < sunk < HIGH
    end = run.cover["pillow"][-1]
    under = np.linalg.norm(made.cover0["pillow"][:, :2], axis=1).argsort()[:2]  # one node of each panel
    assert end[under, 2].max() == pytest.approx(at[-1, 2] - 0.05, abs=4e-3)
    assert end[:, 2].min() > -2e-3 and run.overlap.max() < 5e-3 and run.squeeze.min() > 0.1
    assert {(c["a"], c["b"]) for c in run.contacts} == {("ball", "pillow"), ("pillow", "support")}


def test_a_thing_that_falls_on_the_table_ends_the_run(tmp_path: Path) -> None:
    beside = ball(0.08)
    beside["pos0"]["ball"][0], beside["ropes"] = 0.4, []
    with pytest.warns(UserWarning, match="ball falls on the table"):
        assert load_engine("newton", scene(tmp_path, 0.2, **beside), params(), **SMALL).run([{}]) == [None]


def test_a_start_that_is_not_found_ends_the_run(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="no shape without load was found"):
        assert load_engine("newton", scene(tmp_path, 0.1), params(), **SMALL | {"corrections": 0}).run([{}]) == [None]


def test_the_cloth_is_a_part_of_the_weight(tmp_path: Path) -> None:
    from real2sim.engines.newton.world import World

    made = scene(tmp_path, 0.1)
    simulator = load_engine("newton", made, params(), **SMALL)
    world = World(made, simulator.values, simulator.settings, {"pillow": simulator._cloth(made, "pillow")})
    whole = 60 * mesh.sizes(made.soft0["pillow"], made.cells["pillow"]).sum()
    mass = world.model.particle_mass.numpy()
    assert mass.sum() == pytest.approx(whole, rel=1e-3)
    assert mass[world.things["pillow"].cloth_nodes].sum() == pytest.approx(0.135 * 2 * 0.0635, rel=0.05)


if __name__ == "__main__":
    raise SystemExit(
        pytest.main(["-q", "-s", "--noconftest", "--durations=9", "-p", "no:cacheprovider", str(Path(__file__).parent)])
    )
