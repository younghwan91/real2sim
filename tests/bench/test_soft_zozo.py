"""The sewn pillow of two bodies: the parts that need no GPU. The solver itself is checked by `zozo_pull` on strips of the cover in use."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from real2sim.bench.soft import fine_cloth, on_zozo, sewn, zozo_press, zozo_read
from real2sim.bench.soft.scene import surface, tet_grid

SNHK = """// the solver's header, as far as the change cares
#pragma once
namespace SNHk {
SM_INLINE float volume_stiffness(float mu, float lmd) { return lmd + mu; }
SM_INLINE float energy(SM_THREAD const Vec3f &S, float mu, float lmd) { return 0.0f; }
SM_INLINE DiffTable3 make_diff_table3(SM_THREAD const Vec3f &S, float mu, float lmd) { return DiffTable3(); }
SM_INLINE DiffTable2 make_diff_table2(SM_THREAD const Vec2f &S, float mu, float lmd) { return DiffTable2(); }
}
"""


def lump(n: int = 7, half: tuple[float, float, float] = (0.05, 0.04, 0.03)) -> tuple[np.ndarray, np.ndarray]:
    """An egg of cells: a grid pressed into an ellipsoid."""
    axis = np.linspace(-1, 1, n)
    x, cells = tet_grid(axis, axis, axis)
    far = np.linalg.norm(x, axis=1)
    x = x * (np.abs(x).max(1) / np.where(far == 0, 1, far))[:, None]
    return x * half, cells


def turned_by(angle: float, axis: int) -> np.ndarray:
    quat = np.zeros(4)
    quat[0], quat[1 + axis] = np.cos(angle / 2), np.sin(angle / 2)
    return zozo_press.turned(quat)


# geometry


def test_crossings_are_found_and_neighbours_are_none() -> None:
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.3, 0.2, 0.5], [0.2, 0.3, 0.5], [1, 1, 0.1]], float
    )
    faces = np.array([[0, 1, 2], [3, 4, 5], [1, 6, 2]])
    assert sewn.crossings(x, faces).tolist() == [[0, 1]]
    assert sewn.crossings(x, faces[:1], x, faces[1:2]).tolist() == [[0, 0]]
    fold = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.5, 0.1, 0.4], [0.5, 0.4, -0.4]], float)  # they share corner 0
    assert len(sewn.crossings(fold, np.array([[0, 1, 2], [0, 3, 4]]))) == 1


def flat_cloth(n: int, edge: float) -> tuple[np.ndarray, np.ndarray]:
    line = np.arange(n) * edge
    flat = np.stack([a.ravel() for a in np.meshgrid(line, line, indexing="ij")], 1)
    first = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    lower, upper = np.stack([first, first + n, first + 1], 1), np.stack([first + 1, first + n, first + n + 1], 1)
    return flat, np.concatenate([lower, upper])


def test_a_cloth_is_taken_out_of_itself() -> None:
    flat, faces = flat_cloth(30, 0.01)
    x = np.column_stack([flat, np.zeros(len(flat))])
    x[[1, 30, 31], 2] = 0.01
    x[0] = 0.035, 0.035, -0.01  # the corner is folded over and pushed through the cloth
    assert len(sewn.crossings(x, faces))
    free = sewn.untangled(x, faces, 2, 4)
    assert not len(sewn.crossings(free, faces))
    far = np.linalg.norm(flat, axis=1) > 0.2
    assert (free[far] == x[far]).all()


def test_how_far_a_point_lies_from_a_surface() -> None:
    x, cells = lump(9, (0.1, 0.1, 0.1))
    ball = sewn.Closed(x, surface(cells))
    way = np.random.default_rng(0).normal(size=(200, 3))
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    for far in (0.03, 0.08, 0.13):
        got, out = ball.beside(way * far)
        assert got == pytest.approx(np.full(200, far - 0.1), abs=0.004)  # the ball has flat faces
        assert ((out * way).sum(1) > 0.9)[far > 0.05 :].all()


def test_the_filling_lies_inside_its_cover() -> None:
    x, cells = lump(5)
    cloth, skin = lump(13)
    x, cells = sewn.filled(*sewn.cut_in_eight(x, cells), sewn.Closed(cloth, surface(skin)))
    nodes = np.unique(sewn.skin_of(cells))
    far = sewn.Closed(cloth, surface(skin)).beside(x[nodes])[0]
    assert far.max() < -0.0003 and np.median(far) == pytest.approx(-sewn.GAP, abs=2e-4)
    assert not len(sewn.crossings(x, sewn.skin_of(cells), cloth, surface(skin)))
    assert sewn.quality(x, cells).min() > 0.05


def test_cells_cut_in_eight_keep_the_volume() -> None:
    x, cells = lump(4)
    finer, many = sewn.cut_in_eight(x, cells)
    assert len(many) == 8 * len(cells) and sewn.volumes(finer, many).min() > 0
    assert sewn.volumes(finer, many).sum() == pytest.approx(sewn.volumes(x, cells).sum())


def test_a_cloth_is_laid_out_with_its_lengths() -> None:
    x, cells = lump(9)
    faces = surface(cells)
    used, faces = np.unique(faces, return_inverse=True)
    x, faces = x[used], faces.reshape(-1, 3)
    edges = sewn.edges_of(faces)
    wanted = 1.05 * np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
    y = sewn.laid_out(x, edges, wanted, 200)
    assert np.linalg.norm(y[edges[:, 0]] - y[edges[:, 1]], axis=1) / wanted == pytest.approx(
        np.ones(len(edges)), abs=0.002
    )


def test_the_sheet_below_closes_the_one_above() -> None:
    line = np.linspace(-1, 1, 9)
    border = np.array(
        [(a, -1) for a in line[:-1]]
        + [(1, a) for a in line[:-1]]
        + [(-a, 1) for a in line[:-1]]
        + [(-1, -a) for a in line[:-1]]
    )
    inner = np.array([(a, b) for a in line[1:-1] for b in line[1:-1]])
    flat = np.concatenate([border, inner]) * [0.25, 0.33]
    above, below = (sewn.lower_sheet(flat, len(border), turn) for turn in (-1.0, 1.0))
    assert np.abs(sewn.turning(flat, above)).sum() / 2 == pytest.approx(0.5 * 0.66)
    assert (sewn.turning(flat, above) > 0).all() and (sewn.turning(flat, below) < 0).all()
    count = np.unique(
        np.sort(np.concatenate([below[:, [0, 1]], below[:, [1, 2]], below[:, [2, 0]]]), 1), axis=0, return_counts=True
    )[1]
    assert (count == 1).sum() == len(border)


def test_the_sag_of_a_column() -> None:
    """Straight down, a column of height h sinks by h^2 / 2 where density * gravity = Young's modulus * 1/m."""
    x, cells = tet_grid(np.linspace(0, 0.02, 2), np.linspace(0, 0.02, 2), np.linspace(0, 0.2, 21))
    down = sewn.sag(x, cells, 0.0, np.ones(len(cells)))
    assert down[x[:, 2] > 0.199, 2] == pytest.approx(-(0.2**2) / 2, rel=0.03)
    soft = sewn.sag(x, cells, 0.0, np.where(x[cells][:, :, 2].mean(1) > 0.1, 0.1, 1.0))
    assert soft[x[:, 2] > 0.199, 2].mean() == pytest.approx(-(0.015 + 0.005 * 10), rel=0.03)


# the way of the weight


def test_the_way_goes_through_its_samples() -> None:
    values = np.stack([np.sin(np.arange(12) / 3), np.arange(12.0)], 1)
    assert zozo_press.smooth(np.arange(3.0, 15.0), 3, values) == pytest.approx(values)
    middle = zozo_press.smooth(np.array([8.5]), 3, values)
    assert middle[0] == pytest.approx([np.sin(5.5 / 3), 5.5], abs=1e-3)
    quats = np.array([[1, 0, 0, 0], [-0.999, 0, 0, -0.04], [0.99, 0, 0, 0.1]])
    assert (np.diff(zozo_press.same_side(quats)[:, 0]) > -0.1).all()


def test_the_lower_sheet_is_seen_from_its_other_side() -> None:
    flat = np.array([[0, 0], [1, 0], [0, 1.0]])
    for face in ([0, 1, 2], [0, 2, 1]):
        uv = zozo_press.yarn_frames(flat, np.array([face]))[0]
        a, b = uv[1] - uv[0], uv[2] - uv[0]
        assert a[0] * b[1] - a[1] * b[0] > 0 and np.abs(uv) == pytest.approx(flat[face])


# the laws


def energy_of(stress, stretch: np.ndarray, way: np.ndarray, end: float) -> float:
    """The work of a stress along a straight way from no deformation, by Simpson's rule."""
    t = np.linspace(0, end, 401)
    power = [(stress((stretch + s * way)[None])[0] * way).sum() for s in t]
    weight = np.ones(401)
    weight[1:-1:2], weight[2:-1:2] = 4, 2
    return float((weight * power).sum() * end / 400 / 3)


def test_the_logarithm_costs_what_its_formula_says() -> None:
    mu, la = np.array([400.0]), np.array([90.0])
    way = np.array([[-0.5, 0.1, 0.0], [0.05, -0.3, 0.2], [0.0, 0.1, -0.6]])
    f = np.eye(3) + way
    j = np.linalg.det(f)
    formula = 200 * ((f**2).sum() - 3) - 400 * np.log(j) + 45 * np.log(j) ** 2
    assert energy_of(lambda s: zozo_read.stress_log(s, mu, la), np.eye(3), way, 1.0) == pytest.approx(formula, rel=1e-4)


def test_a_crushed_cell_is_pushed_back() -> None:
    mu, la = np.array([400.0]), np.array([0.0])
    squeezed = [zozo_read.stress_log(np.diag([1, 1, h])[None], mu, la)[0, 2, 2] for h in (0.2, 0.06, 0.05, 0.04, -0.5)]
    assert (np.diff(squeezed) < 0).all()  # harder and harder, also when it is inside out
    assert squeezed[0] == pytest.approx(400 * (0.2 - 5))


def test_the_woven_cloth_is_stiff_along_its_yarns_only() -> None:
    warp, shear = 3000.0, 45.0
    faces = np.array([[0, 1, 2]])
    for degrees, meant in ((0, warp), (90, warp), (45, 4 * shear / (1 + 2 * shear / warp))):
        a = np.radians(degrees)
        flat = np.array([[0, 0], [0.003, 0.001], [-0.001, 0.003]])
        inverse, _ = zozo_read.rest_of(np.column_stack([flat, np.zeros(3)]), faces)
        along = np.array([np.cos(a), np.sin(a)])
        across = np.array([-np.sin(a), np.cos(a)])

        def pull(narrower: float, along=along, across=across, flat=flat, inverse=inverse) -> np.ndarray:
            stretch = 1e-4 * np.outer(along, along) + narrower * np.outer(across, across)
            x = np.column_stack([flat @ (np.eye(2) + stretch).T, np.zeros(3)])
            stress = zozo_read.stress_woven(zozo_read.stretch_of(x, faces, inverse), flat, faces, warp, shear)
            force = zozo_read.on_nodes(3, faces, inverse, np.ones(1), stress)[:, :2]
            return -force.T @ flat  # the mean stress of the triangle

        low, high = (across @ pull(n) @ across for n in (-1e-4, 1e-4))
        free = -1e-4 + 2e-4 * low / (low - high)  # as narrow as it gets when nothing holds its sides
        assert along @ pull(free) @ along / 1e-4 == pytest.approx(meant, rel=0.01)


def test_the_header_gets_our_law_and_nothing_else() -> None:
    new = on_zozo.with_our_law(SNHK)
    assert "volume_stiffness" in new and "make_diff_table2" in new and "soft_log" in new
    assert new.count("make_diff_table3") == 1 and "return 0.0f" not in new
    with pytest.raises(ValueError, match=r"not the snhk\.hpp"):
        on_zozo.with_our_law(new.replace("SM_INLINE float energy(SM_THREAD const Vec3f &S", "float energy(Vec3f S"))


@pytest.mark.skipif(not shutil.which("g++"), reason="no C++ compiler")
def test_the_header_computes_our_law(tmp_path: Path) -> None:
    """The text that goes into the solver, compiled here with stand-ins for its types, against the law in numpy."""
    program = f"""
#include <cmath>
#include <cstdio>
#define SM_INLINE inline
#define SM_THREAD
namespace fmath {{ inline float log(float x) {{ return std::log(x); }} }}
struct Vec3f {{ float v[3]; float operator[](int i) const {{ return v[i]; }} float &operator[](int i) {{ return v[i]; }} }};
struct Mat {{ float m[9]; float &operator()(int i, int j) {{ return m[3 * i + j]; }} }};
struct DiffTable3 {{ Vec3f deda; Mat d2ed2a; }};
{on_zozo.LAW}
int main() {{
    Vec3f s; float mu, la;
    while (std::scanf("%f %f %f %f %f", &s[0], &s[1], &s[2], &mu, &la) == 5) {{
        DiffTable3 t = make_diff_table3(s, mu, la);
        std::printf("%.9g %.9g %.9g %.9g", energy(s, mu, la), t.deda[0], t.deda[1], t.deda[2]);
        for (float x : t.d2ed2a.m) std::printf(" %.9g", x);
        std::printf("\\n");
    }}
}}
"""
    (tmp_path / "law.cpp").write_text(program)
    subprocess.run(["g++", "-O1", "-o", tmp_path / "law", tmp_path / "law.cpp"], check=True)
    states = np.array([[1, 1, 1], [0.9, 1.1, 0.3], [1.2, 0.8, 0.02], [1.0, 1.1, -0.4]])
    mu, la, h = 400.0, 90.0, 1e-5

    def main_stresses(s: np.ndarray) -> np.ndarray:
        return np.diag(zozo_read.stress_log(np.diag(s)[None], np.array([mu]), np.array([la]))[0])

    lines = "\n".join(" ".join(map(str, [*s, mu, la])) for s in states)
    out = subprocess.run([tmp_path / "law"], input=lines, check=True, capture_output=True, text=True).stdout
    for s, line in zip(states, out.splitlines(), strict=True):
        got = np.array(line.split(), float)
        assert got[1:4] == pytest.approx(main_stresses(s), rel=1e-4, abs=0.01)
        slope = np.stack([(main_stresses(s + h * e) - main_stresses(s - h * e)) / (2 * h) for e in np.eye(3)], 1)
        assert got[4:].reshape(3, 3) == pytest.approx(slope, rel=1e-3, abs=0.5)
    assert float(out.split()[0]) == 0


# what a run says


def test_forces_inside_a_body_cancel() -> None:
    x, cells = lump(5)
    inverse, size = zozo_read.rest_of(x, cells)
    y = x * [1.1, 0.9, 0.6] + 0.001 * np.random.default_rng(1).normal(size=x.shape)
    stress = zozo_read.stress_log(
        zozo_read.stretch_of(y, cells, inverse), *(np.full(len(cells), v) for v in (400.0, 50.0))
    )
    force = zozo_read.on_nodes(len(x), cells, inverse, size, stress)
    assert np.abs(force.sum(0)).max() < 1e-9 * np.abs(force).sum()
    assert np.abs(np.cross(y, force).sum(0)).max() < 1e-9 * np.abs(force).sum()


def test_folds_are_counted() -> None:
    line = np.linspace(-0.2, 0.2, 201)
    x, y = (a.ravel() for a in np.meshgrid(line, line))
    angle, far = np.arctan2(y, x), np.hypot(x, y)
    cloth = np.stack([x, y, 0.1 + 0.003 * np.cos(18 * angle) * (far > 0.05)], 1)  # one ridge every 20 degrees
    seen = zozo_read.folds(cloth, np.zeros(2))
    for count, apart, high in seen.values():
        assert count == 3  # of 75 degrees, one more lies on the border
        assert apart == pytest.approx(np.radians(20) * 120, rel=0.06)
        assert high == pytest.approx(6, abs=1.2)


# the fine cloth


def test_the_broad_part_of_a_motion() -> None:
    flat, faces = flat_cloth(75, 0.008)
    lift, inner = 0.02 * flat[:, 1], (np.abs(flat - 0.3) < 0.15).all(1)
    for wide in (0.07, 0.15, 0.3):
        fold = np.sin(2 * np.pi * flat[:, 0] / wide)
        soft = fine_cloth.broadened(flat, faces, np.stack([fold, lift, np.ones(len(flat))], 1), 0.025)
        left = (1 + (2 * np.pi / wide * 0.025) ** 2 / 4) ** -2
        assert soft[inner, 0] == pytest.approx(left * fold[inner], abs=0.02)
        assert soft[inner, 1] == pytest.approx(lift[inner], abs=2e-4)  # a slope stays
        assert soft[:, 2] == pytest.approx(np.ones(len(flat)))


def test_a_torn_spot_takes_the_computed_places() -> None:
    flat, _ = flat_cloth(31, 0.02)
    flat = flat - 0.3  # the panel's middle is the origin, y leads away from the camera
    drawn, back, front = np.column_stack([flat, np.zeros(len(flat))]), 30, 0
    cover = drawn.copy()
    cover[[back, front], 2] = 0.02
    pillow = {"flat": flat, "drawn": drawn, "cover": cover, "slack": np.array(0.0)}
    share = fine_cloth.torn(pillow)
    assert flat[back, 1] > 0 > flat[front, 1] and share[back] == 1
    assert (
        share[np.linalg.norm(flat - flat[back], axis=1) > fine_cloth.TORN] == 0
    ).all()  # the one in front is seen: it stays
    assert not fine_cloth.torn(pillow | {"slack": np.array(np.nan)}).any()  # the flat cut's surplus stands up there
    assert not fine_cloth.torn(pillow | {"cover": drawn}).any()


def test_cloth_is_put_back_onto_the_iron() -> None:
    x, cells = lump(9, (0.05, 0.05, 0.05))
    used, faces = np.unique(surface(cells), return_inverse=True)
    iron, turn = fine_cloth.Iron(x[used], faces.reshape(-1, 3)), turned_by(0.7, 1)
    quat, pos = np.array([np.cos(0.35), 0, np.sin(0.35), 0]), np.array([0.1, 0.2, 0.3])
    points = np.array([[0, 0, -0.045], [0.2, 0, 0]]) @ turn.T + pos
    back, deep = iron.off(points, pos, quat)
    assert np.linalg.norm(back[0] - pos) == pytest.approx(0.05, abs=0.002) and deep == pytest.approx(0.005, abs=0.002)
    assert (back[1] == points[1]).all()
