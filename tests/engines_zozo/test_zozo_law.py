"""The law that `law.patch` puts into the solver, against its formula, and what the Dockerfile lets into the image."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from real2sim.bench.soft import truth
from real2sim.engines import zozo

HERE = Path(zozo.__file__).parent
PATCH = (HERE / "law.patch").read_text()
MU, LA, END = 400.0, 90.0, 0.05  # Pa, and the stretch below which the logarithm goes on as a parabola
HOST = """
#include <cmath>
#include <cstdio>
#define SM_INLINE inline
#define SM_THREAD
namespace fmath { inline float log(float x) { return std::log(x); } }
struct Vec3f { float v[3]; float operator[](int i) const { return v[i]; } float &operator[](int i) { return v[i]; } };
struct Mat { float m[9]; float &operator()(int i, int j) { return m[3 * i + j]; } };
struct DiffTable3 { Vec3f deda; Mat d2ed2a; };
"""
MAIN = """
int main() {
    Vec3f s; float mu, la;
    while (std::scanf("%f %f %f %f %f", &s[0], &s[1], &s[2], &mu, &la) == 5) {
        DiffTable3 t = make_diff_table3(s, mu, la);
        std::printf("%.9g %.9g %.9g %.9g", energy(s, mu, la), t.deda[0], t.deda[1], t.deda[2]);
        for (float x : t.d2ed2a.m) std::printf(" %.9g", x);
        std::printf("\\n");
    }
}
"""


def energy(s: np.ndarray) -> float:
    log = np.where(s > END, np.log(np.maximum(s, END)), np.log(END) + (s - END) / END - ((s - END) / END) ** 2 / 2)
    return MU / 2 * ((s**2).sum() - 3) - MU * log.sum() + LA / 2 * log.sum() ** 2


def slope(f, s: np.ndarray, h: float) -> np.ndarray:
    return np.stack([(f(s + h * e) - f(s - h * e)) / (2 * h) for e in np.eye(3)])


def test_the_formula_is_the_law_of_the_known_answers() -> None:
    young, poisson = 1200.0, 0.1
    mu, la = truth.lame(young, poisson)
    stress, wide = truth.squeezed(young, poisson, "log", 0.4)
    at = np.array([wide, wide, 0.4])
    assert MU / 2 * (np.sum(at**2) - 3) - MU * np.log(at).sum() + LA / 2 * np.log(at).sum() ** 2 == pytest.approx(
        energy(at)
    )
    assert mu * (0.4 - 1 / 0.4) + la * np.log(at).sum() / 0.4 == pytest.approx(stress)


@pytest.mark.skipif(not shutil.which("g++"), reason="no C++ compiler")
def test_the_patched_header_computes_the_formula(tmp_path: Path) -> None:
    hunk = PATCH.split("@@")[2].splitlines()[1:]
    (tmp_path / "law.cpp").write_text(HOST + "\n".join(line[1:] for line in hunk if not line.startswith("-")) + MAIN)
    subprocess.run(["g++", "-O1", "-o", tmp_path / "law", tmp_path / "law.cpp"], check=True)
    states = np.array([[1, 1, 1], [0.9, 1.1, 0.3], [1.2, 0.8, 0.02], [1.0, 1.1, -0.4]])
    asked = "\n".join(" ".join(map(str, [*s, MU, LA])) for s in states)
    out = subprocess.run([tmp_path / "law"], input=asked, check=True, capture_output=True, text=True).stdout
    for s, line in zip(states, out.splitlines(), strict=True):
        got = np.array(line.split(), float)
        assert got[0] == pytest.approx(energy(s), rel=1e-4, abs=1e-3)
        assert got[1:4] == pytest.approx(slope(energy, s, 1e-6), rel=1e-4, abs=0.01)
        assert got[4:].reshape(3, 3) == pytest.approx(
            slope(lambda x: slope(energy, x, 1e-5), s, 1e-4), rel=1e-3, abs=0.5
        )


def test_a_crushed_cell_is_pushed_back() -> None:
    pressure = [slope(energy, np.array([1, 1, h]), 1e-6)[2] for h in (0.2, 0.06, 0.05, 0.04, -0.5)]
    assert (np.diff(pressure) < 0).all(), "harder and harder, also when it is inside out"


def test_the_patch_says_what_it_changes() -> None:
    assert re.findall(r"^\+\+\+ b/(\S+)", PATCH, re.MULTILINE) == [
        "crates/ppf-cts-solver/src/kernels/energy/model/snhk.hpp"
    ]
    assert "CHANGED by real2sim" in PATCH, "Apache-2.0, section 4 (b)"


def test_what_goes_into_the_image_is_pinned() -> None:
    text = (HERE / "Dockerfile").read_text()
    assert all("@sha256:" in line for line in text.splitlines() if line.startswith("FROM"))
    assert (
        f"TAG={zozo.RELEASE} " in text
        and re.search(r"COMMIT=[0-9a-f]{40}\b", text)
        and re.search(r"SHA256=[0-9a-f]{64}\b", text)
    )
    assert "'!/blender_addon'" in text and re.search(r"rm -r \S+ examples", text), "GPL"
