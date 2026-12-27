"""The formula of the filling against closed-form answers. The compiled law is held against this formula when it is built."""

from __future__ import annotations

import hashlib
import re
import struct
from pathlib import Path

import numpy as np
import pytest

from real2sim.engines.superdex import filling, machine_code

LAWS = [(3400, 0, 0, 1), (2000, 0.1, 3, 1), (2600, 0.3, 1, 1), (1200, 0.1, 3, 0.01), (120, 0, 3, 1, 0.003)]
PATCH = Path(filling.__file__).with_name("filling.patch")


def bent(seed: int) -> np.ndarray:
    """A deformation gradient with stretches from 0.25 to 1.5."""
    rng = np.random.default_rng(seed)
    turns = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2)]
    F = turns[0] @ np.diag(rng.uniform(0.25, 1.5, 3)) @ turns[1]
    return F * np.sign(np.linalg.det(F))


@pytest.mark.parametrize("law", LAWS)
def test_the_stress_is_the_slope_of_the_energy(law: tuple) -> None:
    for seed in range(10):
        F, slope = bent(seed), np.zeros((3, 3))
        for at in np.ndindex(3, 3):
            step = np.zeros((3, 3))
            step[at] = 1e-6
            slope[at] = (filling.energy(F + step, *law) - filling.energy(F - step, *law)) / 2e-6
        assert filling.stress(F, *law) == pytest.approx(slope, abs=1e-5 * law[0])


@pytest.mark.parametrize("law", LAWS)
def test_nothing_is_stored_and_nothing_pulls_without_load(law: tuple) -> None:
    assert filling.energy(np.eye(3), *law) == pytest.approx(0, abs=1e-12)
    assert filling.stress(np.eye(3), *law) == pytest.approx(np.zeros((3, 3)), abs=1e-12)


@pytest.mark.parametrize("law", [law[:4] for law in LAWS if law[3] == 1])  # with less tension it gives way sideways
def test_young_and_poisson_are_those_of_a_small_push(law: tuple) -> None:
    pressure, wide = filling.squeezed(0.999, *law)
    assert -pressure / 1e-3 == pytest.approx(law[0], rel=5e-3)
    assert (wide - 1) / 1e-3 == pytest.approx(law[1], abs=2e-3)


@pytest.mark.parametrize("stretch", [0.9, 0.5, 0.2, 0.05])
def test_a_block_with_poisson_zero_keeps_its_width(stretch: float) -> None:
    pressure, wide = filling.squeezed(stretch, 1200, 0, 3)
    assert wide == pytest.approx(1)
    assert -pressure == pytest.approx(600 * (1 / stretch - stretch))


def test_a_filling_that_hardly_pulls_pushes_as_before() -> None:
    weak, full = (filling.squeezed(x, 1200, 0, 3, tension=t)[0] for x, t in ((1.3, 0.01), (1.3, 1)))
    assert weak == pytest.approx(0.01 * full)
    assert filling.squeezed(0.5, 1200, 0, 3, tension=0.01)[0] == pytest.approx(filling.squeezed(0.5, 1200, 0, 3)[0])


def test_a_cell_turned_inside_out_is_pushed_back() -> None:
    squeezed = [filling.stress(np.diag([1, 1, z]), 120, 0, 3, 1, 0.003)[2, 2] for z in (0.1, 0.01, 0.003, -0.01)]
    assert np.all(np.diff(squeezed) < 0) and squeezed[-1] < -1e5


def test_the_patch_says_what_it_changes() -> None:
    text = PATCH.read_text()
    files = re.findall(r"^\+\+\+ b/(\S+)", text, re.MULTILINE)
    assert [Path(f).name for f in files] == ["batched_active_neo_hookean.cpp", "filling.h"]
    assert "Added by real2sim, Apache-2.0" in text and "// real2sim:" in text, "Apache-2.0, section 4 (b)"


def test_the_digest_of_a_library_is_that_of_its_machine_code(tmp_path: Path) -> None:
    """What stands beside the code may change: SuperDex' own library holds the date on which it was built."""
    head = struct.pack("<16xHHIQQQIHHHHHH", 3, 62, 1, 0, 0, 200, 0, 64, 0, 0, 64, 3, 2)
    names = b"\0.text\0.shstrtab\0"

    def library(code: bytes, note: bytes) -> Path:
        rows = [(0, 0, 0), (1, 400, len(code)), (7, 80, len(names))]
        table = b"".join(struct.pack("<I20xQQ24x", *row) for row in rows)
        data = (b"\x7fELF\x02\x01" + head[6:]).ljust(80, b"\0") + names
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.so"
        path.write_bytes((data.ljust(200, b"\0") + table).ljust(400, b"\0") + code + note)
        return path

    first, later = (
        machine_code.digest(library(b"\x90\xc3", note)) for note in (b"built on Monday", b"built on Tuesday")
    )
    assert first == later == hashlib.sha256(b"\x90\xc3").hexdigest()
    assert machine_code.digest(library(b"\x90\x90\xc3", b"")) != first
    (tmp_path / "text").write_text("no library")
    with pytest.raises(ValueError, match="no 64-bit library"):
        machine_code.digest(tmp_path / "text")
