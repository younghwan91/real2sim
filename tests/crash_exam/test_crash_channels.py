"""What the laboratory wrote: read as it is, without its offset, and filtered as the standard says."""

from __future__ import annotations

import zipfile
from pathlib import Path

import drawn_crash as drawn
import numpy as np
import pytest

from real2sim.crash.exam import channels

LATE = """\
Channel code                :10WHELLE0000ACXP
Data status                 :questionable
Sampling interval           :1.0E-4
Comments                    :RIGHT BRAKE CALIPER X:NO VALID DATA COLLECTED
Comments                    :AFTER 40MS
Time of first sample        :-0.020000
"""


def test_a_channel_loses_its_offset_and_keeps_its_words(tmp_path: Path) -> None:
    path = tmp_path / "one.zip"
    before, after = [2.5] * 200, [2.5 - 100.0] * 400
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("05677\\05677.mme", "Laboratory name             :A TEST\n")
        archive.writestr("05677\\Channel\\05677.096", LATE + "\n".join(map(str, before + after)))
    (its,) = channels.read(path)
    assert its.number == 96 and its.name == "RIGHT BRAKE CALIPER X:NO VALID DATA COLLECTED AFTER 40MS"
    assert (its.t[0], its.t[-1]) == pytest.approx((-0.02, 0.0399))
    assert its.x[100] == pytest.approx(0) and its.x[-1] == pytest.approx(-100)
    assert channels.one([its], "RIGHT BRAKE CALIPER X") is its
    with pytest.raises(KeyError, match="0 channels"):
        channels.one([its], "LEFT")


def test_a_zip_without_channels_is_refused(tmp_path: Path) -> None:
    with zipfile.ZipFile(tmp_path / "empty.zip", "w") as archive:
        archive.writestr("read.me", "nothing")
    with pytest.raises(ValueError, match="no channel"):
        channels.read(tmp_path / "empty.zip")


@pytest.mark.parametrize(("channel_class", "corner"), [(60, 100.0), (180, 300.0)])
def test_the_filter_halves_the_power_where_the_standard_says(channel_class: float, corner: float) -> None:
    t = np.arange(0, 2, 1e-4)
    for hz, share in ((corner / 10, 1.0), (corner, np.sqrt(0.5)), (corner * 5, 0.0)):
        kept = channels.low_pass(np.sin(2 * np.pi * hz * t), 1e-4, channel_class)[5000:-5000]
        assert kept.std() * np.sqrt(2) == pytest.approx(share, abs=0.01)


def test_the_filter_moves_nothing_in_time() -> None:
    t = np.arange(-0.02, 0.1, 1e-4)
    pulse = np.exp(-(((t - 0.04) / 0.01) ** 2))
    assert t[channels.low_pass(pulse, 1e-4, 60).argmax()] == pytest.approx(0.04, abs=1e-4)


def test_the_drawn_channels_are_read_back(tmp_path: Path) -> None:
    car = drawn.car()
    went = drawn.course(car, drawn.impact())
    given = channels.read(drawn.channels(went, tmp_path))
    assert len(given) == 9
    t, x = went.signals["accel:engine_top:x"]
    its = channels.one(given, "TOP OF ENGINE X")
    assert np.interp(0.03 + drawn.LATE, its.t, its.x) == pytest.approx(np.interp(0.03, t, x), abs=0.5)
