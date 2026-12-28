"""What a crash laboratory recorded: channels as text after ISO 13499, one zip for a test, in SI units, and the filter of SAE J211."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

QUIET_S = -0.002  # until then after the trigger nothing has happened: what a channel shows before it is its offset
RUN_IN = 0.02  # s: what the filter is fed with beyond both ends


@dataclass(frozen=True)
class Channel:
    number: int
    name: str  # the laboratory's words, "LEFT REAR SEAT CROSSMEMBER X"
    t: np.ndarray  # (M,) s after the trigger, evenly spaced
    x: np.ndarray  # (M,) in SI units, without its offset


def read(path: str | Path) -> list[Channel]:
    """All channels of a test, in their order. What is no good was cut off by the laboratory, so some are shorter than others."""
    made = []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if number := re.search(r"\.(\d{3})$", name):
                made.append(_channel(int(number[1]), archive.read(name).decode("latin1")))
    if not made:
        raise ValueError(f"{path} holds no channel: there is no file that ends in .001")
    return made


def _channel(number: int, text: str) -> Channel:
    head: dict[str, str] = {}
    lines = text.splitlines()
    for first, line in enumerate(lines):
        key, colon, value = line.partition(":")
        if not colon:
            break
        key = key.strip()
        head[key] = f"{head[key]} {value.strip()}" if key in head else value.strip()  # a comment may take two lines
    x = np.array(lines[first:], float)
    t = float(head["Time of first sample"]) + float(head["Sampling interval"]) * np.arange(len(x))
    before = t < QUIET_S
    return Channel(number, head["Comments"], t, x - (x[before].mean() if before.any() else 0.0))


def one(channels: list[Channel], words: str) -> Channel:
    """The one channel whose name begins with these words."""
    found = [c for c in channels if c.name.startswith(words)]
    if len(found) != 1:
        raise KeyError(f"{len(found)} channels are called {words!r}")
    return found[0]


def low_pass(x: np.ndarray, dt: float, channel_class: float) -> np.ndarray:
    """The filter of SAE J211 for a channel frequency class: Butterworth, two poles, forth and back, so that nothing is moved in time.
    Beyond both ends the curve goes on as it began and ended."""
    from scipy.signal import lfilter, lfilter_zi

    wa = np.tan(2 * np.pi * channel_class * 2.0775 * dt / 2)
    size = 1 + np.sqrt(2) * wa + wa**2
    b = np.array([1, 2, 1]) * wa**2 / size
    a = np.array([1, 2 * (wa**2 - 1) / size, (1 - np.sqrt(2) * wa + wa**2) / size])
    more = round(RUN_IN / dt)
    y, start = np.pad(np.asarray(x, float), more, mode="edge"), lfilter_zi(b, a)
    for _ in range(2):
        y = lfilter(b, a, y, zi=start * y[0])[0][::-1]
    return y[more:-more]
