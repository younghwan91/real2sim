"""The few functions of Warp that `laws.py` uses, in numpy, so that the very text that Newton runs is tested here as
well.

Warp and Newton are only there in the container. Numbers have 64 bits here and 32 there.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest import mock

import numpy as np

import real2sim.engines.newton as adapter


class vec3:
    def __new__(cls, *x: float) -> np.ndarray:
        return np.array(x if len(x) == 3 else [*x] * 3, float)


class vec2:
    def __new__(cls, *x: float) -> np.ndarray:
        return np.array(x, float)


def normalize(x: np.ndarray) -> np.ndarray:
    size = np.linalg.norm(x)
    return x / size if size > 0 else 0 * x


def laws() -> ModuleType:
    """`real2sim.engines.newton.laws` on this stand-in."""
    warp = ModuleType("warp")
    warp.vec2, warp.vec3, warp.normalize = vec2, vec3, normalize
    warp.func = warp.constant = lambda x: x
    warp.identity = lambda n, dtype: np.eye(n, dtype=dtype)
    warp.min, warp.max, warp.abs, warp.length, warp.pow = min, max, abs, np.linalg.norm, pow
    for name in ("dot", "cross", "outer", "sqrt", "log", "floor", "cos", "sin"):
        setattr(warp, name, getattr(np, name))
    warp.atan2 = np.arctan2
    spec = importlib.util.spec_from_file_location("laws_in_numpy", Path(adapter.__file__).with_name("laws.py"))
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, warp=warp):
        spec.loader.exec_module(module)
    return module
