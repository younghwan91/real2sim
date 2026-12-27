"""OpenImageDenoise 2.5.0 (Apache-2.0), the library that comes with Blender, for the light Blender leaves noisy.

Cycles cleans only its main picture. Light and gloss on the surfaces of the plate come as separate passes, and they are
cleaned here through the C interface (doc/api.md of the library, v2.5.0).
"""

from __future__ import annotations

import ctypes
import functools
from ctypes import c_bool, c_char_p, c_int, c_size_t, c_void_p

import numpy as np

LIBRARY = "/opt/blender/lib/libOpenImageDenoise.so.2"
FLOAT3 = 3  # OIDN_FORMAT_FLOAT3


@functools.cache
def _library() -> tuple[ctypes.CDLL, int]:
    """The library and its fastest device, the GPU where there is one."""
    lib = ctypes.CDLL(LIBRARY)
    for name, result, arguments in (
        ("oidnNewDevice", c_void_p, [c_int]),
        ("oidnCommitDevice", None, [c_void_p]),
        ("oidnGetDeviceError", c_int, [c_void_p, ctypes.POINTER(c_char_p)]),
        ("oidnNewBuffer", c_void_p, [c_void_p, c_size_t]),
        ("oidnWriteBuffer", None, [c_void_p, c_size_t, c_size_t, c_void_p]),
        ("oidnReadBuffer", None, [c_void_p, c_size_t, c_size_t, c_void_p]),
        ("oidnNewFilter", c_void_p, [c_void_p, c_char_p]),
        ("oidnSetFilterImage", None, [c_void_p, c_char_p, c_void_p, c_int, *[c_size_t] * 5]),
        ("oidnSetFilterBool", None, [c_void_p, c_char_p, c_bool]),
        ("oidnCommitFilter", None, [c_void_p]),
        ("oidnExecuteFilter", None, [c_void_p]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    device = lib.oidnNewDevice(0)  # OIDN_DEVICE_TYPE_DEFAULT
    lib.oidnCommitDevice(device)
    return lib, device


@functools.lru_cache(4)
def _filter(height: int, width: int) -> tuple[int, dict[str, int]]:
    lib, device = _library()
    filter_ = lib.oidnNewFilter(device, b"RT")
    buffers = {}
    for name in ("color", "albedo", "normal", "output"):
        buffers[name] = lib.oidnNewBuffer(device, height * width * 12)
        lib.oidnSetFilterImage(filter_, name.encode(), buffers[name], FLOAT3, width, height, 0, 0, 0)
    lib.oidnSetFilterBool(filter_, b"hdr", True)
    lib.oidnSetFilterBool(filter_, b"cleanAux", True)  # planes seen without lens noise: the guides carry none
    lib.oidnCommitFilter(filter_)
    return filter_, buffers


def clean(light: np.ndarray, normal: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """(H, W, 3) linear light without its noise. `normal` (H, W, 3) and `surface` (H, W), 1 where there is any, say where
    edges are real."""
    lib, device = _library()
    filter_, buffers = _filter(*light.shape[:2])
    albedo = np.repeat(surface[..., None], 3, -1)
    for name, image in (("color", light), ("albedo", albedo), ("normal", normal)):
        data = np.ascontiguousarray(image, np.float32)
        lib.oidnWriteBuffer(buffers[name], 0, data.nbytes, data.ctypes.data)
    lib.oidnExecuteFilter(filter_)
    out = np.empty(light.shape, np.float32)
    lib.oidnReadBuffer(buffers["output"], 0, out.nbytes, out.ctypes.data)
    message = c_char_p()
    if lib.oidnGetDeviceError(device, ctypes.byref(message)):
        raise RuntimeError(f"OpenImageDenoise: {message.value.decode()}")
    return out
