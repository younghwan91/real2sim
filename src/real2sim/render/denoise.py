"""OpenImageDenoise 2.5.0 (Apache-2.0), the library that comes with Blender, for the light Blender leaves noisy.

Cycles cleans only its main picture. Light and gloss on the surfaces of the plate come as separate passes, and they are
cleaned here through the C interface (doc/api.md of the library, v2.5.0).
"""

from __future__ import annotations

import ctypes
import functools
from ctypes import c_bool, c_char_p, c_int, c_size_t, c_void_p

import cv2
import numpy as np

LIBRARY = "/opt/blender/lib/libOpenImageDenoise.so.2"
FLOAT3 = 3  # OIDN_FORMAT_FLOAT3
FRAME = 32  # px of mirrored picture around the picture: at its border the network makes up to a third too much or too little
KEPT = 4  # sizes of pictures for which the filter stays ready
HIGH, FAST = 6, 4  # OIDN_QUALITY_HIGH and _FAST
_filters: dict[tuple[int, int, int], tuple[int, dict[str, int]]] = {}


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
        ("oidnSetFilterInt", None, [c_void_p, c_char_p, c_int]),
        ("oidnCommitFilter", None, [c_void_p]),
        ("oidnExecuteFilter", None, [c_void_p]),
        ("oidnReleaseFilter", None, [c_void_p]),
        ("oidnReleaseBuffer", None, [c_void_p]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    device = lib.oidnNewDevice(0)  # OIDN_DEVICE_TYPE_DEFAULT
    lib.oidnCommitDevice(device)
    return lib, device


def _filter(height: int, width: int, quality: int) -> tuple[int, dict[str, int]]:
    if (height, width, quality) in _filters:
        return _filters[height, width, quality]
    lib, device = _library()
    if len(_filters) == KEPT:
        old, buffers = _filters.pop(next(iter(_filters)))
        lib.oidnReleaseFilter(old)
        for buffer in buffers.values():
            lib.oidnReleaseBuffer(buffer)
    filter_ = lib.oidnNewFilter(device, b"RT")
    buffers = {}
    for name in ("color", "albedo", "normal", "output"):
        buffers[name] = lib.oidnNewBuffer(device, height * width * 12)
        lib.oidnSetFilterImage(filter_, name.encode(), buffers[name], FLOAT3, width, height, 0, 0, 0)
    lib.oidnSetFilterBool(filter_, b"hdr", True)
    lib.oidnSetFilterBool(filter_, b"cleanAux", True)  # planes seen without lens noise: the guides carry none
    lib.oidnSetFilterInt(filter_, b"quality", quality)
    lib.oidnCommitFilter(filter_)
    _filters[height, width, quality] = filter_, buffers
    return filter_, buffers


def clean(light: np.ndarray, normal: np.ndarray, surface: np.ndarray, quick: bool = False) -> np.ndarray:
    """(H, W, 3) linear light without its noise. `normal` (H, W, 3) and `surface` (H, W), 1 where there is any, say where
    edges are real. `quick`: with a smaller network, on a computer without a graphics card."""
    lib, device = _library()
    framed = {
        name: cv2.copyMakeBorder(np.asarray(image, np.float32), *[FRAME] * 4, cv2.BORDER_REFLECT)
        for name, image in (("color", light), ("albedo", np.repeat(surface[..., None], 3, -1)), ("normal", normal))
    }
    height, width = framed["color"].shape[:2]
    filter_, buffers = _filter(height, width, FAST if quick else HIGH)
    for name, data in framed.items():
        lib.oidnWriteBuffer(buffers[name], 0, data.nbytes, data.ctypes.data)
    lib.oidnExecuteFilter(filter_)
    out = np.empty((height, width, 3), np.float32)
    lib.oidnReadBuffer(buffers["output"], 0, out.nbytes, out.ctypes.data)
    message = c_char_p()
    if lib.oidnGetDeviceError(device, ctypes.byref(message)):
        raise RuntimeError(f"OpenImageDenoise: {message.value.decode()}")
    return out[FRAME:-FRAME, FRAME:-FRAME].copy()
