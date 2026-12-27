"""Memor (versions in `image.py`) on one still picture, or on a few of a scene that does not move. Runs in the container only."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..makers import MODELS

SIDE, PATCH = 512, 16  # px: the longer side of the picture it looks at, and what both sides are multiples of


@dataclass
class View:
    """What the model says about one picture."""

    xyz: np.ndarray  # (h, w, 3) in the camera's axes: x right, y down, z forward; metres, as far as it knows
    confidence: np.ndarray  # (h, w) 1 where it has an answer, 0 elsewhere: it gives no finer one for a single picture
    K: np.ndarray  # (3, 3) in px of the picture it was given, the first pixel's centre at 0.5
    T: np.ndarray  # (4, 4) from this camera's axes to those of the first picture


def load() -> Any:
    """Its weights in half precision, heads and norms in full, and the exact way of reading its memory: the shortcuts are for
    long sequences."""
    import torch
    from memor import InferenceConfig, MemorInference

    return MemorInference.from_checkpoint(
        MODELS["memor"].weights() / "model.safetensors",
        compute_dtype=torch.bfloat16,
        fold_weights=True,
        store_weights_in_compute_dtype=True,
        inference_config=InferenceConfig(backend="exact_optimized", compute_dtype=torch.bfloat16),
    )


def look(model: Any, pictures: Sequence[np.ndarray]) -> list[View]:
    """`pictures`: (H, W, 3) uint8 as shown, all of one size and of one still scene."""
    import torch
    from PIL import Image

    height, width = pictures[0].shape[:2]
    w, h = (max(PATCH, round(side * SIDE / max(height, width) / PATCH) * PATCH) for side in (width, height))
    small = [
        np.asarray(Image.fromarray(p).resize((w, h), Image.Resampling.BICUBIC), np.float32) / 255 for p in pictures
    ]
    given = torch.from_numpy(np.stack(small)).permute(0, 3, 1, 2)
    with model.build_memory(given) as memory:
        said = model.geometry_decoder.decode(memory).to_numpy()
    return [
        View(xyz, seen.astype(np.float32), to_picture(K, (width / w, height / h)), T)
        for xyz, seen, K, T in zip(
            said["local_points"], said["mask"], said["intrinsics"], said["camera_to_world"], strict=True
        )
    ]


def to_picture(K: np.ndarray, factor: tuple[float, float]) -> np.ndarray:
    """Its intrinsics put the first pixel's centre at 0 of the small picture, ours at 0.5 of the given one."""
    x, y = factor
    return np.array([[K[0, 0] * x, 0, (K[0, 2] + 0.5) * x], [0, K[1, 1] * y, (K[1, 2] + 0.5) * y], [0, 0, 1]])
