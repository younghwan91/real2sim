"""A small event: a block that glides over a speckled table and throws a shadow."""

import numpy as np

W, H, FPS = 160, 96, 30.0
WINDOWS = {"a": [0, 2, 4, 6], "b": [8, 9, 10, 11], "c": [12, 13, 14, 15], "d": [16, 17, 18, 19]}
CROPS = {"left": [0, 20], "right": [80, 20], "middle": [40, 24], "low": [30, 48], "whole": []}
SIGHT = {
    "sharpened": ["left", "right", "middle", "low"],
    "saturated": ["left", "right", "middle", "whole"],
    "smoothed": ["left", "right", "middle", "low"],
    "weak_shadows": ["left", "right", "middle", "low"],
    "floating": ["left", "right", "middle", "low"],
}
PARAMS = {"windows": WINDOWS, "crops": CROPS, "sight": SIGHT}


def picture(f: int, take: int) -> tuple[np.ndarray, np.ndarray]:
    """(frame, mask of the block)."""
    grain = np.random.default_rng(1).integers(-12, 13, (H, W, 1))
    frame = np.clip(np.array([150, 120, 80]) + grain, 0, 255)
    x = 20 + 3 * f + 5 * take
    frame[62:70, x - 6 : x + 26] = frame[62:70, x - 6 : x + 26] * 0.6
    things = np.zeros((H, W), bool)
    things[34:64, x : x + 20] = True
    texture = np.random.default_rng(2).integers(-9, 10, (H, W, 1))
    frame = np.where(things[..., None], np.clip(np.array([200, 60, 40]) + texture, 0, 255), frame)
    return frame.astype(np.uint8), things
