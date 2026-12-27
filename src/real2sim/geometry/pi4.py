"""pi4 (see `image.py`) on one picture. One is better than the clip: with more frames of a camera that stands still, its
focal length gets worse and its camera starts to move. Everything but `load` and `look` stays on the host."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..contract import media
from .image import REVISION, WEIGHTS
from .start import Points

SIDE = 512  # px, the longer side of the picture it gets


def load() -> Any:
    from pi4 import Pi4

    return Pi4.from_pretrained(WEIGHTS, revision=REVISION).cuda().eval()


def look(model: Any, picture: np.ndarray, folder: Path) -> Points:
    """`picture` (H, W, 3) uint8 as shown. `folder` must be empty: pi4 reads the pictures it finds there."""
    import torch
    from pi4.io import load_images

    media.write_image(folder / "picture.png", picture)
    small, _ = load_images(folder, max_size=SIDE)
    given = torch.from_numpy(small.copy()).permute(0, 3, 1, 2).float().div_(255).unsqueeze(0).cuda()
    with torch.no_grad():
        said = model(given)
    xyz = (said["local_points"] * said["metric_scale"].reshape(-1, 1, 1, 1, 1))[0, 0]
    return Points(xyz.float().cpu().numpy(), said["confidence"][0, 0].float().cpu().numpy())
