"""RoboTracker: follows every pixel of a picture through a clip, trained on robots at work.

V. Shao et al., "RoboTrack", arXiv 2611.35306 (November 2026), Allen Institute for AI. Code and weights Apache-2.0; the network in it
is AllTracker, A. W. Harley et al., arXiv 2506.07310, MIT.
"""

from __future__ import annotations

import numpy as np

from ..network import Run

TERMS = "none: made with RoboTracker (arXiv 2611.35306), Apache-2.0"
SIZE = (512, 384)  # (width, height) of the pictures it was trained on
OWN = 1.05  # px of these pictures it is off in general, see `trust.py`
ROUNDS, LONG = 4, 128  # its makers' settings: rounds of refinement; clips longer than this go through a sliding window


def load() -> Run:
    import torch
    from robotrack.alltracker import Net
    from torch.nn.functional import grid_sample

    from .image import WEIGHTS

    device = "cuda"  # its code asks for one by name
    model = Net(seqlen=16, init_weights=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model"])
    model = model.to(device).eval()

    @torch.inference_mode()
    def run(clip: np.ndarray, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pictures = torch.from_numpy(clip).to(device).permute(0, 3, 1, 2).float()[None]
        forward = model.forward_sliding if len(clip) > LONG else model
        flow, sure, *_ = forward(pictures, iters=ROUNDS, sw=None, is_training=False)
        maps = torch.cat([flow[0], sure[0].prod(1, keepdim=True)], 1).float().cpu()  # (T, 3, h, w)
        at = torch.as_tensor(2 * places / SIZE - 1, dtype=torch.float32).expand(len(clip), 1, -1, 2)
        read = grid_sample(maps, at, align_corners=False, padding_mode="border")[:, :, 0].permute(0, 2, 1).numpy()
        return places + read[..., :2], read[..., 2]

    return run
