"""SAM 3.1 (versions in `image.py`) as a tracker: a score for every pixel of every frame, for several things at once.

Things whose prompts lie in the same frame are followed together, from there to both ends of the clip; what the network makes
of a picture is computed once and kept for all of them. The frame of a prompt is looked at twice, the second time like any
other: that corrects a rough prompt. A thing named by words is looked for in one frame by the detector and then followed like
the others. Runs in the container only.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from ...segment.prompts import Prompt
from ..makers import MODELS

SIDE, GRID = 1008, 288  # px: the square picture that the model looks at, and the scores it gives
SURE = 0.5  # of the detector, below which a thing named by words was not found


def load() -> Any:
    weights = str(MODELS["sam31"].weights() / "sam3.1_multiplex.pt")
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    predictor = build_sam3_multiplex_video_predictor(weights, use_fa3=False, async_loading_frames=False)
    # Tracker and detector share one network, which the builder gives to the detector only.
    predictor.model.tracker.model.backbone = predictor.model.detector.backbone
    return predictor


def track(
    predictor: Any, frames: np.ndarray, size: tuple[int, int], prompts: dict[str, Prompt]
) -> dict[str, np.ndarray]:
    """Per thing scores (F, 288, 288), above 0 where it is seen; the grid covers the whole picture.

    `frames` is (F, 1008, 1008, 3) uint8, the whole picture squeezed into a square; `size` is the (width, height) that the
    prompts are measured in. A prompt has a box or points, or in `changed` a mask (H, W) to start from.
    """
    import torch

    tracker = predictor.model.tracker.model
    encode = _encoder(tracker, frames)
    scores = {name: np.full((len(frames), GRID, GRID), -100, np.float16) for name in prompts}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for start in sorted({prompt.frame for prompt in prompts.values()}):
            here = {name: prompt for name, prompt in prompts.items() if prompt.frame == start}
            onwards, back = range(start, len(frames)), range(start, -1, -1)
            for way in (onwards, back) if start else (onwards,):
                order = [start, *way]
                state = tracker.init_state(size[1], size[0], len(order), cached_features=_Kept(encode, order))
                for number, prompt in enumerate(here.values()):
                    _ask(tracker, state, number, prompt, size)
                tracker.propagate_in_video_preflight(state)
                for step, _, low, *_ in tracker.propagate_in_video(state, 0, None, False, tqdm_disable=True):
                    if step:
                        for number, name in enumerate(here):
                            scores[name][order[step]] = low[number, 0].float().clamp(-100, 100).cpu().numpy()
    return scores


def _ask(tracker: Any, state: dict, number: int, prompt: Prompt, size: tuple[int, int]) -> None:
    import torch

    if prompt.changed is not None:
        tracker.add_new_masks(state, 0, [number], torch.from_numpy(prompt.changed[None].astype(np.float32)))
        return
    places, kinds = [], []
    if prompt.box:
        places, kinds = [prompt.box[:2], prompt.box[2:]], [2, 3]
    places, kinds = [*places, *prompt.points], [*kinds, *[1] * len(prompt.points)]
    share = torch.tensor(np.array(places, np.float32) / np.array(size, np.float32))
    tracker.add_new_points(state, 0, number, share, torch.tensor(kinds, dtype=torch.int32), clear_old_points=True)


class _Kept(dict):
    """What the tracker looks up for a step, made from the picture that belongs to it when it is asked for."""

    def __init__(self, encode: Callable[[int], tuple], order: list[int]) -> None:
        super().__init__()
        self.encode, self.order = encode, order

    def get(self, step: int, _default: Any = None) -> tuple:
        return self.encode(self.order[step])


def _encoder(tracker: Any, frames: np.ndarray) -> Callable[[int], tuple]:
    import torch
    from sam3.model.data_misc import NestedTensor

    places = {}  # the encoder's position codes, the same for every frame and large

    @functools.lru_cache(maxsize=400)
    def encode(frame: int) -> tuple:
        picture = torch.from_numpy(frames[frame].copy()).cuda().permute(2, 0, 1)[None].float() / 127.5 - 1
        made = tracker.forward_image(
            NestedTensor(tensors=picture, mask=None), need_interactive_out=True, need_propagation_out=True
        )
        for kind, part in made.items():
            part["vision_pos_enc"] = places.setdefault(kind, part["vision_pos_enc"])
        return picture, made

    return encode


def named(predictor: Any, picture: np.ndarray, words: str) -> tuple[np.ndarray, np.ndarray]:
    """(masks (N, H, W) bool, how sure (N,)) of everything in a picture (H, W, 3) that the words fit, the surest first."""
    import torch
    from PIL import Image

    # Not through `start_session` of the predictor: at the pinned commit it passes an argument that the model has not got.
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        state = predictor.model.init_state(resource_path=[Image.fromarray(picture)])
        _, found = predictor.model.add_prompt(state, frame_idx=0, text_str=words)
    sure = np.asarray(found["out_probs"], float)
    order = np.argsort(-sure)
    return np.asarray(found["out_binary_masks"], bool).reshape(-1, *picture.shape[:2])[order], sure[order]
