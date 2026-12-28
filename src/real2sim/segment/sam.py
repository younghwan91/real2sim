"""SAM 2.1 as a tracker: one prompt per object, a score for every pixel of every frame.

Runs in the image `segment`, which pins the code and the weights (both Apache-2.0), or without a graphics card where somebody
has put both (`.github/actions/ready`): the same masks, a hundred times slower. Objects are followed one by one,
from the frame of their prompt to both ends of the clip. What the image encoder makes of a frame is kept for all of
them, and a frame in which nothing has changed around an object is not looked at again.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from ..contract import Refused
from .image import WEIGHTS
from .prompts import Prompt

SIDE, GRID = 1024, 256  # pixels; the square picture that the model looks at, and the scores it gives
CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
OVERRIDES = [
    # Take the best of three masks when the single one is not stable: the authors' setting.
    "++model.sam_mask_decoder_extra_args.dynamic_multimask_via_stability=true",
    "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_delta=0.05",
    "++model.sam_mask_decoder_extra_args.dynamic_multimask_stability_thresh=0.98",
    "++model.binarize_mask_from_pts_for_mem_enc=true",
]


def track(frames: np.ndarray, size: tuple[int, int], prompts: dict[str, list[Prompt]]) -> dict[str, np.ndarray]:
    """Per object scores (F, 256, 256), above 0 where it is seen; the grid covers the whole picture.

    `frames` is (F, 1024, 1024, 3) uint8, the whole picture squeezed into a square; `size` is the (width, height) that
    the prompts are measured in.
    """
    import torch
    from sam2 import sam2_video_predictor
    from sam2.build_sam import build_sam2_video_predictor

    # The library reads its frames from files and keeps the features of one frame; both are done here instead.
    sam2_video_predictor.load_video_frames = lambda video_path, **_: (video_path, size[1], size[0])
    sam2_video_predictor.tqdm = lambda items, **_: items
    device, number = _device()
    options = {"hydra_overrides_extra": OVERRIDES, "apply_postprocessing": False}
    model = build_sam2_video_predictor(CONFIG, WEIGHTS, device=device, **options)
    encode = _encoder(model, frames)
    small = np.stack([cv2.resize(frame, (GRID, GRID), interpolation=cv2.INTER_AREA) for frame in frames])
    scores = {}
    with torch.inference_mode(), torch.autocast(device, dtype=number, enabled=device == "cuda"):
        for name, choices in prompts.items():
            prompt, mask = choices[0], None
            if prompt.changed is not None:
                found = [_whole_things(model, frames[choice.frame], size, choice) for choice in choices]
                best = int(np.argmax([thing.sum() for thing in found]))
                prompt, mask = choices[best], found[best]
                if not mask.any():
                    raise Refused(
                        "no_prompt", f"{name}: what moves first is no clear thing; write a prompt in the recipe"
                    )
            scores[name] = _follow(model, encode, small, prompt, mask)
    return scores


def _device() -> tuple[str, Any]:
    """Where the model runs, and in which numbers: a processor has no fast way with short ones."""
    import torch

    return ("cuda", torch.float16) if torch.cuda.is_available() else ("cpu", torch.float32)


def _encoder(model: Any, frames: np.ndarray) -> Callable[[int], tuple]:
    import torch

    device, number = _device()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[:, None, None]
    places = {}  # the encoder's position codes, the same for every frame and large

    @functools.lru_cache(maxsize=600)  # 9 MB of the GPU's memory per frame, 18 without one
    def encode(index: int) -> tuple:
        picture = torch.from_numpy(frames[index].copy()).to(device).permute(2, 0, 1) / 255
        made = model.forward_image(((picture - mean) / std)[None])
        made["vision_pos_enc"] = places.setdefault("all", made["vision_pos_enc"])
        made["backbone_fpn"] = [layer.to(number) for layer in made["backbone_fpn"]]
        return None, *model._prepare_backbone_features(made)

    return encode


def _whole_things(model: Any, picture: np.ndarray, size: tuple[int, int], prompt: Prompt) -> np.ndarray:
    """Everything at the prompt's points that changed as a whole, as one mask (H, W)."""
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    asked = SAM2ImagePredictor(model)
    asked.set_image(picture)
    found = np.zeros_like(prompt.changed)
    for point in prompt.points:
        place = np.array([point]) * SIDE / size
        for mask, sure in zip(*asked.predict(place, np.array([1]), multimask_output=True)[:2], strict=True):
            thing = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
            if sure > 0.3 and (thing & prompt.changed).sum() > 0.75 * thing.sum():
                found |= thing
    return found


def _follow(
    model: Any, encode: Callable[[int], tuple], small: np.ndarray, prompt: Prompt, mask: np.ndarray | None
) -> np.ndarray:
    count = len(small)
    scores = np.full((count, GRID, GRID), -100, np.float16)
    onwards, back = range(prompt.frame, count), range(prompt.frame, -1, -1)
    for way in (onwards, back) if prompt.frame else (onwards,):
        # The model sees the frame of the prompt twice, the second time like any other: that corrects a rough prompt.
        seen = [prompt.frame]
        model._get_image_feature = lambda state, frame_idx, batch_size, seen=seen: encode(seen[frame_idx])
        state = model.init_state(range(count + 1))
        if mask is not None:
            model.add_new_mask(state, 0, 0, mask)
        else:
            points = {"points": prompt.points, "labels": [1] * len(prompt.points)} if prompt.points else {}
            model.add_new_points_or_box(state, 0, 0, box=prompt.box, **points)
        for frame in way:
            if frame != prompt.frame and not _changed(small[frame], small[seen[-1]], scores[seen[-1]]):
                scores[frame] = scores[seen[-1]]
                continue
            seen.append(frame)
            for _ in model.propagate_in_video(state, len(seen) - 1, max_frame_num_to_track=0):
                pass
            made = state["output_dict_per_obj"][0]["non_cond_frame_outputs"][len(seen) - 1]
            scores[frame] = made["pred_masks"][0, 0].float().clamp(-100, 100).cpu().numpy()
    return scores


def _changed(now: np.ndarray, then: np.ndarray, score: np.ndarray) -> bool:
    """Whether the picture differs on the object or close to it; anywhere when the object is not there."""
    near = cv2.dilate((score > 0).astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    if not near.any():
        near[:] = True
    return bool((np.abs(now[near].astype(np.int16) - then[near]).max(-1) > 6).sum() > 2)
