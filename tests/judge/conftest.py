"""Two small takes of one event, as artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from two_takes import FPS, H, W, picture

from real2sim.contract import Clip, Frames, Masks, ObjectInfo, media


@pytest.fixture(scope="session")
def takes(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """`clip`, `masks`, `clip2`, `masks2`, and as stand-ins for a render `same` (the real frames of take 1) and `other` (them with
    the colours turned)."""
    folder = tmp_path_factory.mktemp("takes")
    made: dict[str, Path] = {}
    t = np.arange(20) / FPS
    for take, name in ((0, ""), (1, "2")):
        shots = [picture(f, take) for f in range(len(t))]
        media.write_video(folder / f"take{name}.mp4", [frame for frame, _ in shots], FPS, crf=1)
        clip = Clip(folder / f"take{name}.mp4", (W, H), t, holdout=take == 1)
        made[f"clip{name}"] = clip.save(folder / f"clip{name}")
        bits = {"block": Masks.pack(np.stack([things for _, things in shots]))}
        masks = Masks([ObjectInfo("block", "red block", "dynamic")], (W, H), np.arange(len(t)), bits)
        made[f"masks{name}"] = masks.save(folder / f"masks{name}")
    real = Clip.load(made["clip"]).read()
    for name, frames in (("same", real), ("other", real[..., ::-1])):
        (folder / name / "images").mkdir(parents=True)
        for f, frame in enumerate(frames):
            media.write_image(folder / name / "images" / f"{f:06d}.png", frame)
        made[name] = Frames(folder / name / "images", (W, H), t, renderer="test@1").save(folder / f"frames_{name}")
    return made
