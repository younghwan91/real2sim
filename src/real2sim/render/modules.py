"""`render.frames`: the rollout as the clip's camera would have filmed it. Draws with Blender 5.3.1 (GNU GPL)."""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

import numpy as np

from ..contract import Appearance, Assets, Camera, Frames, Job, Refused, Rollout, Runtime, module

CHUNK = 8  # frames of one call; each call starts a Blender of its own, which takes as long as two or three frames
PREVIEW = 16  # samples


@module(
    "render.frames",
    inputs={"assets": Assets, "camera": Camera, "appearance": Appearance, "rollout": Rollout},
    outputs={"frames": Frames},
    params={
        "frames": None,  # [first, last] of the clip, both included; None: all
        "pick": None,  # or just these frames of the clip, [0, 95, 150]
        "samples": 64,  # rays per pixel
        # plate: real pixels of table and wall, their light changed by the things; full: table and wall drawn as well, from
        # the paint and the lamps that make them look as in the plate; preview: `plate` with few samples
        "mode": "plate",
    },
    runtime=Runtime(where="modal", image="render", gpu="T4", cpu=2, memory_gb=8, timeout_s=900),
)
def frames(job: Job) -> None:
    camera, rollout = job.load("camera"), job.load("rollout")
    first, last = job.params["frames"] or (0, len(camera.t) - 1)
    numbers = sorted(set(job.params["pick"] or range(first, last + 1)))
    if not numbers or numbers[0] < 0 or numbers[-1] >= len(camera.t):
        raise Refused("no_such_frames", f"the clip has the frames 0 to {len(camera.t) - 1}")
    if job.params["mode"] not in ("plate", "full", "preview"):
        raise ValueError(f"mode is plate, full or preview, not {job.params['mode']}")
    last = camera.t[numbers[-1]]
    if last > rollout.t[-1] + 1e-3:
        raise Refused("rollout_too_short", f"it ends at {rollout.t[-1]:.3f} s, the last frame is at {last:.3f} s")
    done = job.map(draw, [numbers[i : i + CHUNK] for i in range(0, len(numbers), CHUNK)])
    images = job.scratch / "images"
    images.mkdir()
    pictures = [picture for part in done for picture in part["pictures"]]
    for k, picture in enumerate(pictures):
        (images / f"{k:06d}.png").write_bytes(picture["png"])
    seconds = sum(part["seconds"] for part in done) / len(numbers)
    share, relit = (float(np.mean([picture[name] for picture in pictures])) for name in ("plate_share", "relit_share"))
    job.save("frames", Frames(images, camera.size, camera.t[numbers], job.params["mode"], share, relit,
                              done[0]["renderer"], seconds))  # fmt: skip
    job.note(
        device=done[0]["device"], seconds_per_frame=round(seconds, 2), frames=len(numbers), pictures=done[0]["took"]
    )


def draw(job: Job, numbers: list[int]) -> dict[str, Any]:
    """The finished pictures of these clip frames."""
    from concurrent.futures import ThreadPoolExecutor

    from .layers import empty, layers, studio

    began = time.perf_counter()
    assets, camera, look, rollout = (job.load(name) for name in ("assets", "camera", "appearance", "rollout"))
    mode = job.params["mode"]
    samples = PREVIEW if mode == "preview" else job.params["samples"]
    behind = replace(look, plate=empty(assets, camera, look, rollout, samples=samples)) if mode == "full" else look
    with ThreadPoolExecutor(1) as darkroom:  # develops one picture while the next one is drawn
        waiting = []
        for n in numbers:
            now = layers(assets, camera, look, rollout, float(camera.t[n]), samples=samples)
            waiting.append(darkroom.submit(develop, now, behind, n))
        pictures = [picture.result() for picture in waiting]
    if mode == "full":  # no pixel is a real one
        pictures = [picture | {"plate_share": 0.0, "relit_share": 0.0} for picture in pictures]
    about = studio().blender.about
    return {"pictures": pictures, "seconds": time.perf_counter() - began, "device": about["device"],
            "renderer": f"cycles@{about['blender']}", "took": studio().took[:4]}  # fmt: skip


def develop(now: Any, look: Appearance, number: int) -> dict[str, Any]:
    """Layers of light -> the picture as a PNG file, and how much of it is real pixels, untouched or relit."""
    import cv2

    from ..contract.look import behind, finish

    picture = np.round(finish(now, look, number) * 255).astype(np.uint8)
    png = cv2.imencode(".png", picture[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
    changed = np.abs(behind(now, look).mean(-1) / np.maximum(look.plate.mean(-1), 1e-6) - 1) > 0.05
    real = 1 - now.alpha
    return {"png": png, "plate_share": float(real.mean()), "relit_share": float((real * changed).mean())}
