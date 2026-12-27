"""`render.skin`: what the things that move are painted with. `render.frames`: the rollout as the clip's camera would have filmed it.
Both draw with Blender 5.3.1 (GNU GPL)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ..contract import Appearance, Assets, Camera, Clip, Frames, Job, Masks, Poses, Refused, Rollout, Runtime, module

if TYPE_CHECKING:
    from .paint import Paint

CHUNK = 8  # frames of one call; each call starts a Blender of its own, which takes as long as two or three frames
PREVIEW = 16  # samples


@module(
    "render.skin",
    inputs={"clip": Clip, "masks": Masks, "camera": Camera, "assets": Assets, "poses": Poses, "appearance": Appearance},
    outputs={"appearance": Appearance},
    params={
        "frame": 0,  # everything lies still in it; the soft things carry its picture
        "photos": None,  # frames in which the rigid things are photographed, [0, 84]; None: `frame` alone
        "turns": 3,  # how often the drawing of `frame` is compared with the film
        "samples": 96,
    },
    runtime=Runtime(where="modal", image="render", gpu="T4", cpu=2, memory_gb=12, timeout_s=900),
)
def skin(job: Job) -> None:
    """Textures for everything that moves, under the lamps of `appearance`. A soft thing: the picture of one still frame, as paint and
    as light of its own. A rigid one that has texture coordinates and a mask in the named frames: photographs of it. What none of them
    shows keeps the paint it came with."""
    from .skin import Dresser

    clip, masks, camera, assets, poses, look = (job.load(name) for name in job.module.inputs)
    p = job.params
    photos = p["photos"] or [p["frame"]]
    if not all(0 <= n < len(clip) for n in (p["frame"], *photos)):
        raise Refused("no_such_frames", f"the clip has the frames 0 to {len(clip) - 1}")
    dresser = Dresser(clip, masks, camera, assets, poses, look, job.scratch / "textures", p["frame"], p["samples"])
    for n, asset in enumerate(a for a in assets.items if a.soft):
        job.note(**{asset.id: dresser.soft(asset.id, p["turns"], seed=n)})
    for asset in assets.items:
        if asset.role in ("dynamic", "driver", "drawn") and not asset.soft and asset.id not in dresser.hidden:
            job.note(**{asset.id: dresser.rigid(asset.id, photos)})
    job.save("appearance", dresser.look)
    job.note(not_painted=dresser.hidden)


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
    runtime=Runtime(where="modal", cpu=1, timeout_s=1800),
    items=Runtime(where="modal", image="render", gpu="T4", cpu=2, memory_gb=8, timeout_s=900),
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
    # A thing led along the film's way instead of by its own physics is a question to an engine, never a film.
    led = [i for i in rollout.driver_force if job.load("assets").get(i).role != "driver"]
    if led:
        raise Refused("no_result", f"{', '.join(led)} was moved by hand in this rollout")
    paint = job.map(mix_paint, [None])[0] if job.params["mode"] == "full" else None
    done = job.map(draw, [(numbers[i : i + CHUNK], paint) for i in range(0, len(numbers), CHUNK)])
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
    if paint:
        job.note(
            empty_scene_off_levels=round(paint.off, 2),
            mirror_weakened_share=round(float((paint.shine < 0.9).mean()), 3),
        )


def mix_paint(job: Job, _: None) -> Paint:
    from .paint import fit_paint

    given = (job.load(name) for name in ("assets", "camera", "appearance", "rollout"))
    return fit_paint(*given, samples=job.params["samples"])


def draw(job: Job, what: tuple[list[int], Paint | None]) -> dict[str, Any]:
    """The finished pictures of some clip frames."""
    from concurrent.futures import ThreadPoolExecutor

    from .layers import layers, studio
    from .paint import without_plate
    from .surfaces import filmed, settled

    began = time.perf_counter()
    assets, camera, look, rollout = (job.load(name) for name in ("assets", "camera", "appearance", "rollout"))
    numbers, paint = what
    samples = PREVIEW if job.params["mode"] == "preview" else job.params["samples"]
    rest = None
    if not paint and filmed(look) is not None:  # the run begins as the film did, with everything at rest
        rest = layers(assets, camera, look, rollout, float(rollout.t[0]), samples=samples)
    with ThreadPoolExecutor(1) as darkroom:  # develops one picture while the next one is drawn
        waiting = []
        for n in numbers:
            now = layers(assets, camera, look, rollout, float(camera.t[n]), samples=samples, paint=paint)
            now = settled(now, rest, look) if rest else now
            waiting.append(darkroom.submit(develop, now, without_plate(now, look) if paint else look, n))
        pictures = [picture.result() for picture in waiting]
    if paint:  # no pixel is a real one
        pictures = [picture | {"plate_share": 0.0, "relit_share": 0.0} for picture in pictures]
    about = studio().blender.about
    return {"pictures": pictures, "seconds": time.perf_counter() - began, "device": about["device"],
            "renderer": f"cycles@{about['blender']}", "took": studio().took[:4]}  # fmt: skip


def develop(now: Any, look: Appearance, number: int) -> dict[str, Any]:
    """Layers of light -> the picture as a PNG file, and how much of it is real pixels, untouched or relit."""
    import cv2

    from ..contract.look import behind, finish

    picture = np.round(finish(now, look, number, frame=number) * 255).astype(np.uint8)
    png = cv2.imencode(".png", picture[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
    changed = np.abs(behind(now, look).mean(-1) / np.maximum(look.plate.mean(-1), 1e-6) - 1) > 0.05
    real = 1 - now.alpha
    return {"png": png, "plate_share": float(real.mean()), "relit_share": float((real * changed).mean())}
