"""What the tests of the area need: a scene of our own in the benchmark's form, and small steps with a clip, numbers and a drawing."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from real2sim.contract import Clip, Frames, Job, Params, Quantity, Report, Runtime, media, module

SIDE, SPREAD = 120, 12  # px: the square, and how much lower it runs in the second take
FRAMES = 150


def crossing(lower: int = 0, still: bool = False) -> Iterator[np.ndarray]:
    """A light square crosses a grey picture."""
    for k in range(FRAMES):
        picture = np.full((720, 1280, 3), 90, np.uint8)
        x, y = 100 + (0 if still else 6 * k), 300 + lower
        picture[y : y + SIDE, x : x + SIDE] = 200
        yield picture


@module(
    "toy_iq.square",
    inputs={},
    outputs={"report": Report},
    runtime=Runtime(where="modal", image="iq", cpu=2, memory_gb=4, timeout_s=150),
)
def square(job: Job) -> None:
    """The benchmark's own code on films whose scores can be worked out by hand. No film of the benchmark is touched."""
    from physiq.binary_mask_generator import generate_mask, mask_name

    from real2sim.iq import films, official
    from real2sim.iq.benchmark import Takes

    def film(name: str, folder: str, **how) -> Path:
        (job.scratch / folder).mkdir(exist_ok=True)
        return films.write(job.scratch / folder / name, crossing(**how))

    def take(number: int, **how) -> tuple[Path, Path]:
        path = film(
            f"000{number}_testing-videos_30FPS_perspective-center_take-{number}_trimmed-square.mp4", "takes", **how
        )
        generate_mask(path, path, is_real=True)
        return path, path.with_name(mask_name(path.name, 30, is_real=True))

    (first, first_mask), (second, second_mask) = take(1), take(2, lower=SPREAD)
    name = "0001_perspective-center_trimmed-square.mp4"
    takes = Takes(first, first, second, first_mask, second_mask, name, False)
    made = {"same": film(name, "same"), "lower": film(name, "lower", lower=2 * SPREAD)}
    made["still"] = film(name, "still", still=True)
    found = official.measure(takes, made, job.scratch)
    alone = official.measure(takes, {"lower": made["lower"]}, job.scratch / "alone")
    metrics = {}
    for kind, its in found.items():
        metrics |= {f"{kind}/{part}": v for part, v in official.scores({"center": its})["center"].items()}
    three = official.scores({"left": found["still"], "center": found["lower"], "right": found["same"]})
    metrics |= {f"three/{view}": parts["score"] for view, parts in three.items()}
    metrics["alone/score"] = official.scores({"center": alone["lower"]})["center"]["score"]
    job.save("report", Report(metrics))


@module("toy_iq.cut", inputs={"clip": Clip}, outputs={"clip": Clip}, params={"frames": 90})
def cut(job: Job) -> None:
    clip = job.load("clip")
    clip.t = clip.t[: job.params["frames"]]
    job.save("clip", clip)


@module("toy_iq.fit", inputs={"clip": Clip}, outputs={"params": Params}, params={"depth": 0.0})
def fit(job: Job) -> None:
    job.save("params", numbers(f"{len(job.load('clip'))} frames"))


@module("toy_iq.draw", inputs={"clip": Clip, "params": Params}, outputs={"frames": Frames})
def draw(job: Job) -> None:
    drawing(job.scratch, range(240)).save(job.outputs["frames"])


def numbers(source: str) -> Params:
    return Params({"/objects/pillow:density": Quantity(20.0, "kg/m^3", 1, 1, 90, "estimated", source)})


def drawing(folder: Path, numbers: range, size: tuple[int, int] = (64, 36), rate: float = 30) -> Frames:
    """Each picture is as bright as its number."""
    images = folder / "images"
    images.mkdir()
    for k, number in enumerate(numbers):
        media.write_image(images / f"{k:06d}.png", np.full((size[1], size[0], 3), number, np.uint8))
    return Frames(images, size, np.array(numbers) / rate, renderer="toy@1")
