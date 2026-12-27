"""A drawn ball and a drawn block that are let go above a soft box, with everything about them known. No engine: their flight is a formula."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from real2sim.contract import Clip, Masks, ObjectInfo, Shape, geom, media
from real2sim.contract.mesh import box, sphere
from real2sim.synth.generate import LOOK, _film
from real2sim.synth.render import Eye, Renderer
from real2sim.synth.scenes import _lights, _wood
from real2sim.synth.stage import Stage, View, body

BALL, BLOCK, ROUND = 0.067, (0.0146, 0.0245, 0.075), 0.0014
TILT, HEIGHT, FOCAL = np.radians(11.0), 0.39, 0.836  # rad, m, picture widths
FRAMES, HANGS = 10, 1
LET_GO = {"ball": 4.4 / 30, "block": 3.2 / 30}  # s
BROWN, RED, CLOTH, WALL = (0.05, 0.02, 0.008), (0.50, 0.04, 0.02), (0.6, 0.58, 0.55), (0.55, 0.55, 0.53)


@dataclass
class Fall:
    """What is true of one thing, in the world."""

    held: np.ndarray
    quat: np.ndarray
    push: np.ndarray  # m/s, that the gripper gives it
    spin: np.ndarray  # rad/s
    let_go: float

    def __call__(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.maximum(np.asarray(t) - self.let_go, 0)[:, None]
        pos = self.held + self.push * d + np.array([0, 0, -geom.GRAVITY / 2]) * d**2
        return pos, geom.quat_mul(geom.rotvec_to_quat(self.spin * d), self.quat)

    def speed(self, t: float) -> np.ndarray:
        return self.push + np.array([0, 0, -geom.GRAVITY]) * (t - self.let_go)


def falls() -> dict[str, Fall]:
    upright = geom.rotvec_to_quat([np.radians(17), 0, 0])  # the block's lower end leans towards the camera
    turned = geom.quat_mul(
        geom.rotvec_to_quat([0, np.radians(-3), 0]),
        geom.quat_mul(upright, geom.rotvec_to_quat([0, 0, np.pi / 2 + 0.1])),
    )
    still = np.array([1.0, 0, 0, 0])
    return {
        "ball": Fall(np.array([-0.18, 0.70, 0.415]), still, np.array([0.01, 0.0, 0]), np.zeros(3), LET_GO["ball"]),
        "block": Fall(
            np.array([0.24, 0.69, 0.42]),
            turned,
            np.array([-0.02, 0.01, 0]),
            np.array([-2.0, 0.2, 0.1]),
            LET_GO["block"],
        ),
    }


def draw(folder: Path, size: tuple[int, int] = (960, 540), curve: float = 1.0) -> tuple[Clip, Masks]:
    """The clip and its masks. `curve` bends the light as a camera does, over sRGB's own curve. It is filmed at twice the working size, as
    real clips are filmed larger than they are used: a video keeps colour at half its size, and a strong red would run over its edge."""
    film = (2 * size[0], 2 * size[1])
    true = falls()
    skin = {
        "ball": (sphere(BALL / 2, 2500), Shape("sphere", [BALL / 2])),
        "block": (box(BLOCK, ROUND), Shape("box", list(BLOCK), rounding=ROUND)),
    }
    things = [
        body(i, i, "driver", [skin[i]], motion=true[i], surface=i, color={"ball": BROWN, "block": RED}[i]) for i in true
    ]
    eye = np.array([0, 0, HEIGHT])
    T = geom.look_at(eye, eye + [0, np.cos(TILT), -np.sin(TILT)])
    rng = np.random.default_rng(5)
    behind = {
        "wall": (box((3.0, 0.02, 2.0)).moved((0, 1.05, 0.5)), WALL),
        "cushion": (box((1.0, 0.6, 0.15)).moved((0, 0.7, 0.075)), CLOTH),
    }
    stage = Stage(
        "fall", FRAMES / 30, things, {}, {"main": View(FOCAL, (0.0, 0.0), T)}, _lights(rng, 2.0), _wood(rng), behind
    )
    t = np.arange(FRAMES) / 30
    camera = stage.views["main"].camera(film, t, np.zeros(5))
    profile = replace(LOOK, vignette=[0.0, 0.0, 0.0], shutter_s=0.0165, readout_s=0.0305)

    def motion(at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        poses = [[x.reshape(*at.shape, -1) for x in b.motion(at.reshape(-1))] for b in stage.bodies]
        return np.stack([p for p, _ in poses], -2), np.stack([q for _, q in poses], -2)

    renderer = Renderer(stage, film, 8)
    try:
        seen, _ = _film(renderer, Eye(camera), profile, motion, folder, first_noise=1, clean=False)
    finally:
        renderer.close()
    video = folder / "clip" / "clip.mp4"
    if curve != 1:
        light = geom.srgb_to_linear(media.read_video(video) / 255.0) ** curve
        media.write_video(video, np.round(255 * geom.linear_to_srgb(light)).astype(np.uint8), 30, crf=8)
    clip = Clip(video, size, t, static_camera=True, exposure_s=profile.shutter_s, readout_s=profile.readout_s)
    who = [ObjectInfo(b.id, b.id, "dynamic", "owner") for b in stage.bodies]
    return clip, Masks(
        who, size, np.arange(FRAMES), {b.id: Masks.pack(seen[:, 1::2, 1::2] == n) for n, b in enumerate(stage.bodies)}
    )


__all__ = ["BALL", "BLOCK", "FOCAL", "FRAMES", "HANGS", "HEIGHT", "LET_GO", "ROUND", "TILT", "Fall", "draw", "falls"]
