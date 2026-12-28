"""The real film for the page: straightened as if through a lens without distortion, so that the page's camera fits it, and small."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from ...contract import Camera, Clip, Impact, geom, media

WIDTH = 960  # px
SHOWN_HZ = 30  # pictures a second in the file; which time each one shows stands in lab.json
KEY = 10  # every so many pictures one that needs no other: a browser goes there at once
CRF = 27
STILL_S, STILL_WIDTH = 0.06, 320  # the picture that stands for the film: the front is folded up


def write(folder: Path, clip: Clip, camera: Camera, impact: Impact) -> dict[str, Any]:
    import cv2

    wide, high = camera.size
    size = (WIDTH, round(high * WIDTH / wide / 2) * 2)
    K = camera.K * np.array([[size[0] / wide], [size[1] / high], [1.0]])
    maps = cv2.initUndistortRectifyMap(camera.K, camera.dist, None, K, size, cv2.CV_16SC2)
    straight = [cv2.remap(picture, *maps, cv2.INTER_AREA) for picture in clip.read()]
    with tempfile.TemporaryDirectory(dir=folder) as scratch:
        media.write_video(Path(scratch) / "whole.mp4", straight, SHOWN_HZ, crf=10)
        again = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            f"{scratch}/whole.mp4",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            str(CRF),
            "-g",
            str(KEY),
        ]
        subprocess.run([*again, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(folder / "film.mp4")], check=True)
    since = impact.since(camera.t)
    still = straight[int(np.argmin(np.abs(since - STILL_S)))]
    media.write_image(
        folder / "film.jpg",
        cv2.resize(still, (STILL_WIDTH, round(STILL_WIDTH * size[1] / size[0])), interpolation=cv2.INTER_AREA),
    )
    return {
        "file": "film.mp4",
        "still": "film.jpg",
        "size": list(size),
        "shown_hz": SHOWN_HZ,
        "t": [round(float(t), 5) for t in since],
        "K": K.tolist(),
        "T_car_cam": (geom.invert(impact.T_world_car) @ camera.T()).tolist(),
    }
