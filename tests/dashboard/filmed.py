"""A draft about the synthetic domino, and somebody who answers everything right: whatever the finder has made of the film on this computer, the
person corrects it, as the page lets one do."""

from __future__ import annotations

import itertools
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from starlette.testclient import TestClient

from real2sim.contract import media
from real2sim.synth.truth import Truth

BLOCKS = ("purple", "blue", "green", "pink", "red", "yellow")
STILL, REST = 8, 54  # recipes/synthetic.toml: the stick arrives in frame 9, and all lies still from 54 on
PATIENCE_S = 90


def upload(page: TestClient, video: Path, name: str = "blocks.mp4") -> dict[str, Any]:
    answer = page.post("/api/drafts", params={"name": name}, content=video.read_bytes())
    assert answer.status_code == 201, answer.text
    return answer.json()


def in_hdr(video: Path, target: Path) -> Path:
    """The same film as an iPhone would have written it: HEVC with 10 bits, HLG."""
    to_hlg = "zscale=tin=bt709:pin=bt709:min=bt709:rin=tv:t=linear:npl=203:p=bt709:m=gbr:r=pc,format=gbrpf32le"
    to_hlg += ",zscale=p=bt2020:t=arib-std-b67:m=bt2020nc:r=tv:npl=1000,format=yuv420p10le"
    tags = ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-tag:v", "hvc1"]
    coded = ["-c:v", "libx265", "-x265-params", "log-level=error", "-crf", "12", *tags]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", to_hlg, *coded, target], check=True)
    return target


def in_120_pictures_a_second(video: Path, target: Path) -> Path:
    """The same event filmed twice as fast as the pipeline wants it: between two pictures stands their mean."""
    frames = np.array(media.read_video(video)).astype(np.float32)
    between = [(1 - w) * a + w * b for a, b in itertools.pairwise(frames) for w in (0, 0.25, 0.5, 0.75)]
    media.write_video(target, np.stack(between).round().astype(np.uint8), 120, crf=6)
    return target


def looked(page: TestClient, draft: str) -> dict[str, Any]:
    """The draft as soon as the first look is over."""
    end = time.monotonic() + PATIENCE_S
    while (its := page.get(f"/api/drafts/{draft}").json())["state"] == "looking":
        assert time.monotonic() < end, its
        time.sleep(0.2)
    return its


def told(page: TestClient, draft: str, **answer: Any) -> dict[str, Any]:
    done = page.put(f"/api/drafts/{draft}", json=answer)
    assert done.status_code == 200, done.text
    return done.json()


def box(truth: Truth, name: str, frame: int = 0) -> list[int]:
    x, y, width, height = cv2.boundingRect(truth.load("masks").mask(name)[frame].astype(np.uint8))
    return [x, y, x + width, y + height]


def corrected(truth: Truth, its: dict[str, Any]) -> list[dict[str, Any]]:
    """The list of things as it should be: what the finder has right stays, what it has missed gets a box, what is no thing goes."""
    found = [thing for thing in its["things"] if thing["role"] != "driver" and not thing["comes_later"]]
    driver = [thing for thing in its["things"] if thing["role"] == "driver"][:1]
    listed = [{"id": driver[0]["id"]} if driver else {"id": "own_stick", "box": box(truth, "stick"), "role": "driver"}]
    for block in BLOCKS:
        true = box(truth, block)
        right = next((thing for thing in found if _overlap(thing["box"], true) > 0.5), None)
        listed.append({"id": right["id"]} if right else {"id": f"own_{block}", "box": true})
    return listed


def answer_all(page: TestClient, truth: Truth, its: dict[str, Any]) -> dict[str, Any]:
    """Go from question to question until none is left."""
    draft = its["id"]
    if its["refused"]:
        its = told(page, draft, go_on=True)
    its = told(page, draft, things={"list": corrected(truth, its), "right": True})
    its = told(page, draft, like={thing["id"]: next(t["id"] for t in its["things"] if t["role"] != "driver")
                                  for thing in its["things"] if thing["role"] != "driver"})  # fmt: skip
    if its["open"] == "when":  # the finder has not seen when all lies still, and that is asked before the rest
        its = told(page, draft, when={"still": STILL, "rest": REST})
    head = its["open"].partition(".")[2]
    its = told(page, draft, what={"of": head, "name": "wooden block", "material": "painted wood", "shape": "box"})
    its = told(page, draft, size={"of": head, "size_m": [0.015, 0.025, 0.075]})
    its = told(
        page, draft, starter={"kind": "stick", "material": "wood"}, ground={"material": "laminate", "wall": False}
    )
    assert its["open"] is None, its["questions"]
    return its


def _overlap(a: list[float], b: list[float]) -> float:
    low, high = np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:])
    shared = float(np.prod(np.clip(high - low, 0, None)))
    return shared / (np.prod(np.subtract(a[2:], a[:2])) + np.prod(np.subtract(b[2:], b[:2])) - shared)
