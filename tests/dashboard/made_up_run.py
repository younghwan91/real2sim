"""A run's folder as `r2s run` leaves it, made from the artifacts of the synthetic domino instead of running anything."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from real2sim.contract import media
from real2sim.synth.truth import Truth

SCENE = "drawn-20261228T010203.456Z"
STEPS = {  # step -> module, what it makes, what from
    "film": ("ingest.clip", ["clip"], []),
    "masks": ("synth.segment", ["masks"], ["film.clip"]),
    "register": ("synth.register", ["camera", "assets", "poses"], ["film.clip", "masks.masks"]),
    "scene": ("scene.build", ["scene"], ["register.camera", "register.assets", "register.poses"]),
    "fit": ("synth.fit", ["params"], ["scene.scene"]),
    "roll": ("engines.mujoco.rollout", ["rollout"], ["scene.scene", "fit.params"]),
    "light": ("synth.light", ["appearance"], ["register.assets"]),
    "frames": ("synth.draw", ["frames"], ["roll.rollout", "register.camera", "register.assets", "light.appearance"]),
    "compare": ("evaluate.compare", ["report"], ["film.clip", "frames.frames"]),
}


def make(root: Path, truth: Truth, name: str = SCENE, **changes: Any) -> Path:
    """`root/runs/<name>`; `changes` replace what its run.json says, such as status="incomplete"."""
    folder = root / "runs" / name
    (folder / "artifacts").mkdir(parents=True)
    report = root / "store" / name / "report"
    report.mkdir(parents=True)
    media.write_video(report / "compare.mp4", truth.load("clip").read(), 30)
    says = {"metrics": {"physics/track_median_px": 0.25}, "gates": [], "compare": "compare.mp4", "notes": []}
    (report / "report.json").write_text(json.dumps({"type": "report", "spec": "r2s/1", "arrays": [], **says}))
    steps = {}
    for step, (module, outputs, inputs) in STEPS.items():
        for output in outputs:
            made = report if output == "report" else truth.dir(output)
            (folder / "artifacts" / f"{step}.{output}").symlink_to(made)
        steps[step] = {
            "module": module,
            "status": "done",
            "inputs": {ref.partition(".")[2]: ref for ref in inputs},
            "outputs": {output: {"type": output, "key": f"{step}-{output}"} for output in outputs},
            "terms": [],
            "seconds": 1.0,
        }
    record = {
        "recipe": name.rpartition("-")[0],
        "started": "2026-12-28T01:02:03+00:00",
        "status": "done",
        "steps": steps,
    }
    (folder / "run.json").write_text(json.dumps(record | changes))
    return folder
