"""Runs' folders as `r2s run` leaves them, made from the artifacts of the synthetic domino instead of running anything."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from real2sim.synth.truth import Truth

SCENE, SLOW = "drawn-20261228T010203.456Z", "slow-20261228T000000.000Z"
STEPS = {  # step -> module, what it makes, what from
    "film": ("ingest.clip", ["clip"], []),
    "masks": ("synth.segment", ["masks"], ["film.clip"]),
    "register": ("synth.register", ["camera", "assets", "poses"], ["film.clip", "masks.masks"]),
    "scene": ("scene.build", ["scene"], ["register.camera", "register.assets", "register.poses"]),
    "fit": ("synth.fit", ["params"], ["scene.scene"]),
    "roll": ("engines.mujoco.rollout", ["rollout"], ["scene.scene", "fit.params"]),
    "light": ("synth.light", ["appearance"], ["film.clip", "register.assets", "register.poses"]),
    "frames": ("synth.draw", ["frames"], ["roll.rollout", "register.camera", "register.assets", "light.appearance"]),
    "compare": ("evaluate.compare", ["report"], ["film.clip", "frames.frames"]),
}


def make(root: Path, truth: Truth, name: str = SCENE, source: str | None = None, **changes: Any) -> Path:
    """`root/runs/<name>`. Its film is a drawn one, or comes from the input `source`. `changes` replace what its run.json says, such as
    status="incomplete"."""
    folder = root / "runs" / name
    (folder / "artifacts").mkdir(parents=True)
    steps = {}
    for step, (module, outputs, inputs) in STEPS.items():
        for output in outputs:
            made = _report(root / "store" / name) if output == "report" else truth.dir(output)
            (folder / "artifacts" / f"{step}.{output}").symlink_to(made)
        steps[step] = {
            "module": module,
            "status": "done",
            "inputs": {ref.partition(".")[2]: ref for ref in inputs},
            "outputs": {output: {"type": output, "key": f"{step}-{output}"} for output in outputs},
            "terms": [],
            "seconds": 1.0,
        }
    if source:
        steps["film"]["inputs"] = {"clip": f"{source}.clip"}
        (folder / "artifacts" / source).symlink_to(truth.dir("clip"))
    record = {"recipe": name.rpartition("-")[0], "started": f"2026-12-28T{name[-11:-9]}:{name[-9:-7]}:03+00:00"}
    sources = {source: {"path": "a.mp4", "holdout": False, "terms": []}} if source else {}
    (folder / "run.json").write_text(
        json.dumps(record | {"status": "done", "sources": sources, "steps": steps} | changes)
    )
    return folder


def _report(store: Path) -> Path:
    report = store / "report"
    report.mkdir(parents=True)
    says = {"type": "report", "spec": "r2s/1", "arrays": [], "metrics": {}, "gates": [], "compare": None, "notes": []}
    (report / "report.json").write_text(json.dumps(says))
    (store / "step.json").write_text(json.dumps({"params": {"credit": "Drawn, its truth is known"}, "holdout": False}))
    return report


def with_own(folder: Path, artifact: str) -> Path:
    """A copy of one artifact of a run, in the place of the link: that one may be changed."""
    link = folder / "artifacts" / artifact
    target = link.resolve()
    link.unlink()
    shutil.copytree(target, link)
    return link
