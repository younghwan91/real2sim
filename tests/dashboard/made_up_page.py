"""A page as `crash.lab.export` makes one: a folder that is whole, with an import map in its index.html."""

from __future__ import annotations

import json
from pathlib import Path

SAYS = "the car crumples"
HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>real2sim</title>
<link rel="stylesheet" href="page.css">
<script type="importmap">%imports%</script>
<script type="module">
import { told } from "told";
document.getElementById("page").textContent = await told();
</script></head><body><div id="page"></div></body></html>
"""


def made(runs: Path, name: str = "crash-page-20261228T010203.456Z", says: str = SAYS) -> Path:
    """The artifact of a run's step `page`; it lies in the store, and the run has a link."""
    artifact = runs.parent / "store" / "crash.lab.export" / name / "page"
    page = artifact / "page"
    for folder in (page / "data", page / "lib"):
        folder.mkdir(parents=True)
    (page / "index.html").write_text(HTML.replace("%imports%", json.dumps({"imports": {"told": "./told.js"}})))
    script = f'export const told = async () => `${{(await (await fetch("data/lab.json")).json()).says}}`; // {says}\n'
    (page / "told.js").write_text(script)
    (page / "page.css").write_text("body { color: rgb(1, 2, 3) }\n")
    (page / "lib" / "some.mjs").write_text("export {};\n")
    (page / "data" / "lab.json").write_text(json.dumps({"says": says}))
    (page / "data" / "run.bin").write_bytes(b"\0" * 8)
    (runs / name / "artifacts").mkdir(parents=True)
    (runs / name / "artifacts" / "page.page").symlink_to(artifact)
    return artifact
