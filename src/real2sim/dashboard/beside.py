"""A page that a run has made for itself, shown by the same server: the one on which anybody changes a crash (recipes/crash-page.toml).

It is a folder that is whole and asks for nothing outside of it. It lies below the key like all the rest, and the scripts in its index.html run
because the policy that goes out with it names them.
"""

from __future__ import annotations

import re
from pathlib import Path

from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, RedirectResponse, Response

from ..core import runs
from ..core.store import is_holdout
from . import guard

MADE = "artifacts/page.page"  # in the folder of a run: what its step `page` has made
SCRIPT = re.compile(r"<script\b(?![^>]*\ssrc=)[^>]*>(.*?)</script>", re.DOTALL)
KINDS = {
    ".css": "text/css",
    ".jpg": "image/jpeg",
    ".js": "text/javascript",
    ".json": "application/json",
    ".mjs": "text/javascript",
    ".mp4": "video/mp4",
    ".png": "image/png",
}


def crash(request: Request) -> Response:
    if (name := request.path_params.get("name")) is None:
        return RedirectResponse("crash/")  # its addresses are relative
    if (folder := _newest(runs())) is None:
        raise guard.nothing_here()
    if not name:
        html = (folder / "index.html").read_text()
        policy = guard.page_policy(*SCRIPT.findall(html))
        return HTMLResponse(html, headers={"cache-control": "no-store", "content-security-policy": policy})
    file = (folder / name).resolve()
    if not file.is_file() or not file.is_relative_to(folder.resolve()):
        raise guard.nothing_here()
    return FileResponse(file, media_type=KINDS.get(file.suffix, "application/octet-stream"))


def _newest(runs: Path) -> Path | None:
    """Runs are named `<recipe>-<time>`."""
    made = [
        link for link in runs.glob(f"*/{MADE}") if (link / "page" / "index.html").is_file() and not is_holdout(link)
    ]
    return max(made, key=lambda link: link.parents[1].name.rpartition("-")[2]) / "page" if made else None
