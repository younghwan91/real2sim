"""Shows a page that `crash.lab.export` made:

uv run python -m real2sim.crash.lab FOLDER [--port 8810]
"""

from __future__ import annotations

import argparse
import functools
import http.server
from pathlib import Path


class _Plain(http.server.SimpleHTTPRequestHandler):
    extensions_map = http.server.SimpleHTTPRequestHandler.extensions_map | {
        ".js": "text/javascript",
        ".mjs": "text/javascript",
    }

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *_: object) -> None:
        pass


def main() -> None:
    asked = argparse.ArgumentParser(
        prog="python -m real2sim.crash.lab", description="Show a page of crashes in the browser."
    )
    asked.add_argument("folder", type=Path)
    asked.add_argument("--port", type=int, default=8810)
    said = asked.parse_args()
    with http.server.ThreadingHTTPServer(
        ("127.0.0.1", said.port), functools.partial(_Plain, directory=str(said.folder))
    ) as server:
        print(f"The page is at http://127.0.0.1:{said.port}  (Ctrl-C ends it)", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
