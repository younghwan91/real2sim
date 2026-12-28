"""python -m real2sim.dashboard [--port 8800]"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from . import app

HOST = "127.0.0.1"  # nobody else's computer reaches it


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="r2s dashboard", description="Open the dashboard in a browser on this computer."
    )
    parser.add_argument("--port", type=int, default=8800)
    port = parser.parse_args(argv).port
    print(f"The dashboard is at http://{HOST}:{port}  (Ctrl-C ends it)", flush=True)
    uvicorn.run(app.build(), host=HOST, port=port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
