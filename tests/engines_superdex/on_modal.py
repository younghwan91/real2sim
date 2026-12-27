"""Runs this folder's tests in the image of `engines.superdex`, where the engine is, and books the cost.

uv run python tests/engines_superdex/on_modal.py [arguments of pytest]
"""

from __future__ import annotations

import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

from real2sim.engines.superdex import image

ROOT = Path(__file__).resolve().parents[2]
SPEND = [sys.executable, "-I", str(ROOT / "scripts/research/spend.py")]
CORES, MEMORY, LIMIT = 4, 8, 420  # GiB, seconds


def tests(packed: bytes, arguments: list[str]) -> tuple[int, float]:
    import io
    import os
    import subprocess
    import sys
    import tarfile
    import time

    start = time.time()
    with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
        archive.extractall("/repo", filter="data")
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-n", "4", "tests/engines_superdex"]
    env = os.environ | {"PYTHONPATH": "/repo/src", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "1"}
    return subprocess.run([*command, *arguments], cwd="/repo", env=env, check=False).returncode, time.time() - start


def pack() -> bytes:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz") as archive:
        for name in ("src", "tests", "pyproject.toml"):
            archive.add(ROOT / name, name, filter=lambda x: None if "__pycache__" in x.name else x)
    return packed.getvalue()


def main(arguments: list[str]) -> int:
    dollars = LIMIT * (CORES * 0.0000131 + MEMORY * 0.00000222)
    if subprocess.run([*SPEND, "check", "--spike", "superdex", "--usd", f"{dollars:.3f}"], check=False).returncode:
        return 1
    app = modal.App("r2s-superdex-tests")
    remote = app.function(
        image=image.build().pip_install("pytest", "pytest-xdist", "opencv-python-headless==5.1.0.95"),
        cpu=CORES, memory=MEMORY * 1024, timeout=LIMIT, retries=0, serialized=True, name="tests",
    )(tests)  # fmt: skip
    status, seconds, start = 1, None, time.time()
    with modal.enable_output(), app.run():
        try:
            status, seconds = remote.remote(pack(), arguments)
        finally:
            spent = f"{(seconds or time.time() - start) + 5:.1f}"
            subprocess.run([*SPEND, "add", "--spike", "superdex", "--gpu", "none", "--seconds", spent, "--cores", str(CORES),
                            "--mem-gib", str(MEMORY), "--note", "tests of the engine"], check=False)  # fmt: skip
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
