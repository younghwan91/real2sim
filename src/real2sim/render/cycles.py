"""The Blender process that draws, and what it has loaded. One per Python process: it starts once, in about two seconds,
and keeps scene and kernels from picture to picture."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

BLENDER = "/opt/blender/blender"
SLOWEST = 600  # s for one answer; then Blender hangs


class Blender:
    def __init__(self) -> None:
        shared = "/dev/shm" if os.access("/dev/shm", os.W_OK) else None  # memory: pictures come back through it
        self.folder = Path(tempfile.mkdtemp(prefix="r2s-render-", dir=shared))
        answers, theirs = os.pipe()
        script = Path(__file__).with_name("inside.py")
        command = [BLENDER, "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(script)]
        self.log = self.folder / "blender.log"
        with open(self.log, "wb") as log:
            self.process = subprocess.Popen([*command, "--", str(theirs)], stdin=subprocess.PIPE, stdout=log,
                                            stderr=subprocess.STDOUT, pass_fds=[theirs])  # fmt: skip
        os.close(theirs)
        self.answers = os.fdopen(answers)
        atexit.register(self.close)
        self.about = self._answer()
        if self.about["device"] == "CPU" and any(Path("/dev").glob("nvidia[0-9]*")):
            raise RuntimeError(f"Blender does not find the GPU of this computer:\n{self.log.read_text()[-4000:]}")

    def ask(self, do: str, **values: Any) -> dict[str, Any]:
        try:
            self.process.stdin.write((json.dumps({"do": do, **values}) + "\n").encode())
            self.process.stdin.flush()
        except BrokenPipeError:
            pass  # its log says why
        return self._answer()

    def _answer(self) -> dict[str, Any]:
        guard = threading.Timer(SLOWEST, self.process.kill)
        guard.start()
        line = self.answers.readline()
        guard.cancel()
        if not line:
            self.process.wait()
            raise RuntimeError(f"Blender ended with {self.process.returncode}:\n{self.log.read_text()[-4000:]}")
        return json.loads(line)

    def close(self) -> None:
        self.process.kill()
        self.process.wait()
        shutil.rmtree(self.folder, ignore_errors=True)
