#!/usr/bin/env python3
"""Run a Python script of ours on Modal instead of on this computer. One command, no Modal code.

    uv run python scripts/dev/offload.py --cpu 16 --data data/clips/physiq-block-domino \
        --out .cache/fit/out --spike fit -- .cache/fit/sweep.py --n 1000

The container mirrors the project: the working directory is the project root, so the script uses the same
RELATIVE paths as here (never absolute host paths). It gets `src/` (importable as real2sim), the script's own
folder (files up to 20 MB), and every `--data` path. Files the script writes under an `--out` folder come back to
the same place. stdout and stderr are printed here. The run is recorded in docs/spend.jsonl under `--spike`.

Python 3.12 with numpy, scipy, opencv, mujoco 4.2.0, trimesh, pillow and ffmpeg; `--pip a,b==1.2` adds packages.
`--gpu T4` adds a GPU (CUDA only, no graphics). `--map N` starts N containers at once: the script reads OFFLOAD_INDEX
(0..N-1) and OFFLOAD_COUNT and does its share. Uploaded data stays on the volume `r2s-data`, so the second run
with the same files uploads nothing. The volume `r2s-cache` (model weights) is mounted at /cache.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
SPEND = ROOT / "scripts" / "research" / "spend.py"
sys.path.insert(0, str(SPEND.parent))
from spend import CPU_PER_CORE_SECOND, GPU_PER_SECOND, MEMORY_PER_GIB_SECOND

PACKAGES = ("numpy", "scipy", "opencv-python-headless", "mujoco==4.2.0", "trimesh", "pillow")
CODE_FILE_LIMIT = 20 * 2**20


def worker(index: int, count: int, command: list[str], data: dict[str, str], outs: list[str]) -> dict:
    """Runs in the container. `data` maps a project-relative path to its place on the volume."""
    import io
    import os
    import subprocess
    import tarfile
    import time
    from pathlib import Path

    root = Path("/repo")
    for relative, stored in data.items():
        link = root / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(stored)
    for out in outs:
        (root / out).mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OFFLOAD_INDEX": str(index), "OFFLOAD_COUNT": str(count), "PYTHONPATH": "/repo/src"}
    env |= {"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"}
    started = time.time()
    done = subprocess.run(["python", *command], check=False, cwd=root, env=env, capture_output=True, text=True)
    seconds = time.time() - started
    files = {}
    for out in outs:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz", compresslevel=1) as tar:
            tar.add(root / out, arcname=".")
        files[out] = buffer.getvalue()
    text = done.stdout + (f"\n--- stderr\n{done.stderr}" if done.stderr.strip() else "")
    return {"index": index, "code": done.returncode, "text": text, "seconds": seconds, "files": files}


def _relative(path: str) -> str:
    # Not resolve(): in a second copy, data/ and runs/ may be links to the first and must keep their project path.
    return os.path.relpath(os.path.abspath(path), ROOT)


def _upload(volume: modal.Volume, paths: list[str]) -> dict[str, str]:
    """Put each path on the volume once, keyed by names, sizes and times of its files."""
    placed: dict[str, str] = {}
    present = {entry.path.strip("/") for entry in volume.iterdir("/")}
    for path in paths:
        relative = _relative(path)
        source = ROOT / relative
        files = sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source]
        stamp = "\n".join(f"{p.relative_to(ROOT)} {p.stat().st_size} {p.stat().st_mtime_ns}" for p in files)
        key = hashlib.sha256(stamp.encode()).hexdigest()[:20]
        placed[relative] = f"/data/{key}/{source.name}"
        if key not in present:
            print(f"uploading {relative} ({sum(p.stat().st_size for p in files) / 1e6:.0f} MB)", file=sys.stderr)
            with volume.batch_upload(force=True) as batch:
                if source.is_dir():
                    batch.put_directory(source, f"/{key}/{source.name}")
                else:
                    batch.put_file(source, f"/{key}/{source.name}")
    return placed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpu", type=float, default=8)
    parser.add_argument("--mem", type=float, default=16, help="GiB")
    parser.add_argument("--gpu", default=None, help="T4, L4, A10, L40S")
    parser.add_argument("--timeout", type=int, default=300, help="seconds; also sets the worst case that is checked")
    parser.add_argument("--map", type=int, default=1, metavar="N", help="containers at once")
    parser.add_argument("--data", action="append", default=[], help="project path to provide; repeatable")
    parser.add_argument("--out", action="append", default=[], help="project folder whose files come back; repeatable")
    parser.add_argument("--pip", default="", help="extra packages, comma separated")
    parser.add_argument("--spike", required=True, help="a name for the task: the cost is booked on it")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- script.py args...")
    args = parser.parse_args()
    command = [c for i, c in enumerate(args.command) if not (i == 0 and c == "--")]
    if not command:
        parser.error("no script given")
    script = _relative(command[0])
    command[0] = script

    rate = GPU_PER_SECOND[args.gpu or "none"] + args.cpu * CPU_PER_CORE_SECOND + args.mem * MEMORY_PER_GIB_SECOND
    worst = args.map * args.timeout * rate
    check = [sys.executable, "-I", str(SPEND), "check", "--spike", args.spike, "--usd", f"{worst:.3f}"]
    if subprocess.run(check, check=False).returncode:
        return 3
    packages = [*PACKAGES, *(p for p in args.pip.split(",") if p)]
    folder = Path(script).parent
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("ffmpeg", "libegl1", "libgl1", "libgles2", "libglib2.0-0", "libosmesa6")
        .uv_pip_install(*packages)
        .add_local_dir(ROOT / "src", "/repo/src", ignore=["**/__pycache__"])
        .add_local_dir(ROOT / folder, f"/repo/{folder}", ignore=lambda p: _skip(ROOT / folder / p))
    )
    app = modal.App(f"r2s-{args.spike}-dev")  # the name without "-dev" is the pipeline's own app for an area
    data_volume = modal.Volume.from_name("r2s-data", create_if_missing=True)
    placed = _upload(data_volume, args.data)
    remote = app.function(
        image=image,
        cpu=args.cpu,
        memory=int(args.mem * 1024),
        gpu=args.gpu,
        timeout=args.timeout,
        volumes={"/data": data_volume, "/cache": modal.Volume.from_name("r2s-cache", create_if_missing=True)},
        serialized=True,
    )(worker)
    outs = [_relative(o) for o in args.out]
    started = time.time()
    with app.run():
        calls = [(i, args.map, command, placed, outs) for i in range(args.map)]
        results = list(remote.starmap(calls, return_exceptions=True))
    failed = 0
    for result in results:
        if isinstance(result, BaseException):
            print(f"container failed: {result!r}", file=sys.stderr)
            failed += 1
            continue
        failed += result["code"] != 0
        head = f"[{result['index']}] " if args.map > 1 else ""
        print(f"{head}exit {result['code']} after {result['seconds']:.1f} s\n{result['text'].rstrip()}")
        for out, packed in result["files"].items():
            target = (ROOT / out).resolve()
            target.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(packed), mode="r:gz") as tar:
                tar.extractall(target, filter="data")
    # A container that failed or ran into its limit is booked at the full limit.
    billed = sum(args.timeout if isinstance(r, BaseException) else r["seconds"] for r in results)
    print(f"wall {time.time() - started:.1f} s, billed about {billed:.0f} container-seconds", file=sys.stderr)
    record = [sys.executable, "-I", str(SPEND), "add", "--spike", args.spike, "--gpu", args.gpu or "none"]
    record += ["--seconds", f"{billed + 3 * args.map:.1f}", "--cores", str(args.cpu), "--mem-gib", str(args.mem)]
    subprocess.run([*record, "--note", f"offload x{args.map}: {script}"], check=False)
    return 1 if failed else 0


def _skip(path: Path) -> bool:
    if "__pycache__" in path.parts:
        return True
    return path.is_file() and path.stat().st_size > CODE_FILE_LIMIT


if __name__ == "__main__":
    os.chdir(ROOT)
    sys.exit(main())
