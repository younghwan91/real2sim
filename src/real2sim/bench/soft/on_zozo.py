"""ZOZO's contact solver on Modal: a cover and a filling as two bodies that only touch, under a weight that goes a given way.

    python -m real2sim.bench.soft.on_zozo kernels                                        once: builds the kernels with our law
    python -m real2sim.bench.soft.on_zozo press out/ '[{"name": "film", "last": 239}]' pillow.npz --along <rollout folder>

Release 2026-12-27-20-59 of st-tech/ppf-contact-solver, at commit 6be140e, Apache-2.0 (its Blender add-on is GPL-3.0 and not used). GPU,
contacts without any crossing, implicit steps. **One file of it is changed, `CHANGED`:** its solids know no law that resists being squeezed flat,
ARAP ends at its own stiffness, its stable neo-Hooke turns round at 31 to 75 % (Poisson 0 to 0.4). So that header gets ours, `LAW`, which is
W = mu/2 (Ic - 3 - 2 ln J) + lambda/2 ln^2 J, and the kernels are built again: 283 s on 8 cores, kept on the volume `r2s-cache` and handed on to
nobody. The cover needs no change: `baraff-witkin` is stiff along two yarns and soft in shear, and `pull` checks both numbers on strips cut from the
cover in use.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal
import numpy as np

from ...contract import Rollout

HERE, ROOT = Path(__file__).parent, Path(__file__).resolve().parents[4]
SPEND = ROOT / "scripts" / "research" / "spend.py"
TAG, COMMIT = "2026-12-27-20-59", "6be140eb846500457438b47b4ab64345ab150d82"
SOURCE = "https://github.com/st-tech/ppf-contact-solver"
RELEASE = f"{SOURCE}/releases/download/{TAG}/ppf-contact-solver-{TAG}-linux-x86_64.tar.gz"
RELEASE_SHA256 = "ee4c9f0040899f583fcfc130d6b95a69f487f215b1d6278f3c5444b323d50adc"
SHELF = "race-ppf-log-law"  # folder on the volume
CHANGED = "crates/ppf-cts-solver/src/kernels/energy/model/snhk.hpp"
CHANGED_SHA256 = "b52c10f198c845705cc47fae3089bc35f292473e12fc6d02167fed3a1d7e8d42"  # as its makers wrote it
ARCHITECTURES = ("75", "86", "89")  # T4, A10, L4 and L40S: the others only make the build longer

LAW = """\
// CHANGED by real2sim: the solid's law is W = mu/2 (I2 - 3) - mu ln J + lambda/2 (ln J)^2, whose pressure grows without bound when a cell
// is squeezed flat. Below a stretch of 0.05 the logarithm goes on as its own parabola: a cell that a step turned inside out comes back.
SM_INLINE float soft_log(float a) {
    const float e = 0.05f;
    if (a > e) {
        return fmath::log(a);
    }
    const float d = (a - e) / e;
    return fmath::log(e) + d - 0.5f * d * d;
}
SM_INLINE float soft_log_1(float a) {
    const float e = 0.05f;
    return a > e ? 1.0f / a : (1.0f - (a - e) / e) / e;
}
SM_INLINE float soft_log_2(float a) {
    const float e = 0.05f;
    return a > e ? -1.0f / (a * a) : -1.0f / (e * e);
}

SM_INLINE float energy(SM_THREAD const Vec3f &S, float mu, float lmd) {
    const float l = soft_log(S[0]) + soft_log(S[1]) + soft_log(S[2]);
    return 0.5f * mu * (S[0] * S[0] + S[1] * S[1] + S[2] * S[2] - 3.0f) - mu * l + 0.5f * lmd * l * l;
}

SM_INLINE DiffTable3 make_diff_table3(SM_THREAD const Vec3f &S, float mu, float lmd) {
    DiffTable3 table;
    const float l = soft_log(S[0]) + soft_log(S[1]) + soft_log(S[2]);
    for (unsigned i = 0; i < 3; ++i) {
        const float p = soft_log_1(S[i]);
        table.deda[i] = mu * (S[i] - p) + lmd * l * p;
        for (unsigned j = 0; j < 3; ++j) {
            table.d2ed2a(i, j) = lmd * p * soft_log_1(S[j]);
        }
        table.d2ed2a(i, i) += mu + (lmd * l - mu) * soft_log_2(S[i]);
    }
    return table;
}

"""


def with_our_law(header: str) -> str:
    """The solver's snhk.hpp with the solid's energy and its table replaced. The membrane's table stays."""
    first = "SM_INLINE float energy(SM_THREAD const Vec3f &S, float mu, float lmd) {"
    after = "SM_INLINE DiffTable2 make_diff_table2"
    if header.count(first) != 1 or header.count(after) != 1:
        raise ValueError("this is not the snhk.hpp that the change was written for")
    return header[: header.index(first)] + LAW + header[header.index(after) :]


def their_header() -> str:
    """The solver's own snhk.hpp at the pinned commit."""
    address = f"{SOURCE.replace('github.com', 'raw.githubusercontent.com')}/{COMMIT}/{CHANGED}"
    request = urllib.request.Request(address, headers={"User-Agent": "research-client/0.1"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        text = answer.read()
    if hashlib.sha256(text).hexdigest() != CHANGED_SHA256:
        raise ValueError(f"{address} is another file than the change was written for")
    return text.decode()


def _release() -> modal.Image:
    """The solver as its makers built it, on a system as new as the one the kernels are built on."""
    needs = ("curl", "ca-certificates", "libgl1", "libglib2.0-0", "libgomp1")
    # GNU tar gives up here, now and then: it finds that the containers' file system has given a folder another number meanwhile
    python = "import tarfile; tarfile.open('/tmp/ppf.tar.gz').extractall('/opt/unpacked', filter='tar')"
    unpack = (
        f"curl -sSfL -o /tmp/ppf.tar.gz {RELEASE} && echo '{RELEASE_SHA256}  /tmp/ppf.tar.gz' | sha256sum -c"
        f' && python -c "{python}" && mv /opt/unpacked/* /opt/ppf && test -x /opt/ppf/python/bin/python3 && rm /tmp/ppf.tar.gz'
    )
    return modal.Image.from_registry("ubuntu:24.04", add_python="3.12").apt_install(*needs).run_commands(unpack)


def _workshop() -> modal.Image:
    needs = ("git", "curl", "python3", "build-essential", "pkg-config", "libeigen3-dev", "clang")
    rust = "curl https://sh.rustup.rs -sSf | sh -s -- -y --profile minimal --default-toolchain 1.100.1"
    # A tag can be moved: when it points elsewhere the image is not built.
    source = f'git clone --depth 1 --branch {TAG} {SOURCE}.git /src && test "$(git -C /src rev-parse HEAD)" = {COMMIT}'
    python = "ln -sf /usr/bin/python3 /usr/local/bin/python"
    image = modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu24.04").apt_install(*needs)
    return image.run_commands(rust, source).run_commands(python)


def _build(changed: str, law: str, architectures: tuple[str, ...], shelf: str, limit: float) -> tuple[str, float]:
    """In the container. `law` is the whole new header."""
    import os
    import shutil
    import subprocess
    import time
    from pathlib import Path

    begun, source = time.time(), Path("/src")
    (source / changed).write_text(law)
    listed = source / "crates/ppf-cts-compute/cuda/cuda_arch.txt"
    lines = listed.read_text().splitlines()
    listed.write_text("\n".join(x for x in lines if not x.startswith("cubin") or x.split()[1] in architectures) + "\n")
    env = os.environ | {"CUDA_PATH": "/usr/local/cuda", "CARGO_TARGET_DIR": "/src/target/cuda"}
    env["PATH"] = f"/root/.cargo/bin:/usr/local/cuda/bin:{env['PATH']}"
    command = ["cargo", "build", "--release", "-p", "ppf-cts-solver", "--features", "cuda"]
    done = subprocess.run(command, check=False, cwd=source, env=env, capture_output=True, text=True, timeout=limit)
    if done.returncode:
        raise RuntimeError(done.stderr[-4000:])
    built = next(f for f in Path("/src/target/cuda/release").rglob("libppfbe_cuda.so") if f.is_file())
    target = Path("/shelf") / shelf
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(built, target / built.name)
    return f"{built.name}, {built.stat().st_size} bytes", time.time() - begun


def _press(jobs: list[dict], shelf: str, pull: dict | None, limit: float) -> tuple[str, bytes, float]:
    """In the container."""
    import io
    import json
    import os
    import shutil
    import subprocess
    import tarfile
    import time
    from pathlib import Path

    begun, said = time.time(), []
    if shelf:
        for old in list(Path("/opt/ppf").rglob("libppfbe_cuda.so")):
            old.unlink()
            shutil.copy(Path("/shelf") / shelf / old.name, old)
            said.append(f"{old} replaced by the one with our law")
    env = os.environ | {"LD_LIBRARY_PATH": "/opt/ppf/bin:/opt/ppf/lib", "PYTHONUNBUFFERED": "1"}
    scripts = [("/work/zozo_pull.py", pull)] if pull is not None else []
    scripts += [("/work/zozo_press.py", jobs)] if jobs else []
    for script, job in scripts:
        command = ["/opt/ppf/python/bin/python3", script, json.dumps(job)]
        left = limit - (time.time() - begun)
        try:
            done = subprocess.run(command, check=False, capture_output=True, text=True, env=env, timeout=left)
            said += [done.stdout[-30000:], done.stderr[-4000:] if done.returncode else ""]
        except subprocess.TimeoutExpired as late:
            said += ["KILLED", (late.stdout or b"").decode()[-20000:]]
    packed, out = io.BytesIO(), Path("/opt/ppf/out")
    with tarfile.open(fileobj=packed, mode="w") as tar:
        for file in sorted(out.glob("*.npz")) if out.is_dir() else []:
            tar.add(file, arcname=file.name)
    return "\n".join(said), packed.getvalue(), time.time() - begun


def _paid(work: Callable, given: tuple, image: modal.Image, spike: str, note: str, size: dict[str, Any]) -> tuple:
    """Runs `work` in a container of this size, asks the spend log before and writes into it after."""
    sys.path.insert(0, str(SPEND.parent))
    from spend import CPU_PER_CORE_SECOND, GPU_PER_SECOND, MEMORY_PER_GIB_SECOND

    gpu, cores, gib, limit = size["gpu"], size["cores"], size["gib"], size["timeout"]
    rate = GPU_PER_SECOND[gpu or "none"] + cores * CPU_PER_CORE_SECOND + gib * MEMORY_PER_GIB_SECOND
    asked = [sys.executable, "-I", str(SPEND), "check", "--spike", spike, "--usd", f"{limit * rate:.3f}"]
    subprocess.run(asked, check=True)
    app = modal.App("r2s-bench-soft", image=image)
    settings = {"cpu": cores, "memory": gib * 1024, "timeout": limit + 30, "serialized": True}
    shelf = {"/shelf": modal.Volume.from_name("r2s-cache", create_if_missing=True)}
    remote = app.function(gpu=gpu or None, volumes=shelf, **settings)(work)
    with app.run():
        begun, took = time.time(), 0.0
        try:
            result = remote.remote(*given, limit - 15)
            took = result[-1] + 5
        finally:
            took = took or min(time.time() - begun, limit)
            used = ["--gpu", gpu or "none", "--seconds", f"{took:.1f}", "--cores", str(cores), "--mem-gib", str(gib)]
            command = [sys.executable, "-I", str(SPEND), "add", "--spike", spike, *used, "--note", note]
            subprocess.run(command, check=True)
    return result


def build_kernels(spike: str) -> str:
    """Builds the solver's kernels with our law and puts them on the volume."""
    size = {"gpu": "", "cores": 8.0, "gib": 16, "timeout": 900}
    given = (CHANGED, with_our_law(their_header()), ARCHITECTURES, SHELF)
    return _paid(_build, given, _workshop(), spike, "ZOZO's kernels with our law", size)[0]


def press(
    jobs: list[dict],
    inputs: list[Path],
    out: Path,
    spike: str,
    gpu: str = "T4",
    timeout: int = 540,
    pull: dict | None = None,
) -> str:
    """Runs jobs of `zozo_press` one after the other; the .npz files they write land in `out`. `pull` first pulls two strips of the cover
    (`zozo_pull`). A pillow of 23,700 + 13,800 nodes takes about 2 s per film frame on a T4."""
    image = _release()
    for script in ("zozo_press.py", "zozo_pull.py"):
        image = image.add_local_file(HERE / script, f"/work/{script}")
    for file in inputs:
        image = image.add_local_file(file, f"/work/{Path(file).name}")
    ours = any(job.get("law", "log") == "log" for job in jobs)
    size = {"gpu": gpu, "cores": 2.0, "gib": 8, "timeout": timeout}
    note = f"ZOZO, two bodies: {', '.join(str(job.get('name', 'run')) for job in jobs)}"
    said, packed, _ = _paid(_press, (jobs, SHELF if ours else "", pull), image, spike, note, size)
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.txt").write_text(said)
    with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
        tar.extractall(out, filter="data")
    return said


def way_from(rollout: Path, pillow: Path, out: Path, weight: str = "kettlebell") -> Path:
    """The simulated way of the weight, in the frame of the pillow, 120 samples per second."""
    run = Rollout.load(rollout)
    t = np.arange(run.t[0], run.t[-1], 1 / 120)
    pos, quat = run.at(weight, t)
    np.savez_compressed(out, t=t, pos=pos - np.load(pillow)["origin"], quat=quat)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spike", default="bench", help="name in the spend log")
    what = parser.add_subparsers(dest="what", required=True)
    what.add_parser("kernels")
    run = what.add_parser("press")
    run.add_argument("out", type=Path)
    run.add_argument("jobs", help="a list of settings of `zozo_press`, as JSON")
    run.add_argument("inputs", type=Path, nargs="+", help=".npz files of `sewn`, and ways of the weight")
    run.add_argument("--along", type=Path, help="a rollout: all jobs follow its weight; the first input is the pillow")
    run.add_argument("--gpu", default="T4")
    run.add_argument("--timeout", type=int, default=540)
    run.add_argument("--pull", help="settings of `zozo_pull`, as JSON: checks the woven cover first")
    given = parser.parse_args()
    if given.what == "kernels":
        print(build_kernels(given.spike))
        return
    jobs, inputs = json.loads(given.jobs), list(given.inputs)
    if given.along:
        given.out.mkdir(parents=True, exist_ok=True)
        inputs.append(way_from(given.along, inputs[0], given.out / "way.npz"))
        jobs = [job | {"way": "way"} for job in jobs]
    pull = json.loads(given.pull) if given.pull else None
    print(press(jobs, inputs, given.out, given.spike, given.gpu, given.timeout, pull))


if __name__ == "__main__":
    main()
