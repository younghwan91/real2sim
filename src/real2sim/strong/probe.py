"""Which of the gated models can be used today, and what does a run cost?

    uv run python -m real2sim.strong.probe

Looks whether there is a Modal secret with the key `HF_TOKEN`, called `huggingface-secret` (Modal's own name for it) or
`huggingface`. Only then a small container without a GPU asks Hugging Face for each model whether the token may read it (a
few seconds, far below a cent). Nothing is downloaded, and the token is never printed: `access.py` says how.

Of a secret this says nothing but whether that one key is there. The names of its other keys are never shown, and neither is
what Modal says about them: whoever fills in the form may have put the token where the name belongs.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from collections.abc import Callable
from typing import Any

from ..core import PROJECT
from ..core.store import PACKAGE, is_source
from . import access
from .makers import MODELS, Gated

SECRETS = ("huggingface-secret", "huggingface")
KEY = "HF_TOKEN"
SPIKE = "models"
SPEND = PROJECT / "scripts" / "research" / "spend.py"


def secret() -> tuple[str, str]:
    """(name, state) of the first secret with the key; without one, of the first that is there at all. The states: `there`,
    `no_key`, `missing`, `unclear`."""
    states = {name: _state(name) for name in SECRETS}
    for state in ("there", "no_key", "unclear"):
        if found := [name for name in SECRETS if states[name] == state]:
            return found[0], state
    return SECRETS[0], "missing"


def _state(name: str) -> str:
    import modal

    try:
        modal.Secret.from_name(name, required_keys=[KEY]).hydrate()
    except modal.exception.NotFoundError:
        return "missing"
    except modal.exception.ConflictError:  # what Modal raises for a key that is not there
        return "no_key"
    except Exception:  # noqa: BLE001 - no text of Modal's is passed on: it may name the account or the keys
        return "unclear"
    return "there"


def answers(held: str) -> dict[str, str]:
    """A word of `access.ANSWERS` for each model, asked in a container that has the secret of that name."""
    witnesses = {key: model.witness for key, model in MODELS.items()}
    found = beside_token(access.ask, [witnesses], held, cpu=0.25, memory=256, timeout=120)
    return {key: word if word in access.ANSWERS else "unclear" for key, word in found[0].items()}


def beside_token(work: Callable, items: list, held: str, cpu: float, memory: int, timeout: int) -> dict | list:
    """`work(item)` for every item, each in a small container that has the token and our own code, and nothing else. The
    answers as a list, or by name when the items are names."""
    import modal

    app = modal.App(f"r2s-{SPIKE}-dev")
    image = modal.Image.debian_slim(python_version="3.12").add_local_dir(
        PACKAGE, "/root/real2sim", ignore=lambda path: not is_source(path)
    )
    remote = app.function(
        image=image,
        secrets=[modal.Secret.from_name(held)],
        volumes={"/cache": modal.Volume.from_name("r2s-cache", create_if_missing=True)},
        cpu=cpu,
        memory=memory,
        timeout=timeout,
        include_source=False,
    )(work)
    if subprocess.run([sys.executable, "-I", str(SPEND), "check", "--spike", SPIKE], check=False).returncode:
        raise SystemExit("not started")
    began = time.monotonic()
    with app.run():
        said = list(remote.map(items))
    _book((time.monotonic() - began) * len(items), cpu, memory / 1024, work.__module__)
    return dict(zip(items, said, strict=True)) if isinstance(items[0], str) else said


def _book(seconds: float, cores: float, gib: float, note: str) -> None:
    line = [sys.executable, "-I", str(SPEND), "add", "--spike", SPIKE, "--gpu", "none", "--seconds", f"{seconds:.1f}"]
    line += ["--cores", str(cores), "--mem-gib", str(gib), "--note", note.removeprefix("real2sim.")]
    subprocess.run(line, capture_output=True, check=False)


def price(model: Gated) -> float:
    """USD of one run, at the rates of the spend log."""
    spec = importlib.util.spec_from_file_location("spend", SPEND)
    rates: Any = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rates)
    rate = rates.GPU_PER_SECOND[model.gpu or "none"] + model.cpu * rates.CPU_PER_CORE_SECOND
    return model.seconds * (rate + model.memory_gb * rates.MEMORY_PER_GIB_SECOND)


SAID = {
    "there": "there, with the key HF_TOKEN",
    "no_key": "there, but it has no key HF_TOKEN",
    "missing": "not there yet",
    "unclear": "Modal gave no clear answer, ask again",
}
MAKE = "  At https://modal.com/secrets: name `huggingface-secret`, key `HF_TOKEN`, value the token. Nobody else needs to see it."


def table(name: str, state: str, found: dict[str, str]) -> str:
    lines = [f"Modal secret `{name}`: {SAID[state]}"]
    if state in ("no_key", "missing"):
        lines.append(MAKE)
    rows = [("model", "access", "licence", "weights", "one run")]
    for key, model in MODELS.items():
        run = f"{model.seconds} s of {model.gpu}, {price(model):.2f} USD" if model.gpu else "no module uses it"
        said = access.ANSWERS[found[key]] if key in found else "not asked"
        rows.append((model.title, said, model.licence, f"{model.gigabytes:.1f} GB", run))
    wide = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    lines += ["  ".join(cell.ljust(width) for cell, width in zip(row, wide, strict=True)).rstrip() for row in rows]
    return "\n".join(lines)


def main() -> str:
    name, state = secret()
    return table(name, state, answers(name) if state == "there" else {})


if __name__ == "__main__":
    print(main())
