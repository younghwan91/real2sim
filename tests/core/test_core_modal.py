"""One recipe through real containers, for less than a cent: `uv run pytest -q -m modal tests/core`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from core_toys import states

RECIPE = """
[inputs]
clip = "v.mp4"
[steps.make]
use = "toy.make"
params.x = 3
[steps.spread]    # 8 items, 3 s each
use = "toy.spread"
inputs.rollout = "make"
params.seconds = 3.0
[steps.split]     # the items get larger containers than the step
use = "toy.split"
inputs.rollout = "make"
[steps.odd]       # an item refuses
use = "toy.spread"
inputs.rollout = "make"
params = { first = -1, items = 2 }
[steps.broken]    # an item crashes
use = "toy.spread"
inputs.rollout = "make"
params = { first = 99, items = 1 }
[steps.raise]
use = "toy.fail"
params.how = "raise"
runtime = { where = "modal", cpu = 0.5, memory_gb = 0.5 }
[steps.hang]
use = "toy.fail"
params.how = "hang"
runtime = { where = "modal", cpu = 0.5, memory_gb = 0.5, timeout_s = 2 }
[steps.bulk]      # 7 MB, too much for a call: goes over the volume
use = "toy.bulk"
inputs.rollout = false
[steps.more]
use = "toy.bulk"
inputs.rollout = "bulk"
[steps.watch]     # decodes a video with the ffmpeg of the image
use = "toy.watch"
runtime = { where = "modal", cpu = 0.5, memory_gb = 1 }
"""


@pytest.mark.modal
def test_a_recipe_gives_the_same_bytes_there_and_here(
    run: Callable[..., dict], video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    there = run(RECIPE, say=print)
    monkeypatch.setenv("R2S_STORE", str(tmp_path / "another store"))
    here = run(RECIPE, local=True, sets=["spread.seconds=0"])
    same = ("make", "spread", "split", "bulk", "more", "watch")
    wrong = {"odd": "refused", "broken": "failed", "raise": "failed", "hang": "failed"}
    assert states(there) == dict.fromkeys(same, "done") | wrong == states(here)
    for name in same:
        assert there["steps"][name]["outputs"] == here["steps"][name]["outputs"], name
    assert there["steps"]["spread"]["notes"]["places"] >= 4
    assert there["steps"]["split"]["where"] == "modal (cpu, image base, items cpu)"
    assert there["steps"]["odd"]["refusal"] == {"code": "negative", "detail": "count from zero"}
    assert "part on 99: its process was killed by SIGSEGV" in there["steps"]["broken"]["error"]
    assert there["steps"]["hang"]["error"] == "stopped at its time limit of 2 s"
    for name, said in {"broken": "part 99\n", "raise": "about to raise\n", "hang": "about to hang\n"}.items():
        log = (there["folder"] / "logs" / f"{name}.log").read_text()
        assert said in log and ("core_toys.py" in log) == (name != "hang"), name
    assert 0 < there["cost_usd"] < 0.02
