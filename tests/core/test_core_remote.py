"""What `core.remote` does on both sides of a Modal call, without Modal: a dict is the volume, this process the container."""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import re
import signal
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

import core_toys
import modal
import pytest
from core_toys import states

from real2sim.cli import main
from real2sim.contract import REGISTRY, Job, Refused
from real2sim.core import image, remote
from real2sim.core.store import content_key


class Volume(dict):
    """The part of modal.Volume that is used: files by name."""

    @contextlib.contextmanager
    def batch_upload(self, force: bool) -> Iterator[Volume]:
        assert force  # two processes may send the same content at once
        yield self

    def put_file(self, file: Any, name: str) -> None:
        assert name not in self, "sent twice"
        self[name] = file.read()

    def read_file(self, name: str) -> Iterator[bytes]:
        yield from (self[name][:1000], self[name][1000:])

    def listdir(self, name: str) -> list[str]:
        if name not in self:
            raise modal.exception.NotFoundError(name)
        return [name]


class Function:
    """A Modal function whose body runs here; what goes in and out is pickled as on the way to a container."""

    object_id = "fu-1"

    def __init__(self, body: Callable) -> None:
        self.body, self.asked = body, []

    def with_options(self, **options: Any) -> Function:
        self.asked.append(options)
        return self

    def remote(self, *args: Any) -> Any:
        return pickle.loads(pickle.dumps(self.body(*pickle.loads(pickle.dumps(args)))))

    def starmap(self, calls: list[tuple]) -> Iterator[Any]:
        return (self.remote(*args) for args in calls)


@pytest.fixture
def volume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Volume:
    made = Volume()
    monkeypatch.setattr(remote, "_volume", lambda: made)
    monkeypatch.setattr(remote, "_stored", set())
    monkeypatch.setattr(remote, "UNPACKED", tmp_path / "unpacked")
    monkeypatch.setenv("MODAL_TASK_ID", "ta-1")
    return made


@pytest.fixture
def container(volume: Volume, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Modal steps run in this process. Holds the functions and what was said to the spend log."""
    there: dict[str, Any] = {"step": Function(remote.step), "item": Function(remote.step), "spent": [], "stop": ""}
    app: Future = Future()
    app.set_result((None, there))

    def spend(command: str, *arguments: str) -> CompletedProcess:
        there["spent"].append((command, *arguments))
        return CompletedProcess([], 3 if there["stop"] else 0, there["stop"] or "recorded 0.0021 USD, total 1", "")

    monkeypatch.setattr(remote, "start", lambda runtime, python: app)
    monkeypatch.setattr(remote, "_spend", spend)
    return there


def test_artifacts_arrive_as_they_were(volume: Volume, tmp_path: Path) -> None:
    for name, samples in (("small", 4), ("large", 5000)):
        core_toys.rollout(1.5, samples).save(tmp_path / name)
    keys = {name: content_key(tmp_path / name) for name in ("small", "large")}
    parcels = remote.send({name: (tmp_path / name, key) for name, key in keys.items()}, inline=10_000)
    assert parcels["large"] == (keys["large"], None) and parcels["small"][1]
    assert list(volume) == [f"{keys['large']}.tar.gz"]
    remote.send(
        {"again": (tmp_path / "large", keys["large"] + "-holdout")}, inline=10_000
    )  # the volume refuses a second

    remote.receive({tmp_path / "there" / name: parcel for name, parcel in parcels.items()})
    assert {name: content_key(tmp_path / "there" / name) for name in keys} == keys
    with pytest.raises(RuntimeError, match="arrived damaged"):
        remote.receive({tmp_path / "there" / "odd": (keys["small"], volume.popitem()[1])})
    assert not (tmp_path / "there" / "odd").exists()


def test_a_modal_step_is_a_step_like_any_other(run: Callable[..., dict], container: dict, volume: Volume) -> None:
    text = '[steps.bulk]\nuse = "toy.bulk"\nruntime = { gpu = "T4", memory_gb = 2 }\n'
    text += '[steps.more]\nuse = "toy.bulk"\ninputs.rollout = "bulk"\n[steps.sign]\nuse = "toy.sign"\ninputs.rollout = "bulk"\n'
    text += '[steps.fail]\nuse = "toy.fail"\nruntime.where = "modal"\n'
    record = run(text)
    assert states(record) == {"bulk": "done", "more": "done", "sign": "done", "fail": "refused"}
    bulk = record["steps"]["bulk"]
    assert (bulk["where"], bulk["cost_usd"]) == ("modal (T4, image base)", 0.0021) and record["cost_usd"] == 0.0063
    assert (record["folder"] / "logs" / "fail.log").read_text() == "about to refuse\n"
    (asked,) = (options for options in container["step"].asked if "gpu" in options)
    assert asked == {"cpu": (0.5, 0.5), "memory": 2048, "gpu": "T4", "max_containers": 4, "timeout": 420}
    booked = [words[words.index("--gpu") + 1] for words in container["spent"] if words[0] == "add"]
    assert sorted(booked) == ["T4", "none", "none"]
    assert len(volume) == 2  # both large results, each once

    local = run(text.replace('where = "modal"', "cpu = 1"), local=True)  # where it runs is not part of the key
    assert states(local) == {"bulk": "cached", "more": "cached", "sign": "cached", "fail": "refused"}


def test_nothing_starts_when_the_money_is_spent(run: Callable[..., dict], container: dict) -> None:
    container["stop"] = "STOP: pipeline-run is at its cap"
    record = run('[steps.bulk]\nuse = "toy.bulk"\n')
    assert record["steps"]["bulk"]["error"] == "RuntimeError: not started: STOP: pipeline-run is at its cap"
    assert not container["step"].asked


def test_a_run_says_first_which_gpus_it_rents(run: Callable[..., dict], container: dict, video: Path) -> None:
    wanted = {"all": "", "part": "params.frames = [2, 4]", "few": "params.pick = [0, 5]"}
    text = f'[inputs]\nclip = "{video.name}"\n[steps.watch]\nuse = "toy.watch"\n'
    text += "".join(
        f'[steps.{name}]\nuse = "toy.film"\ninputs.clip = "clip"\n{more}\n' for name, more in wanted.items()
    )
    said = run(text)["lines"]
    assert said[0] == "rents GPUs for all (T4, 6 frames), part (T4, 3 frames), few (T4, 2 frames)"
    run(text, until="few")
    assert run(text, until="few")["lines"] == ["few  refused no_card: draws nothing (cached)"]


class App:
    """A running app that needs a moment to end. Whoever waits for one of its containers waits until then."""

    def __init__(self, name: str) -> None:
        self.app_id, self.ended = name, threading.Event()

    def __exit__(self, *_: object) -> None:
        time.sleep(0.4)
        self.ended.set()
        if self.app_id == "ap-odd":
            raise ConnectionError("no answer")


@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT", "SIGHUP"])
def test_a_stopped_run_leaves_no_app_behind(
    name: str, write: Callable[..., Path], container: dict, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Also when the signal comes twice, as Ctrl-C does under `uv run`, and when Modal does not answer for one of the apps."""
    apps = {app_id: App(app_id) for app_id in ("ap-odd", "ap-1")}
    opened: dict[str, Future] = {app_id: Future() for app_id in apps}
    for app_id, future in opened.items():
        future.set_result((apps[app_id], container))
    monkeypatch.setattr(remote, "_apps", opened)
    monkeypatch.setattr(remote, "start", lambda runtime, python: opened["ap-1"])

    def wait(*_: Any) -> None:
        for after in (0.0, 0.2):
            threading.Timer(after, os.kill, (os.getpid(), getattr(signal, name))).start()
        assert apps["ap-1"].ended.wait(20)
        raise ConnectionError("the app is gone")

    container["step"].body = wait
    before = [signal.getsignal(one) for one in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)]
    assert main(["run", str(write('[steps.bulk]\nuse = "toy.bulk"\n'))]) == 130
    assert all(app.ended.is_set() for app in apps.values()) and not remote._apps
    assert "modal app stop ap-odd" in capsys.readouterr().err
    assert [signal.getsignal(one) for one in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)] == before


@pytest.mark.parametrize("said", ["Workspace ac-1 has exceeded its spend limit", "Workspace ac-1 is disabled"])
def test_an_account_at_its_limit_ends_the_run(
    said: str, write: Callable[..., Path], tmp_path: Path, container: dict, capsys
) -> None:
    asked = []

    def refuse(*_: Any) -> None:
        asked.append(1)
        raise modal.exception.ResourceExhaustedError(said)

    text = '[steps.make]\nuse = "toy.make"\nparams.samples = 300_000\n[steps.bulk]\nuse = "toy.bulk"\ninputs.rollout = "make"\n'
    text += '[steps.more]\nuse = "toy.bulk"\ninputs.rollout = "bulk"\n[steps.long]\nuse = "toy.wait"\nparams.seconds = 30.0\n'
    container["step"].body, works = refuse, container["step"].body
    began = time.monotonic()
    assert main(["run", str(write(text))]) == 1
    assert time.monotonic() - began < 25 and len(asked) == 1
    (line,) = capsys.readouterr().err.splitlines()
    assert said in line and "only its owner" in line and "`r2s run` goes on from there" in line
    assert [words[0] for words in container["spent"]] == ["check"]  # nothing ran, so nothing is booked
    (record,) = ((json.loads(path.read_text())) for path in (tmp_path / "runs").glob("*/run.json"))
    assert states(record) == {"make": "done", "bulk": "failed", "more": "stopped", "long": "stopped"}

    container["step"].body = works  # the limit was raised
    assert main(["run", str(write(text)), "--until", "more"]) == 0
    assert main(["run", str(write(text)), "--until", "make"]) == 0
    assert "make  cached" in capsys.readouterr().out


def test_a_lost_container_is_paid_for(run: Callable[..., dict], container: dict) -> None:
    def lose(*_: Any) -> None:
        raise ConnectionError("gone")

    container["step"].body = lose
    record = run('[steps.bulk]\nuse = "toy.bulk"\n')
    assert record["steps"]["bulk"]["error"] == "ConnectionError: gone"
    assert [words[0] for words in container["spent"]] == ["check", "add"]


@pytest.fixture
def spread_out(container: dict, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., tuple]:
    """Start `Job.map` as in the process of a module on Modal: (the job, what its containers used)."""

    def start(name: str = "toy.spread", seconds: float = 0.0, left: float = 60.0) -> tuple[Job, list]:
        spread = REGISTRY[name]
        task = {"python": "core_toys", "module": name, "params": {"seconds": seconds}, "seed": 0}
        task |= {"runtime": vars(spread.runtime), "items": vars(spread.items or spread.runtime)}
        task |= {"input_keys": {"rollout": content_key(tmp_path / "r")}}
        used = remote.spread(task | {"item": "fu-1", "ends": time.time() + left})
        return Job(spread, {"rollout": tmp_path / "r"}, {}, dict(spread.params), 0, tmp_path), used

    monkeypatch.setattr(Job, "map", Job.map)  # `spread` replaces it, for the process of the module
    monkeypatch.setattr(modal.Function, "from_id", lambda object_id: container["item"])
    core_toys.rollout(3).save(tmp_path / "r")
    return start


def test_map_gives_what_the_contract_promises(spread_out: Callable[..., tuple], capsys) -> None:
    job, used = spread_out()
    assert job.map(core_toys.part, []) == []
    assert job.map(core_toys.part, [2, 0, 5]) == [(6.0, "ta-1"), (0.0, "ta-1"), (15.0, "ta-1")]
    assert [container for _, container, _ in used] == ["ta-1"] * 3
    assert capsys.readouterr().out == "part 2\npart 0\npart 5\n"
    with pytest.raises(Refused, match="count from zero"):
        job.map(core_toys.part, [1, -1])


def test_items_can_ask_for_something_else_than_their_step(
    spread_out: Callable[..., tuple], container: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    split = REGISTRY["toy.split"]
    drawn = replace(split, items=replace(split.items, gpu="T4"))
    monkeypatch.setitem(REGISTRY, "toy.split", drawn)
    job, used = spread_out("toy.split")
    assert job.map(core_toys.part, [2, 5]) == [(6.0, "ta-1"), (15.0, "ta-1")]
    (asked,) = container["item"].asked
    assert asked == {"cpu": (1.0, 1.0), "memory": 1024, "gpu": "T4", "max_containers": 4, "timeout": 360}

    assert remote._record([*used, (vars(split.runtime), "ta-0", 3.0)], "toy.split") == 0.0042  # two kinds, two lines
    booked = [dict(zip(words[1::2], words[2::2], strict=True)) for words in container["spent"]]
    assert [(line["--cores"], line["--gpu"], line["--note"]) for line in booked] == [
        ("1.0", "T4", "toy.split, 2 calls"),
        ("0.25", "none", "toy.split, 1 calls"),
    ]


def test_an_item_that_goes_wrong_says_how(spread_out: Callable[..., tuple], capsys) -> None:
    job, used = spread_out()
    with pytest.raises(RuntimeError, match="part on x: TypeError"):
        job.map(core_toys.part, [1, "x"])
    assert "Traceback" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="part on 99: its process was killed by SIGSEGV"):
        job.map(core_toys.part, [99])
    assert "core_toys.py" in capsys.readouterr().out
    job, used = spread_out(seconds=30.0, left=6.0)  # the step has 6 s left, so its items must be over before that
    with pytest.raises(RuntimeError, match="part on 1: stopped at its time limit of [01] s"):
        job.map(core_toys.part, [1])
    assert len(used) == 1  # and what it took is paid for


def test_the_base_image_has_the_versions_of_this_computer() -> None:
    pins = dict(re.findall(r'"([\w-]+)==([\d.]+)"', Path(image.__file__).read_text()))
    assert len(pins) == 6 and {name: version(name) for name in pins} == pins
