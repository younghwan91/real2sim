"""Two at a time, the rest in line, any of them can be stopped."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from typing import ClassVar

import pytest

from real2sim.dashboard.tries.desk import LAST, Desk

SOON = 2.0  # s; what happens at all happens before


class Hand:
    """Works on a task until the test lets it go."""

    log: ClassVar[list[str]] = []
    let_go: ClassVar[dict[str, threading.Event]] = {}
    dies_after = 0.0  # s

    def __init__(self) -> None:
        self.stopped = threading.Event()

    def work(self, task: dict) -> bool:
        self.stopped.clear()
        Hand.log.append(task["name"])
        end = Hand.let_go.setdefault(task["name"], threading.Event())
        while not end.wait(0.005):
            if self.stopped.is_set():
                time.sleep(Hand.dies_after)
                return False
        return True

    def stop(self) -> None:
        self.stopped.set()

    def rest(self) -> None:
        self.stopped.set()


@pytest.fixture
def ended() -> list[tuple[str, bool]]:
    return []


@pytest.fixture
def desk(ended: list) -> Iterator[Desk]:
    Hand.log, Hand.let_go = [], {}
    desk = Desk(Hand, lambda name, task, whole: ended.append((name, whole)))
    yield desk
    desk.close()


def soon(true: Callable[[], bool]) -> None:
    end = time.monotonic() + SOON
    while not true():
        assert time.monotonic() < end, f"it never came: {Hand.log}"
        time.sleep(0.002)


def ask(desk: Desk, *names: str, **how) -> None:
    for name in names:
        desk.ask(name, {"name": name}, **how)


def let_go(name: str) -> None:
    Hand.let_go.setdefault(name, threading.Event()).set()


def test_two_at_a_time_and_the_rest_in_line(desk: Desk) -> None:
    ask(desk, "a", "b", "c", "d")
    soon(lambda: len(Hand.log) == 2)
    assert [desk.state(name) for name in "abcd"] == ["running", "running", "waiting", "waiting"]
    let_go("b")
    soon(lambda: desk.state("c") == "running")
    assert desk.state("b") is None and desk.state("d") == "waiting"


def test_what_a_person_waits_for_goes_first(desk: Desk) -> None:
    ask(desk, "a", "b", "one of many")
    soon(lambda: len(Hand.log) == 2)
    ask(desk, "at once", rank=0)
    let_go("a")
    soon(lambda: len(Hand.log) == 3)
    assert Hand.log[2] == "at once"


def test_the_same_is_not_done_twice(desk: Desk) -> None:
    ask(desk, "a", "b", "c", "a", "c")
    soon(lambda: len(Hand.log) == 2)
    ask(desk, "c", rank=0)
    for name in "abc":
        let_go(name)
    soon(lambda: desk.state("c") is None and len(Hand.log) == 3)
    time.sleep(0.05)
    assert sorted(Hand.log) == ["a", "b", "c"]


def test_one_can_wait_for_another(desk: Desk) -> None:
    ask(desk, "first")
    ask(desk, "second", after="first")
    ask(desk, "third")
    soon(lambda: len(Hand.log) == 2)
    assert sorted(Hand.log) == ["first", "third"]
    let_go("first")
    soon(lambda: desk.state("second") == "running")


def test_what_can_wait_makes_way_and_is_done_afterwards(desk: Desk, ended: list) -> None:
    ask(desk, "luck", rank=LAST)
    ask(desk, "a")
    soon(lambda: len(Hand.log) == 2)
    ask(desk, "c", after="a")
    time.sleep(0.05)
    assert desk.state("luck") == "running"  # nobody has any use for its hand yet
    ask(desk, "b")
    soon(lambda: desk.state("b") == "running")
    assert desk.state("luck") == "waiting"
    for name in ("a", "b", "c"):
        let_go(name)
    soon(lambda: Hand.log.count("luck") == 2)
    let_go("luck")
    soon(lambda: len(ended) == 4)
    assert sorted(ended) == [("a", True), ("b", True), ("c", True), ("luck", True)]


def test_what_waits_can_be_stopped(desk: Desk, ended: list) -> None:
    ask(desk, "a", "b", "c")
    soon(lambda: len(Hand.log) == 2)
    desk.stop("c")
    assert desk.state("c") is None
    let_go("a")
    time.sleep(0.05)
    assert "c" not in Hand.log and ended == [("a", True)]


def test_what_runs_can_be_stopped_and_the_next_goes_on(desk: Desk, ended: list) -> None:
    ask(desk, "a", "b", "c")
    soon(lambda: len(Hand.log) == 2)
    desk.stop("a")
    soon(lambda: desk.state("c") == "running")
    assert desk.state("a") is None and ended == []  # who stops it knows it: only what ends by itself is told
    ask(desk, "a")  # and it can be asked for again
    let_go("c")
    soon(lambda: Hand.log.count("a") == 2)


def test_stopped_is_stopped_however_long_its_process_takes_to_die(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a busy computer that can be seconds."""
    monkeypatch.setattr(Hand, "dies_after", 0.3)
    ask(desk, "a")
    soon(lambda: desk.state("a") == "running")
    begin = time.monotonic()
    desk.stop("a")
    assert desk.state("a") is None and time.monotonic() - begin < 0.1
    ask(desk, "a")
    assert desk.state("a") == "waiting" and Hand.log == ["a"]  # never twice at the same time
    soon(lambda: Hand.log == ["a", "a"] and desk.state("a") == "running")


def test_a_hand_that_breaks_is_told(desk: Desk, ended: list) -> None:
    ask(desk, "a")
    soon(lambda: desk.state("a") == "running")
    desk._running["a"][1].stop()  # as if its process died
    soon(lambda: ended == [("a", False)])
    ask(desk, "b")
    soon(lambda: desk.state("b") == "running")


def test_it_ends_with_all_that_it_does(ended: list) -> None:
    Hand.log, Hand.let_go = [], {}
    desk = Desk(Hand, lambda name, task, whole: ended.append((name, whole)))
    ask(desk, "a", "b", "c")
    soon(lambda: len(Hand.log) == 2)
    desk.close()
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("tries")]
    assert Hand.log.count("c") == 0
