"""The page of a crash runs under the policy that goes out with it."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import made_up_page
import pytest

if TYPE_CHECKING:
    from playwright.sync_api import Page


def test_the_page_of_a_crash_is_shown_beside_the_scenes(page: Page) -> None:
    if "DASHBOARD" in os.environ:
        pytest.skip("only in the folder of a server of our own")
    runs = Path(os.environ["R2S_RUNS"])
    name = "crash-page-20261228T010203.456Z"
    made_up_page.made(runs, name)
    page.goto("/crash")
    page.get_by_text(made_up_page.SAYS).wait_for()  # a script in the page, one beside it, and its data
    assert page.evaluate("getComputedStyle(document.body).color") == "rgb(1, 2, 3)"
    shutil.rmtree(runs / name)
