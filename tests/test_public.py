"""Tracked files hold no personal paths, addresses, keys, media, weights or results."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NEVER = {
    "a home folder": r"/(home|Users)/(?!runner\b|user\b|you\b)\w+",
    "a private network address": r"\b(192\.168|10\.\d{1,3}|172\.(1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
    "a key or token": r"\b(gh[pousr]_\w{20,}|github_pat_\w{20,}|hf_\w{20,}|a[ks]-\w{20,}|sk-\w{20,}|AKIA\w{12,})",
    "an e-mail address": r"\b[\w.+-]+@(?!users\.noreply\.github\.com|github\.com|anthropic\.com|modal\.com|example\.)[\w-]+\.(com|net|org|io|kr|ai)\b",
}
KEPT_OUT = r"\.(mp4|mov|h5|np[yz]|pt|safetensors|ckpt|env|pem)$|^docs/(?!(build|contract|credits|dev)\.md$|media/)|^CLAUDE\.local\.md$|^runs/|^\.cache/"


def tracked() -> list[Path]:
    try:
        listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [ROOT / name for name in listed.split("\0") if name]


def test_no_media_weights_or_results() -> None:
    names = [str(p.relative_to(ROOT)) for p in tracked()]
    assert not [name for name in names if re.search(KEPT_OUT, name)]


@pytest.mark.parametrize("what", NEVER)
def test_no_trace_of(what: str) -> None:
    found = []
    for path in tracked():
        if path == Path(__file__) or not path.is_file() or path.suffix in (".gif", ".jpg", ".png", ".webp"):
            continue
        for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if hit := re.search(NEVER[what], line):
                found.append(f"{path.relative_to(ROOT)}:{number}: {hit.group(0)[:12]}")
    assert not found, "\n".join(found[:20])
