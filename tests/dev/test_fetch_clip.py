"""The clip downloader trusts nothing but the hash in git."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dev" / "fetch_clip.py"


@pytest.fixture
def box(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fetch_clip", SCRIPT)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    monkeypatch.setattr(tool, "CLIPS", tmp_path / "clips")
    served = tmp_path / "served.mp4"
    served.write_bytes(b"a video")
    entry = {
        "path": "full/a.mp4",
        "url": served.as_uri(),
        "size": "7",
        "sha256": hashlib.sha256(b"a video").hexdigest(),
        "fetched_utc": "2026-12-27T13:22:19Z",
    }
    folder = tmp_path / "clips" / "falling"
    folder.mkdir(parents=True)

    def publish(**changes):
        source = {"files": [entry | changes], "sources": [{"licence": {"name": "CC BY 4.0 (videos)"}}]}
        (folder / "source.json").write_text(json.dumps(source))

    publish()
    return tool, folder, served, publish


def test_a_clip_is_brought_here_once(box, capsys):
    tool, folder, served, _ = box
    assert tool.main(["falling"]) == 0
    assert (folder / "full/a.mp4").read_bytes() == b"a video"
    served.unlink()  # the second call needs no source
    assert tool.main(["falling"]) == 0
    assert tool.main([]) == 0
    assert "1 of   1 files here  CC BY 4.0" in capsys.readouterr().out


def test_other_content_is_refused_and_leaves_nothing(box, capsys):
    tool, folder, served, _ = box
    served.write_bytes(b"another video")
    assert tool.main(["falling"]) == 1
    assert "serves other content than on 2026-12-27" in capsys.readouterr().out
    assert not list((folder / "full").iterdir())


def test_a_file_that_differs_is_not_replaced(box, capsys):
    tool, folder, _, _ = box
    (folder / "full").mkdir()
    (folder / "full/a.mp4").write_bytes(b"mine")
    assert tool.main(["falling"]) == 1
    assert "move it away first" in capsys.readouterr().out
    assert (folder / "full/a.mp4").read_bytes() == b"mine"


def test_a_path_cannot_leave_the_folder(box, capsys):
    tool, folder, _, publish = box
    publish(path="../outside.mp4")
    assert tool.main(["falling"]) == 1
    assert "outside the clip's folder" in capsys.readouterr().out
    assert not (folder.parent / "outside.mp4").exists()


def test_take_2_comes_only_when_it_is_asked_for(box, capsys):
    tool, folder, _, _ = box
    source = json.loads((folder / "source.json").read_text())
    (one,) = source["files"]
    source["files"] = [one | {"path": f"full/{name}.mp4"} for name in ("take-1_a", "take-2_a", "take-20_a")]
    (folder / "source.json").write_text(json.dumps(source))
    assert tool.main(["falling"]) == 0
    assert {file.name for file in (folder / "full").iterdir()} == {"take-1_a.mp4", "take-20_a.mp4"}
    assert "2 of 2 files here, 1 of take 2 left out (--held-out)" in capsys.readouterr().out
    assert tool.main(["--held-out", "falling"]) == 0
    assert (folder / "full/take-2_a.mp4").exists() and "3 of 3 files here\n" in capsys.readouterr().out
