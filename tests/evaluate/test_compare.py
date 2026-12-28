import dataclasses
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import Clip, Frames, Refused, Report, call, media
from real2sim.evaluate import show
from real2sim.evaluate.modules import compare

W, H, N, FPS = 320, 180, 24, 30.0


def scene(shift: int = 0) -> np.ndarray:
    """Coloured noise that stands still, and a bar that moves by 4 px per frame."""
    rng = np.random.default_rng(3)
    still = np.kron(rng.integers(90, 150, (H // 4, W // 4, 3)), np.ones((4, 4, 1))).astype(np.uint8)
    frames = np.repeat(still[None], N, 0)
    for f in range(N):
        frames[f, 60:120, 20 + shift + 4 * f : 40 + shift + 4 * f] = (220, 40, 30)
    return frames


@pytest.fixture(scope="module")
def clip(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("clip")
    media.write_video(folder / "real.mp4", scene(), FPS, crf=1)
    return Clip(folder / "real.mp4", (W, H), np.arange(N) / FPS).save(folder / "clip")


def rendered(folder: Path, pictures: np.ndarray, first: int = 0) -> Path:
    (folder / "images").mkdir(parents=True)
    for i, picture in enumerate(pictures):
        media.write_image(folder / "images" / f"{i:06d}.png", picture)
    t = (first + np.arange(len(pictures))) / FPS
    return Frames(folder / "images", (pictures.shape[2], pictures.shape[1]), t, renderer="test@1").save(
        folder / "frames"
    )


def compared(clip: Path, frames: Path, out: Path, **params) -> Path:
    """The report's folder, without the film for people: making that takes longer than all the rest."""
    return call(compare, {"clip": clip, "frames": frames}, out, {"show": False} | params).outputs["report"]


def test_the_two_panes_are_treated_alike(clip: Path, tmp_path: Path) -> None:
    same = rendered(tmp_path, Clip.load(clip).read())
    report = Report.load(compared(clip, same, tmp_path / "out"))
    seen = media.read_video(report.compare).astype(float)
    left, right = seen[:, :, :W], seen[:, :, W:]
    assert seen.shape == (N, H, 2 * W, 3) and report.metrics["frames"] == N
    truth = Clip.load(clip).read().astype(float)
    damage = [np.abs(pane - truth).mean() for pane in (left, right)]
    assert max(damage) < 3 and damage[0] == pytest.approx(damage[1], rel=0.02)


def test_swap_changes_the_sides_and_nothing_else(clip: Path, tmp_path: Path) -> None:
    other = rendered(tmp_path, np.full_like(scene(), 128))
    panes = {}
    for swap in (False, True):
        seen = media.read_video(Report.load(compared(clip, other, tmp_path / str(swap), swap=swap)).compare)
        panes[swap] = [float(seen[:, :, :W].std()), float(seen[:, :, W:].std())]
    assert panes[False][0] > 15 and panes[False][1] < 1
    assert panes[True][1] > 15 and panes[True][0] < 1


def test_a_render_of_some_frames_is_laid_beside_the_same_moments(clip: Path, tmp_path: Path) -> None:
    part = rendered(tmp_path, scene()[10:16], first=10)
    seen = media.read_video(Report.load(compared(clip, part, tmp_path / "out")).compare).astype(int)
    red = [np.nonzero(f[90, :, 0] - f[90, :, 1] > 120)[0] for f in seen]
    assert len(seen) == 6
    for f, x in enumerate(red):
        left = 20 + 4 * (10 + f)
        assert x.min() == pytest.approx(left, abs=2) and x.max() == pytest.approx(W + left + 19, abs=2)


def test_a_crop_cuts_both_sides_alike(clip: Path, tmp_path: Path) -> None:
    drawn = rendered(tmp_path, scene(shift=60))
    box = [40, 20, 160, 100]
    report = Report.load(compared(clip, drawn, tmp_path / "out", crop=box))
    seen = media.read_video(report.compare).astype(int)
    assert seen.shape == (N, 100, 2 * 160, 3) and report.metrics["crop_width"] == 160
    assert any("columns 40 to 199 and rows 20 to 119" in note for note in report.notes)
    for f in (6, 12):
        red = np.flatnonzero(seen[f, 60, :, 0] - seen[f, 60, :, 1] > 120)
        first = 20 + 4 * f - 40  # of the bar in the left pane; in the right one it lies 60 px further
        assert red.min() == pytest.approx(max(first, 0), abs=2) and red.max() == pytest.approx(
            160 + first + 60 + 19, abs=2
        )
    for wrong in ([0, 0, 161, 100], [200, 0, 160, 100], [0, -2, 160, 100]):
        with pytest.raises(Refused, match="bad_crop"):
            compared(clip, drawn, tmp_path / "out", crop=wrong)


def test_the_number_is_drawn_only_when_asked(clip: Path, tmp_path: Path) -> None:
    same = rendered(tmp_path, scene())
    corners = {}
    for debug in (False, True):
        seen = media.read_video(Report.load(compared(clip, same, tmp_path / str(debug), debug=debug)).compare)
        corners[debug] = [seen[-1, 8:40, x : x + 60].astype(int) for x in (8, W + 8)]
    assert all((np.abs(a - b) > 60).mean() > 0.05 for a, b in zip(corners[False], corners[True]))


def test_the_sheet_shows_the_asked_frames_real_above_simulated(clip: Path, tmp_path: Path) -> None:
    grey = rendered(tmp_path, np.full_like(scene()[5:15], 128), first=5)
    folder = compared(clip, grey, tmp_path / "out", sheet=[5, 7, 9, 11, 14])
    seen = media.read_image(folder / "sheet.png").astype(int)
    height = 480 * H // W
    assert seen.shape == (4 * height, 4 * 480, 3)
    assert (seen[height + 60 : 2 * height] == 128).all()  # below the frame numbers of the simulated row
    middle = seen[height // 2]
    red = np.flatnonzero(middle[:, 0] - middle[:, 1] > 120)
    starts = red[np.diff(red, prepend=-9) > 1] - 480 * np.arange(4)
    assert starts == pytest.approx([1.5 * (20 + 4 * f) for f in (5, 7, 9, 11)], abs=2)
    assert not seen[2 * height :, 480:].any()  # the second row holds one pair
    for number in (4, 15):
        with pytest.raises(Refused, match="bad_frame"):
            compared(clip, grey, tmp_path / "out", sheet=[number])


def test_other_grids_and_clocks_are_refused(clip: Path, tmp_path: Path) -> None:
    small = rendered(tmp_path / "small", scene()[:, ::2, ::2])
    with pytest.raises(Refused, match="other_grid"):
        compared(clip, small, tmp_path / "out")
    late = rendered(tmp_path / "late", scene(), first=N)
    with pytest.raises(Refused, match="other_clock"):
        compared(clip, late, tmp_path / "out")


# ---- show.mp4, the film for people ----


def painted(size: tuple[int, int] = (W, H), n: int = N) -> np.ndarray:
    """Another world than `scene`: evenly blue, with a green bar 40 px further on."""
    frames = np.full((n, size[1], size[0], 3), (40, 60, 150), np.uint8)
    for f in range(n):
        frames[f, size[1] // 3 : 2 * size[1] // 3, 60 + 4 * f : 80 + 4 * f] = (30, 200, 50)
    return frames


def pages(clip: Path, frames: Path, event: list[int], credit: str = "", of: Callable = np.asarray) -> list:
    """What `of` makes of every page of the film, and nothing kept of the pages: together they would fill the memory."""
    return [of(page) for page in show.film(Clip.load(clip), Frames.load(frames), event, credit)[0]]


def bars(page: np.ndarray) -> tuple[int | None, int | None]:
    """The left ends of the recording's bar and of the drawn one in the middle row of the page's picture."""
    row = page[show.HEAD + show.HIGH // 2].astype(int)
    found = [np.flatnonzero(sign * (row[:, 0] - row[:, 1]) > 120) for sign in (1, -1)]
    return tuple(int(x[0]) if len(x) else None for x in found)


def test_the_film_for_people_has_three_parts(clip: Path, tmp_path: Path) -> None:
    other = rendered(tmp_path, painted())

    def parts(page: np.ndarray) -> tuple:
        assert page.shape == (630, 1920, 3) and page.dtype == np.uint8
        return *bars(page), np.flatnonzero((page[show.HEAD : show.HEAD + show.HIGH] == 255).all((0, 2)))

    seen = pages(clip, other, [6, 8], of=parts)
    beside, slow, one = seen[:N], seen[N : N + 30], seen[N + 30 :]
    # in real time: three times as large, the recording in the left half and the drawing in the right one
    assert [real for real, *_ in beside] == pytest.approx([3 * (20 + 4 * f) for f in range(N)], abs=2)
    assert [drawn for _, drawn, _ in beside] == pytest.approx([960 + 3 * (60 + 4 * f) for f in range(N)], abs=2)
    # frames 6 to 8, each five times, and the last one for half a second more
    assert [real for real, *_ in slow] == pytest.approx([3 * (20 + 4 * min(6 + k // 5, 8)) for k in range(30)], abs=2)
    assert not any(len(white) for *_, white in beside + slow)
    # one picture, six times as large: the line crosses it in three seconds, and once more over the last pair
    assert len(one) == 180 and all(len(white) == 3 for *_, white in one)
    line = np.array([white[1] for *_, white in one])
    assert (line[0], line[90]) == pytest.approx((0.04 * 1920, 0.96 * 1920), abs=2) and abs(line[-1] - line[0]) < 5
    assert np.all(np.diff(line[:91]) >= 0) and np.all(np.diff(line[90:]) <= 0)
    for k, (real, drawn, _) in enumerate(one):
        f = min(6 + k // 5, 8)
        left, right = (
            6 * (20 + 4 * f),
            6 * (60 + 4 * f) + 120,
        )  # where the recording's bar begins and the drawn one ends
        if abs(line[k] - left) > 10:
            assert real == (pytest.approx(left, abs=3) if line[k] > left else None), k
        if abs(line[k] - right) > 10:
            assert (drawn is not None) == (line[k] < right), k


def test_titles_pace_and_credit_are_written_on_every_page(clip: Path, tmp_path: Path) -> None:
    other = rendered(tmp_path, painted())

    def ink(page: np.ndarray) -> list[tuple[int, int]]:
        """First and last column with text: over the left and the right half, and in both halves of the footer."""
        bars = [page[: show.HEAD], page[show.HEAD + show.HIGH :]]
        halves = [half for bar in bars for half in (bar[:, :960], bar[:, 960:])]
        columns = [np.flatnonzero((half > 100).any((0, 2))) for half in halves]
        return [(int(x[0]), int(x[-1])) if len(x) else (0, 0) for x in columns]

    texts = {credit: pages(clip, other, [6, 8], credit, ink) for credit in ("", "Video: Łukasz Müller,\n CC BY 4.0 ×")}
    for credit, seen in texts.items():
        assert seen[0] == seen[N - 1] and seen[N] == seen[N + 29] and seen[N + 30] == seen[-1]
        left, right, pace, whose = seen[0]
        assert sum(left) / 2 == pytest.approx(480, abs=3) and sum(right) / 2 == pytest.approx(480, abs=3)
        assert (whose == (0, 0)) == (credit == "") and pace[0] == pytest.approx(16, abs=3)
        assert whose[1] in (0, pytest.approx(960 - 16, abs=3))
        assert seen[N][2] != pace  # another pace
        assert seen[-1][0][1] > 950 and seen[-1][1][0] < 10  # one title over the whole picture


def test_an_upright_film_keeps_its_shape(tmp_path: Path) -> None:
    size, still = (108, 192), np.full((12, 192, 108, 3), 90, np.uint8)
    real, drawn = still.copy(), still.copy()
    for f in range(12):
        real[f, 70:130, 4 * f : 4 * f + 20] = (220, 40, 30)
        drawn[f, 70:130, 4 * f : 4 * f + 20] = (30, 200, 50)
    media.write_video(tmp_path / "real.mp4", real, FPS, crf=1)
    clip = Clip(tmp_path / "real.mp4", size, np.arange(12) / FPS).save(tmp_path / "clip")

    def lit(page: np.ndarray) -> tuple[int, int, int]:
        """The columns of the left half that the picture covers, and how many rows."""
        shown = page[show.HEAD : show.HEAD + show.HIGH, :960, 0] > 60
        columns = np.flatnonzero(shown.any(0))
        return int(columns[0]), int(columns[-1]) + 1, int(shown.any(1).sum())

    seen = pages(clip, rendered(tmp_path, drawn), [], of=lit)
    assert seen[0] == pytest.approx((480 - 152, 480 + 152, 540), abs=2)  # 540 px high, as wide as that makes it
    # The 60 rows with the bar fill the height, or 62 because a film's colours spread to the next row. So the picture is
    # 940 to 972 px wide, and the page is dark on both sides of it.
    assert 960 - 487 <= seen[-1][0] <= 960 - 469 and seen[-1][1:] == (960, 540)


def test_the_film_keeps_time_when_frames_are_missing_or_too_many(clip: Path, tmp_path: Path) -> None:
    def left(page: np.ndarray) -> int | None:
        return bars(page)[0]

    whole = Frames.load(rendered(tmp_path / "whole", painted()))
    second = Frames.load(rendered(tmp_path / "second", painted()[::2]))
    half = dataclasses.replace(second, t=whole.t[::2]).save(tmp_path / "half")
    seen = pages(clip, half, [6, 9], of=left)
    assert seen[: N - 1] == pytest.approx([3 * (20 + 4 * (f - f % 2)) for f in range(N - 1)], abs=2)
    assert seen[N - 1 : N + 14] == pytest.approx([3 * (20 + 4 * f) for f in [6] * 10 + [8] * 5], abs=2)
    # nothing of the event is drawn
    made, _, said = show.film(Clip.load(clip), Frames.load(half), [7, 7], "")
    assert sum(1 for _ in made) == N - 1 and "nothing of the event is drawn" in said
    # a camera with 240 pictures a second: the film shows 60, and each fourth picture of the clip when it runs in real time
    media.write_video(tmp_path / "fast.mp4", scene(), 240, crf=1)
    fast = Clip(tmp_path / "fast.mp4", (W, H), np.arange(N) / 240).save(tmp_path / "fast")
    drawn = dataclasses.replace(whole, t=np.arange(N) / 240).save(tmp_path / "fast_frames")
    assert show.film(Clip.load(fast), Frames.load(drawn), [], "")[1] == pytest.approx(60)
    seen = pages(fast, drawn, [0, 11], of=left)
    assert seen[:6] == pytest.approx([3 * (20 + 4 * f) for f in range(0, N, 4)], abs=2)
    assert seen[6:21] == pytest.approx([3 * (20 + 4 * int(0.8 * k + 0.01)) for k in range(15)], abs=2)


def test_an_event_or_a_credit_that_cannot_be_shown_is_refused(clip: Path, tmp_path: Path) -> None:
    same = rendered(tmp_path, scene())
    for event in ([5], [9, 6], [0, N], [-1, 4], [1, 2, 3]):
        with pytest.raises(Refused, match="bad_event"):
            pages(clip, same, event)
    with pytest.raises(Refused, match="bad_credit.* has no 상 영"):
        pages(clip, same, [], "영상: what?")
    with pytest.raises(Refused, match="bad_credit.*shorten"):
        pages(clip, same, [], "by many people " * 20)


def test_the_report_leaves_the_film_beside_the_video(clip: Path, tmp_path: Path) -> None:
    same = rendered(tmp_path, scene())
    folder = compared(clip, same, tmp_path / "out", show=True, event=[8, 9], credit="CC BY 4.0")
    film, report = media.probe(folder / "show.mp4"), Report.load(folder)
    assert (film["width"], film["height"], film["n_frames"]) == (1920, 630, N + 25 + 180)
    assert film["fps"] == pytest.approx(FPS) and report.compare == folder / "compare.mp4"
    assert any("frames 8 to 9 5 times slower" in note for note in report.notes)
    assert not (compared(clip, same, tmp_path / "without") / "show.mp4").exists()


def test_what_has_to_be_known_of_the_drawing_is_said_at_the_end(clip: Path, tmp_path: Path) -> None:
    line = "Computed before this film was made, on another computer. " * 4
    other = rendered(tmp_path, painted())
    drawn = Frames.load(other)
    drawn.about = [line]
    known = drawn.save(tmp_path / "known")
    ink = lambda page: int((page[show.HEAD : show.HEAD + show.HIGH, :, 1] > 150).sum())
    plain, told = (pages(clip, frames, [6, 8], of=ink) for frames in (other, known))
    assert told[: len(plain)] == plain and len(told) - len(plain) == round(show.READING * FPS)
    assert len(set(told[len(plain) :])) == 1 and told[-1] > 1000
    assert line in Report.load(compared(clip, known, tmp_path / "out")).notes
