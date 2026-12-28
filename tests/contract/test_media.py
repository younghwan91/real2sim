import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from real2sim.contract import media

W, H, N = 160, 96, 50


@pytest.fixture(scope="module")
def video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Frame i is grey 20 + 4i, so a wrong frame shows in the numbers; a red patch marks the top-left corner."""
    frames = np.zeros((N, H, W, 3), np.uint8)
    frames[:] = (20 + 4 * np.arange(N))[:, None, None, None]
    frames[:, : H // 4, : W // 4] = (220, 30, 30)
    path = tmp_path_factory.mktemp("video") / "in.mp4"
    media.write_video(path, frames, 30)
    return path


def ffmpeg(*args: object) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def numbers(frames: np.ndarray) -> list[int]:
    return [round((float(f[H // 2 :, W // 2 :].mean()) - 20) / 4) for f in frames]


def test_frames_come_in_order_and_slices_work(video: Path) -> None:
    assert numbers(media.read_video(video)) == list(range(N))
    assert numbers(media.read_video(video, start=3, stop=10, step=4)) == [3, 7]
    assert numbers(media.read_video(video, start=-2)) == [48, 49]
    with pytest.raises(ValueError, match="no frames"):
        media.read_video(video, start=60)


def test_a_cut_without_re_encoding_shows_only_its_frames(video: Path, tmp_path: Path) -> None:
    ffmpeg("-ss", "0.5", "-i", video, "-c", "copy", tmp_path / "cut.mp4")
    info = media.probe(tmp_path / "cut.mp4")
    assert info["n_frames"] == 35 and info["times"][1] == pytest.approx(1 / 30, abs=1e-3)
    assert numbers(media.read_video(tmp_path / "cut.mp4")) == list(range(15, 50))


def test_an_upright_phone_video_stays_upright(video: Path, tmp_path: Path) -> None:
    ffmpeg("-display_rotation", "90", "-i", video, "-c", "copy", tmp_path / "phone.mp4")
    frame = media.read_video(tmp_path / "phone.mp4", stop=1)[0].astype(int)
    assert frame.shape == (W, H, 3)
    ys, xs = np.nonzero(frame[..., 0] - frame[..., 1] > 100)
    assert np.ptp(ys) == pytest.approx(W // 4, abs=2) and np.ptp(xs) == pytest.approx(H // 4, abs=2)


def test_hdr_is_refused_with_a_reason(video: Path, tmp_path: Path) -> None:
    tags = ("-colorspace", "bt2020nc", "-color_trc", "arib-std-b67", "-color_primaries", "bt2020")
    ffmpeg("-i", video, "-frames:v", "2", "-c:v", "libx264", *tags, tmp_path / "hdr.mp4")
    with pytest.raises(ValueError, match="HDR"):
        media.read_video(tmp_path / "hdr.mp4")


def test_float_pictures_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uint8"):
        media.write_video(tmp_path / "x.mp4", np.zeros((2, H, W, 3), np.float32), 30)
    with pytest.raises(ValueError, match="uint8"):
        media.write_image(tmp_path / "x.png", np.zeros((H, W, 3)))


def test_large_videos_are_decoded_once(video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(media, "CACHE_BYTES", (0, 1e9))
    first = np.array(media.read_video(video, start=5, stop=8))
    monkeypatch.setattr(media, "_decode", lambda *a: pytest.fail("decoded again"))
    again = media.read_video(video, start=5, stop=8)
    np.testing.assert_array_equal(first, again)
    assert numbers(again) == [5, 6, 7] and not again.flags.writeable
    assert [p.suffix for p in (tmp_path / "cache" / "decoded").iterdir()] == [".npy"]


def test_pictures_can_be_written_one_by_one(tmp_path: Path) -> None:
    grey = (np.full((H, W, 3), 20 + 4 * i, np.uint8) for i in range(12))
    media.write_video(tmp_path / "one_by_one.mp4", grey, 30)
    assert numbers(media.read_video(tmp_path / "one_by_one.mp4")) == list(range(12))


def test_a_picture_of_another_size_leaves_no_file(tmp_path: Path) -> None:
    pictures = (np.zeros((H, W + 2 * i, 3), np.uint8) for i in range(2))
    with pytest.raises(ValueError, match="pictures must be"):
        media.write_video(tmp_path / "broken.mp4", pictures, 30)
    assert not (tmp_path / "broken.mp4").exists()
    with pytest.raises(ValueError, match="no frames"):
        media.write_video(tmp_path / "empty.mp4", iter([]), 30)


def test_an_encoder_that_fails_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        media.write_video(tmp_path / "odd.mp4", np.zeros((3, 95, 161, 3), np.uint8), 30)


SIDE, PERIOD = 192, 48


def waves(path: Path, turn: int = 0, layout: str = "420") -> None:
    """Brightness and colour rise and fall together, in frame 0 along x, in frame 1 along y. Every sample is taken where
    H.264 says it lies: colour on the left one of two columns and between two rows."""
    at = np.arange(SIDE) + 0.5
    across = at if layout == "444" else np.arange(SIDE // 2) * 2 + 0.5
    down = np.arange(SIDE // 2) * 2 + 1.0 if layout == "420" else at
    planes = []
    for axis in range(2):
        for x, y, middle, size in ((at, at, 126, 40), (across, down, 128, 30), (across, down, 128, 30)):
            place = np.broadcast_to(x[None, :] if axis == 0 else y[:, None], (len(y), len(x)))
            planes.append(np.round(middle + size * np.cos(2 * np.pi * place / PERIOD)).astype(np.uint8).tobytes())
    raw = path.with_suffix(".yuv")
    raw.write_bytes(b"".join(planes))
    tags = ("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv")
    form = ("-f", "rawvideo", "-pix_fmt", f"yuv{layout}p", "-s", f"{SIDE}x{SIDE}", "-r", "30")
    ffmpeg(*form, *tags, "-i", raw, "-c:v", "libx264", "-qp", "0", *tags, path.with_suffix(".flat.mp4"))
    ffmpeg("-display_rotation", turn, "-i", path.with_suffix(".flat.mp4"), "-c", "copy", path)


def colour_lags(frames: np.ndarray) -> list[float]:
    """Per frame, by how many pixels colour lies further along the wave than brightness."""
    lags = []
    for picture in frames.astype(float):
        bright = picture @ [0.2126, 0.7152, 0.0722]
        red = picture[..., 0] - bright
        lines = [(bright.mean(axis), red.mean(axis)) for axis in range(2)]
        bright, red = max(lines, key=lambda pair: np.ptp(pair[0]))
        period = PERIOD * len(bright) / SIDE
        turn = np.exp(-2j * np.pi * np.arange(len(bright)) / period)
        inner = slice(int(period), len(bright) - int(period))
        phase = np.angle((bright * turn)[inner].sum() / (red * turn)[inner].sum())
        lags.append(phase * period / (2 * np.pi))
    return lags


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_colour_lies_where_brightness_lies(turn: int, tmp_path: Path) -> None:
    waves(tmp_path / "waves.mp4", turn)
    for size in (None, (SIDE // 2, SIDE // 2), (SIDE // 3, SIDE // 3)):
        lags = colour_lags(media.read_video(tmp_path / "waves.mp4", size))
        assert lags == pytest.approx([0, 0], abs=0.04), f"{size}"


@pytest.mark.parametrize("layout", ["422", "444"])
def test_colour_that_is_not_halved_stays_in_place(layout: str, tmp_path: Path) -> None:
    waves(tmp_path / "waves.mp4", layout=layout)
    assert colour_lags(media.read_video(tmp_path / "waves.mp4")) == pytest.approx([0, 0], abs=0.04)


def test_written_colour_comes_back_in_place(tmp_path: Path) -> None:
    waves(tmp_path / "waves.mp4")
    media.write_video(tmp_path / "again.mp4", media.read_video(tmp_path / "waves.mp4"), 30, crf=1)
    assert colour_lags(media.read_video(tmp_path / "again.mp4")) == pytest.approx([0, 0], abs=0.04)


def test_a_written_film_names_its_colours(tmp_path: Path) -> None:
    """A browser that is not told takes a film of few lines for one of the old standard, and shows it up to 19 levels off."""
    media.write_video(tmp_path / "film.mp4", np.zeros((2, H, W, 3), np.uint8), 30)
    names = dict.fromkeys(("color_space", "color_primaries", "color_transfer"), "bt709")
    names |= {"color_range": "tv", "chroma_location": "left"}
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", f"stream={','.join(names)}"]
    said = subprocess.run([*command, "-of", "json", tmp_path / "film.mp4"], check=True, capture_output=True).stdout
    assert json.loads(said)["streams"] == [names]


def test_another_way_to_decode_makes_another_file(video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("R2S_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(media, "CACHE_BYTES", (0, 1e9))
    media.read_video(video)
    old = media._scale
    monkeypatch.setattr(media, "_scale", lambda info, size: old(info, size) + ":out_v_chr_pos=0")
    media.read_video(video)
    assert len(list((tmp_path / "cache" / "decoded").iterdir())) == 2


def test_pictures_without_a_time_stamp_get_one_and_are_not_encoded_anew(video: Path, tmp_path: Path) -> None:
    """As the AVI files of test laboratories: MPEG-4 with pictures that wait for a later one."""
    ffmpeg("-i", video, "-c:v", "mpeg4", "-q:v", "2", "-bf", "2", "-g", "25", tmp_path / "old.avi")
    with pytest.raises(ValueError, match="without a time stamp"):
        media.probe(tmp_path / "old.avi")
    made = media.timed(tmp_path / "old.avi", tmp_path / "timed.mp4")
    assert media.probe(made)["n_frames"] == N and numbers(media.read_video(made)) == list(range(N))
    assert media.timed(video, tmp_path / "other.mp4") == video and not (tmp_path / "other.mp4").exists()
