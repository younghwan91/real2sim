"""Followed places on surfaces."""

from dataclasses import replace

import numpy as np
import pytest

from real2sim.contract import ArtifactError, Tracks, mesh

CELLS = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])


def some(rows: int = 4) -> Tracks:
    uv = np.full((rows, 3, 2), 20.0)
    uv[2, 1] = np.nan
    known = np.isfinite(uv).all(-1)
    return Tracks(
        size=(64, 48),
        objects=["ball", "card"],
        frames=np.arange(rows) * 2 + 10,
        t=np.arange(rows) / 15,
        uv=uv,
        visible=known.copy(),
        sigma=np.where(known, 0.2, np.nan),
        object=np.array([0, 0, 1]),
        start=np.array([0, 1, 0]),
        moves=np.array([True, True, False]),
    )


def tied(**change: object) -> Tracks:
    shares = np.array([[0.5, 0.7, -0.2], [0, 0, 0], [1, 0, 0]])  # below 0: outside the body, on a finer surface
    given = {"nodes": np.array([[1, 2, 3], [-1, -1, -1], [0, 1, 2]]), "weights": shares}
    return replace(some(), **given | {"bound_to": dict.fromkeys(("ball", "card"), mesh.digest(CELLS))} | change)


def test_tracks_come_back_as_they_were_saved(tmp_path) -> None:
    again = Tracks.load(some().save(tmp_path / "tracks"))
    np.testing.assert_array_equal(again.uv, some().uv)
    assert again.objects == ["ball", "card"] and again.nodes is None and again.size == (64, 48)
    assert again.terms == "" and Tracks.load(replace(some(), terms="research").save(tmp_path / "t")).terms == "research"
    np.testing.assert_array_equal(Tracks.load(tied().save(tmp_path / "tied")).weights, tied().weights)


def test_a_clip_without_a_single_point_is_still_tracks(tmp_path) -> None:
    nothing = {"uv": np.empty((4, 0, 2)), "visible": np.empty((4, 0), bool), "sigma": np.empty((4, 0))}
    names = {"object": np.empty(0, int), "start": np.empty(0, int), "moves": np.empty(0, bool)}
    assert Tracks.load(replace(some(), **nothing, **names).save(tmp_path)).uv.shape == (4, 0, 2)


@pytest.mark.parametrize(
    ("name", "index", "value", "said"),
    [
        ("uv", (0, 0, 0), np.nan, "known at the same places"),
        ("sigma", (0, 0), 0.0, "positive"),
        ("sigma", (0, 0), np.nan, "known at the same places"),
        ("visible", (2, 1), True, "needs a place"),
        ("visible", (0, 2), False, "in its row `start`"),
        ("uv", (3, 0, 0), 65.0, "outside the picture"),
        ("start", 1, 2, "in its row `start`"),
        ("start", 1, 4, "from 0 to 3"),
        ("object", 0, 2, "object must be numbers from 0 to 1"),
        ("objects", 0, "Bal", "bad object id"),
        ("frames", 1, 0, "increasing clip frame numbers"),
    ],
)
def test_what_a_fit_could_misread_is_refused(tmp_path, name, index, value, said) -> None:
    tracks = some()
    getattr(tracks, name)[index] = value
    with pytest.raises(ArtifactError, match=said):
        tracks.save(tmp_path)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"weights": None}, "belong together"),
        ({"weights": np.full((3, 3), 0.3)}, "add up to 1"),
        ({"weights": np.full((3, 2), 0.5)}, "weights has shape"),
        ({"nodes": np.array([[1, 2, -1], [-1] * 3, [0, 1, 2]])}, "-1 in a whole row"),
        ({"bound_to": {"card": "0" * 64}}, "must name the body of ball"),
        ({"bound_to": dict.fromkeys(("ball", "card"), "pillow.npz")}, "no sha256"),
        ({"nodes": None, "weights": None}, "nothing is tied"),
    ],
)
def test_a_tie_names_its_body(tmp_path, change: dict, said: str) -> None:
    with pytest.raises(ArtifactError, match=said):
        tied(**change).save(tmp_path)


def test_tied_places_move_with_their_body_and_with_no_other() -> None:
    nodes = np.random.default_rng(0).random((7, 5, 3))
    columns, which, weights = tied().ties("ball", CELLS)
    assert columns.tolist() == [0] and which.tolist() == [[1, 2, 3]]
    at = mesh.carry(nodes, which, weights)
    np.testing.assert_allclose(at[:, 0], 0.5 * nodes[:, 1] + 0.7 * nodes[:, 2] - 0.2 * nodes[:, 3])
    with pytest.raises(ArtifactError, match="tied to another mesh"):
        tied().ties("ball", CELLS[::-1])
    with pytest.raises(ArtifactError, match="tied to another mesh"):
        some().ties("ball", CELLS)
