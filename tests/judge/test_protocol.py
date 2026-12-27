from collections import Counter

import numpy as np
import pytest

from real2sim.judge.protocol import CROPS, SIGHT, WINDOWS, Pair, deal, limits

SEEDS = range(40)


def hands(rendered: list[int], seed: int) -> dict[int, list[Pair]]:
    found: dict[int, list[Pair]] = {}
    for pair in deal(rendered, WINDOWS, CROPS, SIGHT, seed):
        found.setdefault(pair.judge, []).append(pair)
    return found


@pytest.mark.parametrize(("rendered", "each"), [([], 3), ([1], 5), ([1, 2], 7)])
def test_no_judge_sees_a_take_and_window_twice(rendered: list[int], each: int) -> None:
    for seed in SEEDS:
        dealt = hands(rendered, seed)
        assert sorted(dealt) == list(range(1, 11))
        for pairs in dealt.values():
            assert Counter(p.kind for p in pairs) == Counter(real=1, sight=2, test=each - 3)
            shown = [(take, p.window) for p in pairs for take in ([p.take] if p.take else [1, 2])]
            assert len(shown) == len(set(shown))
            assert len({p.damage for p in pairs if p.kind == "sight"}) == 2


def test_every_window_and_crop_is_tested_once_and_every_damage_four_times() -> None:
    for seed in SEEDS:
        pairs = deal([1, 2], WINDOWS, CROPS, SIGHT, seed)
        tested = [(p.take, p.window, p.crop) for p in pairs if p.kind == "test"]
        assert len(tested) == len(set(tested)) == 40
        for name, places in SIGHT.items():
            assert sorted(p.crop for p in pairs if p.damage == name) == sorted(places)
            assert Counter(p.take for p in pairs if p.damage == name) == {1: 2, 2: 2}
        real = [(p.window, p.crop) for p in pairs if p.kind == "real"]
        assert len(set(real)) == 10
        assert len({p.name for p in pairs}) == 70


def test_sides_are_independent_coins() -> None:
    dealt = [deal([1, 2], WINDOWS, CROPS, SIGHT, seed) for seed in range(200)]
    left = np.array([[p.side == "left" for p in pairs] for pairs in dealt])
    assert abs(left.mean() - 0.5) < 0.02  # 14,000 coins
    assert np.abs(left.mean(0) - 0.5).max() < 0.16  # 200 coins for each place in the hand
    assert left.sum(1).std() == pytest.approx(np.sqrt(70) / 2, rel=0.2)  # not balanced by hand within a screen


def test_limits_are_those_of_the_protocol() -> None:
    assert limits(40) == (12, 28)  # 0.8 % by guessing
    assert limits(20) == (4, 16)  # one rendered take: 0.6 %


def test_other_designs_are_refused() -> None:
    with pytest.raises(ValueError, match="4 windows"):
        deal([1], {"rest": [1, 2, 3, 4]}, CROPS, SIGHT, 0)
    with pytest.raises(ValueError, match="unknown crop"):
        deal([1], WINDOWS, CROPS, {**SIGHT, "sharpened": ["feet", "feet", "feet", "sky"]}, 0)


@pytest.mark.parametrize(("rendered", "each"), [([1], 7), ([1, 2], 9)])
def test_every_judge_gets_a_pair_of_the_parent_and_one_of_ours_in_its_state(rendered: list[int], each: int) -> None:
    names = [f"scene-{n}" for n in range(10)]
    for seed in SEEDS:
        pairs = deal(rendered, WINDOWS, CROPS, SIGHT, seed, names)
        assert Counter(p.judge for p in pairs) == dict.fromkeys(range(1, 11), each)
        assert sorted(p.crop for p in pairs if p.kind == "parent") == names
        for ours in (p for p in pairs if p.kind == "matched"):
            hand = [p for p in pairs if p.judge == ours.judge]
            assert [p.crop for p in hand if p.kind == "parent"] == [ours.crop]
            assert (ours.take, ours.window) in {(p.take, p.window) for p in hand if p.kind == "test"}
        shown = Counter((p.take, p.window) for p in pairs if p.kind == "matched")
        assert max(shown.values()) <= (3 if len(rendered) == 1 else 2)


def test_the_comparison_needs_ten_pairs_and_a_render() -> None:
    with pytest.raises(ValueError, match="10 different pairs"):
        deal([1], WINDOWS, CROPS, SIGHT, 0, ["a", "b"])
    with pytest.raises(ValueError, match="a render of ours"):
        deal([], WINDOWS, CROPS, SIGHT, 0, [str(n) for n in range(10)])
