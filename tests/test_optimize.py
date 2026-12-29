"""The ILP must match brute force; local search must keep the deck legal."""

import random
from collections import Counter
from itertools import combinations
from math import comb

import pytest

from model import SAREK_TYPES, Card
from optimize import InfeasibleError, local_search, marginal_gains, solve_ilp, types_objective
from scoring import normalised_weights

TYPES = ["Elf", "Druid", "Human", "Wizard", "Merfolk", "Angel", "Beast", "Vulcan", "Advisor", "Cat"]
WEIGHTS = {2: 1.0, 3: 2.0, 4: 1.0, 6: 0.5}   # m = 6 exceeds N = 4/5: whole deck


def random_pool(seed, size=10):
    rng = random.Random(seed)
    pool = []
    for i in range(size):
        subtypes = tuple(rng.sample(TYPES, rng.randint(1, 3)))
        if i == 0:
            subtypes = ("Borg", "Drone")            # contributes nothing
        pool.append(Card(f"card{i}", rng.randint(1, 6), subtypes, quality=rng.choice([0.5, 1.0, 2.0])))
    return pool


def legal(deck_idx, pool, n, curve, forced, banned):
    if len(deck_idx) != n or not set(forced) <= set(deck_idx) or set(banned) & set(deck_idx):
        return False
    counts = Counter(pool[i].bucket for i in deck_idx)
    for b, (lo, hi) in curve.items():
        if lo is not None and counts[b] < lo or hi is not None and counts[b] > hi:
            return False
    return True


def brute_best(pool, n, curve, forced, banned, lam):
    best = None
    for combo in combinations(range(len(pool)), n):
        if legal(combo, pool, n, curve, forced, banned):
            val = types_objective([pool[i] for i in combo], WEIGHTS, lam)
            best = val if best is None else max(best, val)
    return best


def test_marginal_gains_sum_to_presence_probability():
    n = 12
    g = marginal_gains(n, WEIGHTS)
    w = normalised_weights(WEIGHTS)
    for k in range(n + 1):
        p = sum(wm * (1 - comb(n - k, min(m, n)) / comb(n, min(m, n))) for m, wm in w.items())
        assert sum(g[:k]) == pytest.approx(p)
    assert all(a >= b - 1e-15 for a, b in zip(g, g[1:]))   # non-increasing: exact linearisation


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("n", [4, 5])
def test_ilp_matches_brute_force(seed, n):
    pool = random_pool(seed)
    curve = {1: (None, 2), 2: (1, None), 6: (None, 1)}
    forced = [seed % len(pool)] if seed % 2 else []
    banned = [(seed + 3) % len(pool)]
    lam = 0.1 if seed % 3 == 0 else 0.0
    best = brute_best(pool, n, curve, forced, banned, lam)
    if best is None:
        with pytest.raises(InfeasibleError):
            solve_ilp(pool, n, WEIGHTS, curve, forced, banned, lam)
        return
    res = solve_ilp(pool, n, WEIGHTS, curve, forced, banned, lam)
    assert legal(res.deck, pool, n, curve, forced, banned)
    assert res.objective == pytest.approx(best, abs=1e-7)


def test_ilp_ignores_sarek_types():
    # A Vulcan Advisor adds nothing on top of Sarek; the plain Elf adds a type.
    pool = [Card("v", 2, ("Vulcan", "Advisor")), Card("e", 2, ("Elf",)), Card("h", 2, ("Human",))]
    res = solve_ilp(pool, 2, {2: 1})
    assert sorted(res.deck) == [1, 2]
    assert res.expected_types == pytest.approx(4)  # Elf, Human, Vulcan, Advisor


def test_ilp_infeasible_curve():
    pool = [Card(f"c{i}", 2, ("Elf",)) for i in range(5)]
    with pytest.raises(InfeasibleError):
        solve_ilp(pool, 3, {2: 1}, curve={2: (None, 2)})


def test_local_search_keeps_curve_and_forced():
    rng = random.Random(0)
    names = [f"T{i}" for i in range(40)]
    pool = [Card(f"c{i}", rng.randint(1, 6), tuple(rng.sample(names, 2))) for i in range(30)]
    n, forced = 12, [3, 7]
    curve = {b: (None, None) for b in range(1, 7)}
    start = solve_ilp(pool, n, {3: 1, 5: 1}, curve, forced).deck
    res = local_search(pool, start, {3: 1, 5: 1}, trials=500, seed=1, iterations=300, forced=forced)
    assert len(set(res.deck)) == n
    assert set(forced) <= set(res.deck)
    assert Counter(pool[i].bucket for i in res.deck) == Counter(pool[i].bucket for i in start)
    assert res.score >= res.start_score


def test_x_spell_fills_whichever_allowed_bucket_the_curve_needs():
    krasis = Card("Krasis", 2, ("Jellyfish", "Hydra", "Beast"), flex_from=4.0)
    pool = [krasis, Card("two", 2, ("Elf",)), Card("other two", 2, ("Cat",)), Card("four", 4, ("Angel",))]
    assert krasis.buckets == (4, 5, 6)
    for b in (5, 6):
        res = solve_ilp(pool, 3, WEIGHTS, {2: (1, 1), 4: (1, 1), b: (1, 1)})
        assert dict(zip(res.deck, res.buckets))[0] == b
        ls = local_search(pool, res.deck, WEIGHTS, trials=200, seed=1, iterations=200, buckets=res.buckets)
        assert all(slot in pool[i].buckets for i, slot in zip(ls.deck, res.buckets))
    with pytest.raises(InfeasibleError):       # it can't be a 2-drop or 3-drop
        solve_ilp(pool, 4, WEIGHTS, {2: (3, 3)})


def test_min_ramp_holds_through_both_stages():
    # Ramp cards share one type, so without the minimum the optimizer avoids them.
    pool = [Card(f"dork{i}", 1 + i % 2, ("Elf",), is_ramp=True) for i in range(6)]
    pool += [Card(f"c{i}", 1 + i % 2, (f"A{i}", f"B{i}")) for i in range(12)]

    def ramp(deck):
        return sum(pool[i].is_ramp for i in deck)

    assert ramp(solve_ilp(pool, 8, WEIGHTS).deck) == 0
    res = solve_ilp(pool, 8, WEIGHTS, min_ramp=3)
    assert ramp(res.deck) == 3
    ls = local_search(pool, res.deck, WEIGHTS, trials=200, seed=1, iterations=500, t_start=1.0,
                      buckets=res.buckets, min_ramp=3)
    assert ls.accepted > 0 and ramp(ls.deck) >= 3
    with pytest.raises(InfeasibleError):
        solve_ilp(pool, 8, WEIGHTS, min_ramp=7)


@pytest.mark.parametrize("seed", range(8))
def test_ilp_is_near_optimal_with_conditional_tokens(seed):
    rng = random.Random(seed)
    pool = [Card(f"c{i}", 1, tuple(rng.sample(TYPES, 2)), maybe_token_types=tuple(rng.sample(TYPES, 2)) if i < 3 else ())
            for i in range(10)]
    best = brute_best(pool, 4, {}, [], [], 0.0)
    assert best - 0.1 <= solve_ilp(pool, 4, WEIGHTS).objective <= best + 1e-9


def test_conditional_type_is_worth_less_than_certain_but_more_than_none():
    pool = [Card("base", 2, ("Human",)), Card("sure", 2, ("Elf",), token_types=("Cat",)),
            Card("maybe", 2, ("Elf",), maybe_token_types=("Cat",)), Card("none", 2, ("Elf",))]
    values = [types_objective([pool[0], c], WEIGHTS) for c in pool[1:]]
    assert values == pytest.approx([3.0, 2.5, 2.0])


def test_fast_ramp_bonus_prefers_three_type_ramp_in_both_stages():
    # "fast" repeats types the deck already has, so only the bonus makes it better than "slow".
    base = [Card("a", 2, ("Elf", "Druid", "Human")), Card("b", 2, ("Elf", "Druid", "Human"))]
    pool = base + [Card("fast", 2, ("Elf", "Druid", "Human"), is_ramp=True),
                   Card("slow", 2, ("Mole", "Druid"), is_ramp=True)]

    def solve(bonus):
        return solve_ilp(pool, 3, WEIGHTS, forced=[0, 1], min_ramp=1, fast_ramp_bonus=bonus)

    plain, boosted = solve(0.0), solve(2.0)
    assert plain.deck == [0, 1, 3] and boosted.deck == [0, 1, 2]
    assert boosted.objective == pytest.approx(types_objective([pool[i] for i in boosted.deck], WEIGHTS) + 2.0)
    for start in (plain.deck, boosted.deck):
        for bonus, want in ((0.0, 3), (20.0, 2)):
            ls = local_search(pool, start, WEIGHTS, trials=500, seed=1, iterations=200, forced=[0, 1],
                              min_ramp=1, fast_ramp_bonus=bonus)
            assert want in ls.deck or (bonus == 0.0 and ls.score == pytest.approx(ls.start_score))
