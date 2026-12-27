"""expected_distinct vs brute force, and Monte Carlo sarek_score sanity checks."""

import random
from fractions import Fraction
from itertools import combinations, product

import pytest

from model import SAREK_TYPES, Card
from scoring import expected_distinct, sarek_score, type_counts

TYPE_POOL = ["Elf", "Druid", "Human", "Wizard", "Merfolk", "Angel", "Vulcan", "Beast", "Soldier"]


def brute_expected(deck, m, always=()):
    """Average distinct types over every m-subset of the deck."""
    m = min(m, len(deck))
    subsets = list(combinations(deck, m))
    total = sum(len(set(always).union(*(c.types for c in s))) for s in subsets)
    return Fraction(total, len(subsets))


def brute_sarek_value(deck, weights, bonus):
    """Exact weighted Sarek payout by enumerating every board."""
    wsum = sum(weights.values())
    value = 0.0
    for m, w in weights.items():
        subsets = list(combinations(deck, min(m, len(deck))))
        vals = []
        for s in subsets:
            t = len(set(SAREK_TYPES).union(*(c.types for c in s)))
            vals.append(t // 5 + bonus * (t >= 15))
        value += w / wsum * sum(vals) / len(vals)
    return value


def random_deck(rng, n):
    return [Card(f"c{i}", 1, tuple(rng.sample(TYPE_POOL, rng.randint(1, 3)))) for i in range(n)]


def test_worked_example_is_ten_thirds():
    deck = [Card("a", 1, ("Elf", "Druid")), Card("b", 1, ("Elf", "Warrior")),
            Card("c", 1, ("Human", "Wizard")), Card("d", 1, ("Merfolk",))]
    assert expected_distinct(deck, 2) == pytest.approx(10 / 3)
    assert brute_expected(deck, 2) == Fraction(10, 3)


@pytest.mark.parametrize("seed", range(8))
def test_matches_brute_force_on_random_decks(seed):
    rng = random.Random(seed)
    deck = random_deck(rng, rng.randint(2, 8))
    for m in range(1, len(deck) + 2):     # includes m > N (whole deck)
        assert expected_distinct(deck, m) == pytest.approx(float(brute_expected(deck, m)))
        assert expected_distinct(deck, m, SAREK_TYPES) == pytest.approx(
            float(brute_expected(deck, m, SAREK_TYPES)))


def test_borg_and_changeling_add_no_types():
    deck = [Card("drone", 2, ("Borg", "Drone")),
            Card("shifter", 3, ("Shapeshifter",), keywords=("Changeling",))]
    assert expected_distinct(deck, 2) == 0
    assert expected_distinct(deck, 2, SAREK_TYPES) == 2
    res = sarek_score(deck, {2: 1}, trials=500, seed=0)
    assert res.boards[0].mean_types == 2      # only Vulcan + Advisor
    assert res.score == 0


def test_deterministic_when_board_is_whole_deck():
    # 13 distinct types + Sarek's 2 = 15: floor(15/5) = 3 cards, plus the bonus.
    names = ["Elf", "Druid", "Human", "Wizard", "Merfolk", "Angel", "Beast",
             "Soldier", "Cat", "Bird", "Spirit", "Giant", "Faerie"]
    deck = [Card(f"c{i}", 1, (names[2 * i], names[2 * i + 1]) if 2 * i + 1 < len(names) else (names[2 * i],))
            for i in range(7)]
    res = sarek_score(deck, {7: 1}, trials=100, seed=3, bonus=0.5)
    assert res.boards[0].mean_types == 15
    assert res.score == pytest.approx(3.5)
    assert res.boards[0].p_at_least == {5: 1.0, 10: 1.0, 15: 1.0, 20: 0.0}


def test_monte_carlo_matches_exact_enumeration():
    rng = random.Random(11)
    deck = [Card(f"c{i}", 1, tuple(rng.sample(TYPE_POOL + ["Cat", "Bird", "Giant", "Spirit", "Ooze"], 3)))
            for i in range(10)]
    weights = {3: 1.0, 4: 2.0, 5: 1.0}
    exact = brute_sarek_value(deck, weights, bonus=1.0)
    est = sarek_score(deck, weights, trials=100_000, seed=5, bonus=1.0).score
    assert est == pytest.approx(exact, abs=0.01)


def test_mean_types_matches_expected_distinct():
    rng = random.Random(2)
    deck = random_deck(rng, 12)
    res = sarek_score(deck, {4: 1}, trials=100_000, seed=9)
    assert res.boards[0].mean_types == pytest.approx(expected_distinct(deck, 4, SAREK_TYPES), abs=0.02)


def test_same_seed_same_score():
    rng = random.Random(4)
    deck = random_deck(rng, 15)
    a = sarek_score(deck, {3: 1, 6: 1}, trials=2000, seed=42).score
    b = sarek_score(deck, {3: 1, 6: 1}, trials=2000, seed=42).score
    assert a == b


def maybe_deck():
    rng = random.Random(7)
    return [Card(f"c{i}", 1, tuple(rng.sample(TYPE_POOL, 2)),
                 maybe_token_types=tuple(rng.sample(TYPE_POOL + ["Zombie", "Ooze"], 2)) if i % 2 else (),
                 maybe_chance=0.5 if i % 4 == 1 else 0.2) for i in range(7)]


def test_conditional_tokens_match_brute_force():
    """Average over every board and every way the conditional tokens can turn out."""
    deck = maybe_deck()
    weights = {2: 1.0, 4: 1.0}
    value = 0.0
    for m in weights:
        types = 0.0
        subsets = list(combinations(deck, m))
        for s in subsets:
            for outcome in product([False, True], repeat=m):
                p = 1.0
                for c, there in zip(s, outcome):
                    p *= c.maybe_chance if there else 1 - c.maybe_chance
                t = len(SAREK_TYPES.union(*(c.types | c.maybe_types if there else c.types
                                           for c, there in zip(s, outcome))))
                types += p * t / len(subsets)
                value += p * (t // 5 + (t >= 15)) / len(subsets) / 2
        assert expected_distinct(deck, m, SAREK_TYPES) == pytest.approx(types)
    assert sarek_score(deck, weights, trials=100_000, seed=1).score == pytest.approx(value, abs=0.01)


def test_type_counts_adds_conditional_tokens_as_fractions():
    deck = [Card("a", 1, ("Zombie",)), Card("b", 1, ("Elf",), maybe_token_types=("Zombie",))]
    assert type_counts(deck) == {"Zombie": 1.5, "Elf": 1}
