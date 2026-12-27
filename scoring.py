"""Scoring a creature package for Sarek, Federation Ambassador.

Two measures:

1. `expected_distinct` - the exact expected number of distinct creature types
   on a board of m creatures drawn (as whole cards) from the deck. This is
   linear in "how many cards of each type", which is what lets the ILP in
   optimize.py optimise it exactly.

2. `sarek_score` - a Monte Carlo estimate of what Sarek actually pays out:
   floor(types / 5) cards, plus `bonus` when types >= 15 (the +1/+1 counters),
   averaged over board sizes m with user weights. The thresholds make this
   non-linear, so it is estimated by sampling.

Board model: Sarek is always on the battlefield, so his types (Vulcan,
Advisor) are always counted; the m other creatures are a uniformly random
m-subset of the deck's creature slots. A card's conditional token types
(`maybe_types`) are there with probability `maybe_chance`, independently per card.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import comb
from typing import Iterable, Mapping, Sequence

import numpy as np

from model import SAREK_TYPES, Card

THRESHOLDS = (5, 10, 15, 20)
BATCH = 20_000  # Monte Carlo trials processed per numpy batch (bounds memory use)


# --------------------------------------------------------------------------
# Exact expectation
# --------------------------------------------------------------------------

def type_counts(deck: Iterable[Card], exclude: Iterable[str] = ()) -> Counter:
    """How many deck cards carry each type; conditional tokens count as their chance (e.g. 0.5)."""
    exclude = set(exclude)
    counts: Counter = Counter()
    for card in deck:
        for t in card.types - exclude:
            counts[t] += 1
        for t in card.maybe_types - exclude:
            counts[t] += card.maybe_chance
    return counts


def expected_distinct(deck: Sequence[Card], m: int, always: Iterable[str] = ()) -> float:
    """Exact E[# distinct types] for m whole cards sampled without replacement.

    By linearity of expectation, each type t is present unless all m cards
    come from the N - n_t cards without it:
        E = sum_t 1 - C(N - n_t, m) / C(N, m)
    A card that brings t only with chance p may also be drawn without it, with
    probability 1 - p; summing over how many such cards are drawn gives
        P(t absent) = sum_j e_j(1 - p_1, 1 - p_2, ...) * C(N - n_t - h_t, m - j) / C(N, m)
    for h_t such cards, e_j being the elementary symmetric polynomials.
    math.comb returns 0 when m > N - n_t, i.e. the type is certain to appear.
    `always` are types that are always present (Sarek's own); they count 1 each.
    If m > N the whole deck is on the board.
    """
    n = len(deck)
    if n == 0:
        return float(len(set(always)))
    always = set(always)
    m = min(m, n)
    total = comb(n, m)
    certain = Counter(t for c in deck for t in c.types - always)
    misses: dict[str, list[float]] = {}               # type -> 1 - p of each card that may bring it
    for c in deck:
        for t in c.maybe_types - always:
            misses.setdefault(t, []).append(1.0 - c.maybe_chance)
    result = float(len(always))
    for t in certain.keys() | misses.keys():
        e = [1.0]
        for q in misses.get(t, ()):
            e = [a + q * b for a, b in zip(e + [0.0], [0.0] + e)]
        without = n - certain[t] - (len(e) - 1)
        result += 1.0 - sum(ej * comb(without, m - j) for j, ej in enumerate(e) if j <= m) / total
    return result


def normalised_weights(weights: Mapping[int, float]) -> dict[int, float]:
    """Board-size weights scaled to sum to 1 (zero weights are dropped)."""
    total = sum(w for w in weights.values() if w > 0)
    if total <= 0:
        raise ValueError("board-size weights must have a positive sum")
    return {int(m): w / total for m, w in sorted(weights.items()) if w > 0}


def weighted_expected_distinct(
    deck: Sequence[Card], weights: Mapping[int, float], always: Iterable[str] = SAREK_TYPES
) -> float:
    """Weighted average over board sizes of `expected_distinct` (includes Sarek's types)."""
    always = tuple(always)
    return sum(w * expected_distinct(deck, m, always) for m, w in normalised_weights(weights).items())


# --------------------------------------------------------------------------
# Monte Carlo threshold scoring
# --------------------------------------------------------------------------

@dataclass
class CardMasks:
    """Type bitmasks for a list of cards; index it with a list of positions to get a deck."""
    sure: np.ndarray      # (cards, words) uint64: types the card always brings
    maybe: np.ndarray     # (cards, words) uint64: types of its conditional tokens
    chance: np.ndarray    # (cards,) probability that the `maybe` types are there

    def __len__(self) -> int:
        return len(self.sure)

    def __getitem__(self, idx) -> "CardMasks":
        return CardMasks(self.sure[idx], self.maybe[idx], self.chance[idx])


class TypeIndex:
    """Assigns each creature type a bit, and encodes cards as uint64 bitmasks.

    Sarek's own types are left out of the index: they are always present, so
    the scorer adds len(SAREK_TYPES) to every board instead.
    """

    def __init__(self, cards: Iterable[Card], always: Iterable[str] = SAREK_TYPES):
        self.always = frozenset(always)
        names = sorted({t for c in cards for t in c.types | c.maybe_types} - self.always)
        self.bit = {t: i for i, t in enumerate(names)}
        self.words = max(1, (len(names) + 63) // 64)

    def masks(self, cards: Sequence[Card]) -> CardMasks:
        """Bitmasks of every card's certain and conditional types."""
        return CardMasks(self._encode([c.types for c in cards]), self._encode([c.maybe_types for c in cards]),
                         np.array([c.maybe_chance for c in cards], dtype=np.float64))

    def _encode(self, type_sets: Sequence[Iterable[str]]) -> np.ndarray:
        """(len(type_sets), words) uint64 array; bit i set if the set has type i."""
        out = np.zeros((len(type_sets), self.words), dtype=np.uint64)
        for row, types in enumerate(type_sets):
            for t in types:
                i = self.bit.get(t)
                if i is not None:
                    out[row, i // 64] |= np.uint64(1) << np.uint64(i % 64)
        return out


def popcount(a: np.ndarray) -> np.ndarray:
    """Number of set bits per element (numpy >= 2 has a native ufunc)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a)
    bytes_ = a.view(np.uint8).reshape(*a.shape, 8)
    return np.unpackbits(bytes_, axis=-1).sum(axis=-1)


def sample_indices(rng: np.random.Generator, n: int, m: int, trials: int) -> np.ndarray:
    """(trials, m) array: each row is a uniform m-subset of range(n)."""
    if m >= n:
        return np.tile(np.arange(n), (trials, 1))
    # The m smallest of n i.i.d. uniforms sit at a uniformly random m-subset.
    keys = rng.random((trials, n))
    return np.argpartition(keys, m - 1, axis=1)[:, :m]


@dataclass
class BoardStats:
    """Results for one board size m."""
    m: int
    weight: float
    mean_types: float
    mean_value: float
    p_at_least: dict[int, float]  # threshold -> P(types >= threshold)


@dataclass
class ScoreResult:
    score: float                 # weighted average Sarek value
    boards: list[BoardStats]


def board_value(types: np.ndarray, bonus: float) -> np.ndarray:
    """Sarek's payout for boards with `types` distinct types (Sarek's included)."""
    return types // 5 + bonus * (types >= 15)


class SarekScorer:
    """Monte Carlo scorer with common random numbers.

    The sampled *positions* in the deck, and the dice deciding whether conditional
    tokens are there, are drawn once, at construction. Every
    deck evaluated with the same scorer reuses them, so two decks that differ
    by one swapped card (same position) are compared on identical boards and
    the difference is not drowned in sampling noise.
    """

    def __init__(self, n_slots: int, weights: Mapping[int, float], trials: int,
                 seed: int, bonus: float = 1.0, always: Iterable[str] = SAREK_TYPES):
        self.n = n_slots
        self.weights = normalised_weights(weights)
        self.trials = trials
        self.bonus = bonus
        self.base = len(frozenset(always))
        rng = np.random.default_rng(seed)
        self.samples = {m: sample_indices(rng, n_slots, m, trials) for m in self.weights}
        # A separate stream, so the boards don't depend on whether tokens are conditional.
        dice = np.random.default_rng([seed, 1])
        self.rolls = {m: dice.random(idx.shape) for m, idx in self.samples.items()}

    def _types_per_board(self, deck_masks: CardMasks, m: int) -> np.ndarray:
        idx, rolls = self.samples[m], self.rolls[m]
        any_maybe = deck_masks.maybe.any()
        out = np.empty(len(idx), dtype=np.int64)
        for s in range(0, len(idx), BATCH):
            rows = idx[s:s + BATCH]
            chunk = deck_masks.sure[rows]                     # (b, m, words)
            if any_maybe:
                there = rolls[s:s + BATCH] < deck_masks.chance[rows]
                chunk |= deck_masks.maybe[rows] * there[..., None].astype(np.uint64)
            union = np.bitwise_or.reduce(chunk, axis=1)       # (b, words)
            out[s:s + BATCH] = popcount(union).sum(axis=1)
        return out + self.base

    def score(self, deck_masks: CardMasks) -> float:
        """Weighted average Sarek value of a deck of n_slots cards."""
        if len(deck_masks) != self.n:
            raise ValueError(f"deck has {len(deck_masks)} cards, scorer expects {self.n}")
        return float(sum(w * board_value(self._types_per_board(deck_masks, m), self.bonus).mean()
                         for m, w in self.weights.items()))

    def detailed(self, deck_masks: CardMasks) -> ScoreResult:
        boards = []
        for m, w in self.weights.items():
            types = self._types_per_board(deck_masks, m)
            boards.append(BoardStats(
                m=m, weight=w,
                mean_types=float(types.mean()),
                mean_value=float(board_value(types, self.bonus).mean()),
                p_at_least={t: float((types >= t).mean()) for t in THRESHOLDS},
            ))
        return ScoreResult(score=sum(b.weight * b.mean_value for b in boards), boards=boards)


def sarek_score(deck: Sequence[Card], weights: Mapping[int, float], trials: int = 20_000,
                seed: int = 0, bonus: float = 1.0) -> ScoreResult:
    """Monte Carlo estimate of Sarek's weighted payout for this deck.

    For each board size m: sample m whole cards, take the union of their types
    plus {Vulcan, Advisor}, and score floor(types/5) + bonus * [types >= 15].
    """
    index = TypeIndex(deck)
    scorer = SarekScorer(len(deck), weights, trials, seed, bonus)
    return scorer.detailed(index.masks(deck))
