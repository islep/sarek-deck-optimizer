"""Two-stage optimisation of Sarek's creature package.

Stage 1 - exact ILP (PuLP + CBC) maximising the weighted expected number of
distinct creature types (plus optional quality and fast-ramp terms).

    E[distinct types on an m-board] = sum_t P(type t present)
    P(t present | n_t copies) = 1 - C(N - n_t, m) / C(N, m)

The gain from the k-th card of a type is
    g_k = sum_m w_m * C(N - k, m - 1) / C(N, m)          (Pascal's rule)
which is non-increasing in k. So with continuous y_{t,k} in [0, 1] and
sum_k y_{t,k} <= n_t, the maximiser fills y_{t,1}, y_{t,2}, ... in order and
sum_k g_k y_{t,k} equals the true concave value exactly: the linearisation
is exact, and the ILP is globally optimal for the expected-types objective.

Types from conditional tokens count as a fraction of a card (0.5 at the default
chance). That is exact for a lone fractional card and otherwise a slight
overestimate, so with such cards the ILP is near-optimal rather than exact; the
values reported, and stage 2, use the true probabilities.

Stage 2 - simulated annealing on the Monte Carlo `sarek_score`, which sees
the 5/10/15/20 thresholds the expectation can't. Moves swap a deck card for
an outside card that can fill the same curve bucket, so the curve and forced cards stay
valid, and never take the deck below the minimum number of ramp creatures. ({X} spells can fill several buckets; the ILP assigns each deck card one.)
Common random numbers make every comparison noise-free.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from math import comb
from typing import Iterable, Mapping, Sequence

import numpy as np
import pulp

from model import SAREK_TYPES, Card
from scoring import (SarekScorer, ScoreResult, TypeIndex, expected_distinct,
                     normalised_weights)

Curve = Mapping[int, tuple[int | None, int | None]]


class InfeasibleError(RuntimeError):
    """No deck satisfies the slot count, curve, ramp, forced and banned constraints."""


# --------------------------------------------------------------------------
# PuLP compatibility: PuLP 2.x and 4.x have different variable/solve APIs.
# --------------------------------------------------------------------------

def _new_var(prob: pulp.LpProblem, name: str, low: float, up: float, cat: str):
    if hasattr(prob, "add_variable"):                 # PuLP >= 4
        return prob.add_variable(name, low, up, cat=cat)
    return pulp.LpVariable(name, low, up, cat=cat)    # PuLP 2.x


def _solve(prob: pulp.LpProblem, time_limit: float | None) -> str:
    """Solve with CBC at zero optimality gap; return 'optimal' or raise/describe."""
    cbc = getattr(pulp, "PULP_CBC_CMD", None) or pulp.COIN_CMD
    result = prob.solve(cbc(msg=False, gapRel=0.0, timeLimit=time_limit))
    if isinstance(result, int):                       # PuLP 2.x returns a status code
        return {1: "optimal", -1: "infeasible"}.get(result, f"status {result}")
    name = result.status.name                         # PuLP 4.x returns LpSolveStats
    if name in ("Optimal", "GapLimit") and result.has_solution:
        return "optimal"                              # GapLimit is reported even at gap 0
    if name == "Infeasible":
        return "infeasible"
    return name.lower() if not result.has_solution else f"{name.lower()} (feasible)"


# --------------------------------------------------------------------------
# Stage 1: ILP
# --------------------------------------------------------------------------

def marginal_gains(n: int, weights: Mapping[int, float]) -> list[float]:
    """g_k for k = 1..n: weighted value of the k-th deck card carrying a type.

    Board sizes larger than the deck are capped at n (whole deck in play),
    matching `expected_distinct`.
    """
    w = normalised_weights(weights)
    gains = []
    for k in range(1, n + 1):
        g = 0.0
        for m, wm in w.items():
            me = min(m, n)
            g += wm * comb(n - k, me - 1) / comb(n, me)
        gains.append(g)
    return gains


def card_bonus(card: Card, quality_weight: float, fast_ramp_bonus: float) -> float:
    """What a card is worth besides its types, in expected types: λ·quality + the fast-ramp bonus."""
    return quality_weight * card.quality + (fast_ramp_bonus if card.is_fast_ramp else 0.0)


def types_objective(deck: Sequence[Card], weights: Mapping[int, float],
                    quality_weight: float = 0.0, always: Iterable[str] = SAREK_TYPES,
                    fast_ramp_bonus: float = 0.0) -> float:
    """The ILP's objective evaluated directly: weighted E[distinct non-Sarek types] + Σ card_bonus."""
    always = tuple(always)
    w = normalised_weights(weights)
    exp_types = sum(wm * expected_distinct(deck, m, always) for m, wm in w.items()) - len(set(always))
    return exp_types + sum(card_bonus(c, quality_weight, fast_ramp_bonus) for c in deck)


@dataclass
class ILPResult:
    deck: list[int]          # indices into the candidate list
    objective: float         # ILP objective value (non-Sarek types + card bonuses)
    expected_types: float    # weighted E[distinct types] including Sarek's two
    status: str
    buckets: list[int]       # curve bucket each deck card fills, parallel to `deck`


def solve_ilp(cards: Sequence[Card], n: int, weights: Mapping[int, float],
              curve: Curve | None = None, forced: Iterable[int] = (),
              banned: Iterable[int] = (), quality_weight: float = 0.0,
              always: Iterable[str] = SAREK_TYPES,
              time_limit: float | None = None, min_ramp: int = 0,
              fast_ramp_bonus: float = 0.0) -> ILPResult:
    """Choose exactly n cards, at least min_ramp of them ramp, maximising weighted expected distinct types."""
    always = frozenset(always)
    gains = marginal_gains(n, weights)
    prob = pulp.LpProblem("sarek_types", pulp.LpMaximize)

    x = [_new_var(prob, f"x_{i}", 0, 1, "Binary") for i in range(len(cards))]

    # Which candidates carry each type. Sarek's types are already on the board,
    # so extra copies of Vulcan/Advisor are worth nothing and are left out.
    # Conditional token types count as a fraction of a holder.
    holders: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for i, card in enumerate(cards):
        for t in card.types - always:
            holders[t].append((i, 1.0))
        for t in card.maybe_types - always:
            holders[t].append((i, card.maybe_chance))

    objective = []
    for ti, (t, idxs) in enumerate(sorted(holders.items())):
        # y_{t,k} for k up to the most copies we could ever take; zero-gain k are skipped.
        ks = [k for k in range(1, min(n, len(idxs)) + 1) if gains[k - 1] > 0]
        ys = [_new_var(prob, f"y_{ti}_{k}", 0, 1, "Continuous") for k in ks]
        objective += [gains[k - 1] * y for k, y in zip(ks, ys)]
        if ys:
            prob += pulp.lpSum(ys) <= pulp.lpSum(p * x[i] for i, p in idxs), f"type_{ti}"
    if quality_weight or fast_ramp_bonus:
        objective += [card_bonus(c, quality_weight, fast_ramp_bonus) * x[i] for i, c in enumerate(cards)]
    prob += pulp.lpSum(objective)

    prob += pulp.lpSum(x) == n, "slots"
    # fills[i][b]: card i is in the deck and counted in bucket b. Only {X} spells have a choice.
    fills: list[dict] = []
    for i, c in enumerate(cards):
        if len(c.buckets) == 1:
            fills.append({c.bucket: x[i]})
        else:
            fills.append({b: _new_var(prob, f"z_{i}_{b}", 0, 1, "Binary") for b in c.buckets})
            prob += pulp.lpSum(fills[i].values()) == x[i], f"one_bucket_{i}"
    for bucket, (lo, hi) in (curve or {}).items():
        in_bucket = [f[bucket] for f in fills if bucket in f]
        if lo is not None:
            prob += pulp.lpSum(in_bucket) >= lo, f"curve_min_{bucket}"
        if hi is not None:
            prob += pulp.lpSum(in_bucket) <= hi, f"curve_max_{bucket}"
    if min_ramp > 0:
        prob += pulp.lpSum(x[i] for i, c in enumerate(cards) if c.is_ramp) >= min_ramp, "ramp_min"
    for i in forced:
        prob += x[i] == 1, f"forced_{i}"
    for i in banned:
        prob += x[i] == 0, f"banned_{i}"

    status = _solve(prob, time_limit)
    if status == "infeasible" or not status.startswith(("optimal", "timelimit")):
        raise InfeasibleError(f"ILP for N={n}: {status}")

    deck = [i for i, var in enumerate(x) if (var.value() or 0) > 0.5]
    chosen = [cards[i] for i in deck]
    return ILPResult(
        deck=deck,
        objective=types_objective(chosen, weights, quality_weight, always, fast_ramp_bonus),
        expected_types=types_objective(chosen, weights, 0.0, always) + len(always),
        status=status,
        buckets=[next(b for b, var in fills[i].items() if (var.value() or 0) > 0.5) for i in deck],
    )


# --------------------------------------------------------------------------
# Stage 2: simulated annealing on sarek_score
# --------------------------------------------------------------------------

@dataclass
class LocalSearchResult:
    deck: list[int]
    score: float           # CRN estimate of the objective (sarek_score + card bonuses)
    start_score: float
    accepted: int
    improvements: int


def local_search(cards: Sequence[Card], start: Sequence[int], weights: Mapping[int, float],
                 trials: int, seed: int, bonus: float = 1.0, iterations: int = 2000,
                 t_start: float = 0.02, t_end: float = 0.0005,
                 forced: Iterable[int] = (), banned: Iterable[int] = (),
                 quality_weight: float = 0.0,
                 buckets: Sequence[int] | None = None,
                 min_ramp: int = 0, fast_ramp_bonus: float = 0.0) -> LocalSearchResult:
    """Simulated annealing over same-bucket swaps, starting from `start`.

    `buckets` is the curve bucket each start card fills (default: its lowest).
    A swap keeps the position's bucket, so it also describes the returned deck.
    Swaps that would leave fewer than `min_ramp` ramp creatures are not tried.

    Card bonuses (quality, fast ramp) are divided by 5: the ILP measures value
    in types, Sarek pays one card per 5 types, so this keeps them on the same
    footing in both stages.
    """
    index = TypeIndex(cards)
    masks = index.masks(cards)
    extra = np.array([card_bonus(c, quality_weight, fast_ramp_bonus) / 5.0 for c in cards])
    scorer = SarekScorer(len(start), weights, trials, seed, bonus)   # fixed boards = CRN

    def value(deck: list[int]) -> float:
        return scorer.score(masks[deck]) + float(extra[deck].sum())

    rng = random.Random(seed)
    forced, banned = set(forced), set(banned)
    by_bucket: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(cards):
        if i not in banned:
            for b in c.buckets:
                by_bucket[b].append(i)

    deck = list(start)
    slot_bucket = list(buckets) if buckets is not None else [cards[i].bucket for i in deck]
    in_deck = set(deck)
    ramp_count = sum(cards[i].is_ramp for i in deck)
    swappable = [p for p, i in enumerate(deck) if i not in forced]
    cur = start_val = value(deck)
    best, best_deck = cur, list(deck)
    accepted = improvements = 0
    if not swappable or iterations <= 0:
        return LocalSearchResult(best_deck, best, start_val, 0, 0)

    for it in range(iterations):
        temp = t_start * (t_end / t_start) ** (it / max(1, iterations - 1))
        pos = rng.choice(swappable)
        out = deck[pos]
        need_ramp = cards[out].is_ramp and ramp_count <= min_ramp   # only ramp may replace it
        options = [j for j in by_bucket[slot_bucket[pos]]
                   if j not in in_deck
                   and (cards[j].is_ramp or not need_ramp)
                   and (cards[j].types != cards[out].types or cards[j].maybe_types != cards[out].maybe_types
                        or extra[j] != extra[out])]
        if not options:
            continue
        new = rng.choice(options)
        deck[pos] = new            # same position, so the CRN boards line up
        val = value(deck)
        delta = val - cur
        if delta >= 0 or rng.random() < math.exp(delta / temp):
            in_deck.discard(out)
            in_deck.add(new)
            ramp_count += cards[new].is_ramp - cards[out].is_ramp
            cur = val
            accepted += 1
            if cur > best + 1e-12:
                best, best_deck = cur, list(deck)
                improvements += 1
        else:
            deck[pos] = out
    return LocalSearchResult(best_deck, best, start_val, accepted, improvements)


# --------------------------------------------------------------------------
# Both stages for one N, with a large-sample re-check
# --------------------------------------------------------------------------

@dataclass
class SlotResult:
    n: int
    ilp: ILPResult
    ls: LocalSearchResult
    deck: list[int]               # the better of the ILP and local-search decks
    chosen_by: str                # "ilp" or "local search"
    final: ScoreResult            # large-sample sarek_score of `deck`
    final_ilp_score: float        # large-sample sarek_score of the ILP deck
    final_objective: float        # final.score + card bonuses
    buckets: list[int]            # curve bucket each card of `deck` fills, parallel to it


def optimise_slots(cards: Sequence[Card], n: int, cfg: Mapping, forced: Iterable[int] = (),
                   banned: Iterable[int] = ()) -> SlotResult:
    """Run the ILP then local search for N = n and re-check with fresh, larger samples."""
    forced, banned = list(forced), list(banned)
    weights, bonus, lam = cfg["board_weights"], cfg["bonus_weight"], cfg["quality_weight"]
    ls_cfg = cfg["local_search"]
    min_ramp = cfg.get("min_ramp_creatures") or 0
    fast_bonus = cfg.get("fast_ramp_bonus") or 0.0

    ilp = solve_ilp(cards, n, weights, cfg["curve"], forced, banned, lam,
                    time_limit=cfg.get("ilp_time_limit"), min_ramp=min_ramp, fast_ramp_bonus=fast_bonus)
    ls = local_search(cards, ilp.deck, weights, cfg["trials"], cfg["seed"] + n,
                      bonus, ls_cfg["iterations"], ls_cfg["t_start"], ls_cfg["t_end"],
                      forced, banned, lam, buckets=ilp.buckets, min_ramp=min_ramp,
                      fast_ramp_bonus=fast_bonus)

    # Re-check on fresh boards (different seed, many more trials) so the
    # annealer can't win by overfitting its fixed sample.
    index = TypeIndex(cards)
    masks = index.masks(cards)
    final_scorer = SarekScorer(n, weights, cfg["final_trials"], cfg["seed"] + 10_000 + n, bonus)

    def full(deck: list[int]) -> tuple[ScoreResult, float]:
        res = final_scorer.detailed(masks[deck])
        return res, res.score + sum(card_bonus(cards[i], lam, fast_bonus) for i in deck) / 5.0

    ilp_res, ilp_obj = full(ilp.deck)
    ls_res, ls_obj = full(ls.deck)
    if ls_obj > ilp_obj:
        deck, by, final, obj = ls.deck, "local search", ls_res, ls_obj
    else:
        deck, by, final, obj = ilp.deck, "ilp", ilp_res, ilp_obj
    return SlotResult(n, ilp, ls, deck, by, final, ilp_res.score, obj, ilp.buckets)
