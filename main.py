"""Command-line entry point: fetch cards, optimise, print and save the result.

    python main.py                      # uses config.yaml and candidates.txt
    python main.py --slots 30           # override the slot count / sweep
    python main.py --offline            # use only cached Scryfall data
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from fetch import creature_type_catalog, fetch_cards, normalise
from model import (ALLOWED_COLORS, COMMANDER_NAME, FAST_RAMP_TYPES, SAREK_TYPES, Card, card_from_record,
                   every_type_status, is_creature_type_line)
from optimize import InfeasibleError, SlotResult, optimise_slots
from scoring import THRESHOLDS, type_counts

DEFAULTS = {
    "slots": 30,
    "curve": {},
    "min_ramp_creatures": 0,
    "fast_ramp_bonus": 0.0,
    "board_weights": {2: 1, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1},
    "trials": 4000,
    "final_trials": 100_000,
    "bonus_weight": 1.0,
    "quality_weight": 0.0,
    "seed": 1,
    "local_search": {"iterations": 2000, "t_start": 0.02, "t_end": 0.0005},
    "ilp_time_limit": None,
    "x_spells": {"min_x": 2},
    "auto_types": {"also_types": True, "token_types": True, "conditional_token_chance": 0.5},
    "cache": "cache/cards.json",
    "output": "output/deck.txt",
    "moxfield_output": "output/moxfield.txt",
}


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def parse_slots(spec) -> list[int]:
    """30 -> [30]; "25-35" -> 25..35; {min, max, step} -> range; [28, 30] -> as given."""
    if isinstance(spec, int):
        return [spec]
    if isinstance(spec, list):
        return [int(s) for s in spec]
    if isinstance(spec, dict):
        return list(range(int(spec["min"]), int(spec["max"]) + 1, int(spec.get("step", 1))))
    text = str(spec).replace("\u2013", "-").strip()
    if "-" in text:
        lo, hi = (int(p) for p in text.split("-", 1))
        return list(range(lo, hi + 1))
    return [int(text)]


def load_config(path: Path) -> dict:
    cfg = {**DEFAULTS, **(yaml.safe_load(path.read_text()) or {})}
    cfg["local_search"] = {**DEFAULTS["local_search"], **(cfg.get("local_search") or {})}
    cfg["auto_types"] = {**DEFAULTS["auto_types"], **(cfg.get("auto_types") or {})}
    if not 0 <= cfg["auto_types"]["conditional_token_chance"] <= 1:
        raise ValueError("auto_types.conditional_token_chance must be between 0 and 1")
    cfg["x_spells"] = {**DEFAULTS["x_spells"], **(cfg.get("x_spells") or {})}
    cfg["board_weights"] = {int(m): float(w) for m, w in cfg["board_weights"].items()}
    curve = {}
    for bucket, limits in (cfg.get("curve") or {}).items():
        lo, hi = (limits + [None, None])[:2] if isinstance(limits, list) else (limits.get("min"), limits.get("max"))
        curve[int(bucket)] = (lo, hi)
    cfg["curve"] = curve
    return cfg


@dataclass
class CandidateList:
    names: list[str] = field(default_factory=list)      # everything not banned, in order
    forced: set[str] = field(default_factory=set)       # normalised names
    banned: set[str] = field(default_factory=set)       # normalised names
    quality: dict[str, float] = field(default_factory=dict)
    add_types: dict[str, list[str]] = field(default_factory=dict)       # "| +Type ..."
    own_override: dict[str, list[str]] = field(default_factory=dict)    # "| =Type ..."
    token_override: dict[str, list[str]] = field(default_factory=dict)  # "| tokens ..."
    maybe_override: dict[str, list[str]] = field(default_factory=dict)  # "| maybe ..."
    steals: dict[str, int] = field(default_factory=dict)                # "| steals" / "| steals 2"


def _type_list(text: str) -> list[str]:
    """'Rogue Wizard' or 'Time Lord, Human' -> list of types ('none' -> [])."""
    text = text.strip()
    if text.lower() in ("", "none"):
        return []
    parts = text.split(",") if "," in text else text.split()
    return [p.strip() for p in parts if p.strip()]


def parse_candidates(text: str) -> CandidateList:
    """One card per line. `!Name` forces, `-Name` bans, `# ...` is a comment.

    Optional `|`-separated settings after the name:
        | 1.5  or  | q=1.5     quality score (default 1.0)
        | +Rogue Wizard        extra types the card has (added to printed ones)
        | =Elf Cleric          the card's own types, exactly (replaces printed + detected)
        | tokens Insect        creature types of its tokens (replaces detected; 'none' = no tokens)
        | maybe Zombie         types of tokens it only sometimes makes (counted by chance)
                               "tokens" or "maybe" replaces everything detected
        | steals  or | steals 2   takes a creature assumed to add 1 (or 2) unknown new types
    Use commas between types when one has a space: | +Time Lord, Human
    """
    out = CandidateList()
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        flag = line[0] if line[0] in "!-" else ""
        line = line[1:].strip() if flag else line
        name, *settings = (p.strip() for p in line.split("|"))
        key = normalise(name)
        if flag == "-":
            out.banned.add(key)
            continue
        if flag == "!":
            out.forced.add(key)
        if key not in {normalise(n) for n in out.names}:
            out.names.append(name)
        out.quality[key] = 1.0
        for s in settings:
            if s.startswith("+"):
                out.add_types[key] = out.add_types.get(key, []) + _type_list(s[1:])
            elif s.startswith("="):
                out.own_override[key] = _type_list(s[1:])
            elif s.lower().startswith("tokens"):
                out.token_override[key] = _type_list(s[6:])
            elif s.lower().split()[:1] == ["maybe"]:
                out.maybe_override[key] = _type_list(s[5:])
            elif s.lower().split()[:1] == ["steals"]:
                count = s[6:].strip() or "1"
                if not count.isdecimal():
                    raise ValueError(f"candidates.txt line {lineno}: can't read setting '{s}'")
                out.steals[key] = int(count)
            else:
                try:
                    out.quality[key] = float(s[2:] if s.lower().startswith("q=") else s)
                except ValueError:
                    raise ValueError(f"candidates.txt line {lineno}: can't read setting '{s}'") from None
    # A ban wins over a plain or forced listing anywhere in the file.
    out.names = [n for n in out.names if normalise(n) not in out.banned]
    out.forced -= out.banned
    return out


def build_pool(cands: CandidateList, records: dict[str, dict], warn,
               known_types: list[str] | None = None, auto_also: bool = True,
               auto_tokens: bool = True, min_x: int | None = None,
               maybe_chance: float = 0.5) -> list[Card]:
    """Turn fetched records into Cards, dropping what can't go in the deck."""
    pool, seen = [], set()
    for name in cands.names:
        rec = records.get(name)
        if rec is None:
            continue
        if normalise(rec["name"]) in seen:
            continue
        seen.add(normalise(rec["name"]))
        if normalise(rec["name"]) == normalise(COMMANDER_NAME):
            warn(f"{rec['name']} is the commander, not a creature slot; removed from candidates.")
            continue
        if not is_creature_type_line(rec["type_line"]):
            warn(f"{rec['name']} is not a creature ({rec['type_line']}); dropped.")
            continue
        if not set(rec["color_identity"]) <= ALLOWED_COLORS:
            warn(f"{rec['name']} has colour identity {''.join(rec['color_identity'])}, outside G/W/U; dropped.")
            continue
        key = normalise(name)
        card = card_from_record(
            rec, cands.quality.get(key, 1.0), known_types=known_types,
            auto_also=auto_also, auto_tokens=auto_tokens,
            add_types=cands.add_types.get(key, ()),
            own_override=cands.own_override.get(key),
            token_override=cands.token_override.get(key),
            maybe_override=cands.maybe_override.get(key), maybe_chance=maybe_chance, min_x=min_x,
            steals=cands.steals.get(key, 0))
        if card.own_contributes_nothing:
            why = "is Borg" if card.is_borg else "is a changeling (every type, Borg included)"
            made = list(card.token_types) + sorted(card.maybe_types)
            extra = f"; only its tokens count ({' '.join(made)})" if made else ""
            if card.steals:
                extra += f"; the creature it steals still counts (+{card.steals} unknown)"
            warn(f"{card.name} {why}: it contributes no creature types to Sarek{extra}.")
        elif every_type_status(rec.get("oracle_text", "")) == "conditional":
            warn(f"{card.name} is every creature type (so Borg) only while a condition holds; "
                 f"scored with its printed types. Add '| =' to count it as contributing nothing.")
        pool.append(card)
    return pool


def describe_types(card: Card) -> str:
    """'Elf +Cleric Rogue  tokens: Insect' style summary of where a card's types come from."""
    if card.own_override is not None:
        own = "=" + (" ".join(card.own_override) or "(none)")
    else:
        own = " ".join(card.subtypes)
        added = [t for t in card.extra_types if t not in card.subtypes]
        if added:
            own += "  +" + " ".join(added)
    if card.own_contributes_nothing:
        own += "  [Borg/changeling: counts nothing]"
    if card.token_types:
        own += "  tokens: " + " ".join(card.token_types)
    if card.maybe_types:
        own += f"  maybe ({card.maybe_chance:.0%}): " + " ".join(sorted(card.maybe_types))
    if card.steals:
        own += f"  steals: +{card.steals} unknown"
    return own


def report_extra_types(cards: list[Card], cands: CandidateList) -> list[str]:
    """Lines listing every card whose counted types differ from its printed subtypes."""
    lines = []
    for c in cards:
        key = normalise(c.name)
        manual = [label for label, d in (("+", cands.add_types), ("=", cands.own_override),
                                         ("tokens", cands.token_override),
                                         ("maybe", cands.maybe_override), ("steals", cands.steals)) if key in d]
        if c.extra_types or c.token_types or c.maybe_types or c.own_override is not None or manual:
            src = f"   (manual: {', '.join(manual)})" if manual else ""
            lines.append(f"  {c.name}: {describe_types(c)}{src}")
    return lines


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

def bucket_label(b: int) -> str:
    return {1: "0-1", 6: "6+"}.get(b, str(b))


def format_result(res: SlotResult, cards: list[Card], cfg: dict, sweep: list[tuple] | None) -> str:
    placed = sorted(((cards[i], b) for i, b in zip(res.deck, res.buckets)), key=lambda p: (p[0].cmc, p[0].name))
    deck = [c for c, _ in placed]
    lines = [f"Sarek, Federation Ambassador - creature package (N = {res.n})",
             "Commander types always on board: " + ", ".join(sorted(SAREK_TYPES)), ""]

    by_bucket: dict[int, list[Card]] = {}
    for c, b in placed:
        by_bucket.setdefault(b, []).append(c)
    width = max(len(c.name) for c in deck) + 2
    for b in range(1, 7):
        group = by_bucket.get(b, [])
        lines.append(f"Mana value {bucket_label(b)}  ({len(group)})")
        for c in group:
            q = f"  q={c.quality:g}" if c.quality != 1.0 else ""
            x = f"  [X spell: fits mana value {c.flex_from:g}+]" if c.flex_from is not None else ""
            mv = "X" if x else f"{c.cmc:g}"
            lines.append(f"  {c.name:<{width}} {mv:>3}  {describe_types(c)}{q}{x}")
        lines.append("")

    counts = Counter(res.buckets)
    curve_parts = []
    for b in range(1, 7):
        lo, hi = cfg["curve"].get(b, (None, None))
        lim = f" [{'' if lo is None else lo}..{'' if hi is None else hi}]" if (lo, hi) != (None, None) else ""
        curve_parts.append(f"{bucket_label(b)}: {counts.get(b, 0)}{lim}")
    lines.append("Curve:  " + "   ".join(curve_parts))
    ramp = [c.name for c in deck if c.is_ramp]
    lines.append(f"Ramp creatures: {len(ramp)} [min {cfg.get('min_ramp_creatures') or 0}]"
                 + (f"  ({'; '.join(ramp)})" if ramp else ""))
    fast = [c.name for c in deck if c.is_fast_ramp]
    lines.append(f"  with {FAST_RAMP_TYPES}+ types for a turn-3 Sarek draw: {len(fast)}"
                 + (f"  ({'; '.join(fast)})" if fast else ""))
    lines.append("")

    tc = type_counts(deck)
    lines.append(f"Creature types in deck ({len(tc)} distinct, plus Sarek's):")
    ordered = sorted(tc.items(), key=lambda kv: (-kv[1], kv[0]))
    for s in range(0, len(ordered), 6):
        lines.append("  " + "   ".join(f"{t} {n:g}" for t, n in ordered[s:s + 6]))
    lines.append("")

    lines.append(f"ILP objective (weighted E[non-Sarek types] + quality and ramp bonuses): {res.ilp.objective:.4f}")
    lines.append(f"Weighted E[distinct types] incl. Sarek (ILP deck): {res.ilp.expected_types:.4f}")
    lines.append(f"Local search: {res.ls.accepted} accepted moves, {res.ls.improvements} improvements, "
                 f"CRN score {res.ls.start_score:.4f} -> {res.ls.score:.4f}")
    lines.append(f"Final sarek_score ({cfg['final_trials']:,} fresh trials): {res.final.score:.4f}"
                 f"   [chosen: {res.chosen_by}; ILP deck scored {res.final_ilp_score:.4f}]")
    lines.append("")
    header = f"  {'m':>2}  {'weight':>6}  {'E[types]':>8}  " + "  ".join(f"{'P>=' + str(t):>6}" for t in THRESHOLDS) + "  E[value]"
    lines.append(header)
    for b in res.final.boards:
        probs = "  ".join(f"{b.p_at_least[t]:>6.3f}" for t in THRESHOLDS)
        lines.append(f"  {b.m:>2}  {b.weight:>6.3f}  {b.mean_types:>8.2f}  {probs}  {b.mean_value:>8.3f}")

    if sweep and len(sweep) > 1:
        lines += ["", "Slot sweep (final sarek_score per N):"]
        for n, score, by in sweep:
            mark = "  <- best" if n == res.n else ""
            lines.append(f"  N={n:>3}  {score:.4f}  ({by}){mark}")
    return "\n".join(lines)


def format_moxfield(deck: list[Card]) -> str:
    """One "1 Card Name" line per card, ready to paste into Moxfield's importer."""
    return "\n".join(f"1 {c.name}" for c in sorted(deck, key=lambda c: c.name))


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Optimise creature types for Sarek, Federation Ambassador.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--candidates", default="candidates.txt")
    ap.add_argument("--slots", help="override slots, e.g. 30 or 25-35")
    ap.add_argument("--offline", action="store_true", help="don't contact Scryfall; use the cache only")
    args = ap.parse_args(argv)

    cfg = load_config(Path(args.config))
    if args.slots:
        cfg["slots"] = args.slots
    slots = parse_slots(cfg["slots"])

    def warn(msg: str) -> None:
        print(f"warning: {msg}", file=sys.stderr)

    cands = parse_candidates(Path(args.candidates).read_text(encoding="utf-8"))
    records, not_found = fetch_cards(cands.names, cfg["cache"], offline=args.offline)
    for name in not_found:
        warn(f"Scryfall could not find '{name}'.")
    auto = cfg["auto_types"]
    known_types = None
    if auto["also_types"]:
        try:
            known_types = creature_type_catalog(cfg["cache"], offline=args.offline)
        except Exception as exc:  # network trouble: fall back to capitalised-word parsing
            warn(f"couldn't fetch Scryfall's creature-type list ({exc}); using a looser parser.")
    cards = build_pool(cands, records, warn, known_types, auto["also_types"], auto["token_types"],
                       cfg["x_spells"]["min_x"], auto["conditional_token_chance"])
    extra_lines = report_extra_types(cards, cands)
    if extra_lines:
        print('Types beyond the printed subtypes ("maybe" = tokens it only makes under some condition):')
        print("\n".join(extra_lines))

    # Map forced names (as written, or the card's full Scryfall name) to pool indices.
    key_to_idx = {}
    for i, c in enumerate(cards):
        key_to_idx[normalise(c.name)] = i
        key_to_idx[normalise(c.name.split("//")[0])] = i
    for name in cands.names:
        rec = records.get(name)
        if rec and normalise(rec["name"]) in key_to_idx:
            key_to_idx.setdefault(normalise(name), key_to_idx[normalise(rec["name"])])
    forced = []
    for key in sorted(cands.forced):
        if key in key_to_idx:
            forced.append(key_to_idx[key])
        else:
            warn(f"forced card '{key}' is not in the usable pool; ignoring.")
    print(f"{len(cards)} usable candidate creatures, {len(forced)} forced, {len(cands.banned)} banned.")
    ramp_pool = [c.name for c in cards if c.is_ramp]
    print(f"{len(ramp_pool)} ramp candidates: {'; '.join(ramp_pool) or '(none)'}")
    min_ramp = cfg["min_ramp_creatures"] or 0
    if min_ramp > len(ramp_pool):
        print(f"No feasible deck: min_ramp_creatures is {min_ramp}, but only {len(ramp_pool)} "
              f"usable candidates are ramp creatures.", file=sys.stderr)
        return 1

    results: list[SlotResult] = []
    for n in slots:
        if n > len(cards):
            warn(f"N={n} exceeds the {len(cards)} usable candidates; skipped.")
            continue
        t0 = time.perf_counter()
        try:
            res = optimise_slots(cards, n, cfg, forced)
        except InfeasibleError as exc:
            warn(f"{exc} (check curve limits, min_ramp_creatures, forced cards and pool size).")
            continue
        results.append(res)
        print(f"  N={n:>3}: ILP E[types]={res.ilp.expected_types:.3f}  "
              f"final score={res.final.score:.4f} ({res.chosen_by})  [{time.perf_counter() - t0:.1f}s]")

    if not results:
        print("No feasible deck found.", file=sys.stderr)
        return 1
    best = max(results, key=lambda r: r.final_objective)
    sweep = [(r.n, r.final.score, r.chosen_by) for r in results]
    text = format_result(best, cards, cfg, sweep)
    print()
    print(text)
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\nSaved to {out}")
    if cfg["moxfield_output"]:
        mox = Path(cfg["moxfield_output"])
        mox.parent.mkdir(parents=True, exist_ok=True)
        mox.write_text(format_moxfield([cards[i] for i in best.deck]) + "\n", encoding="utf-8")
        print(f"Moxfield list saved to {mox}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
