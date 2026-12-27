"""Fetch card data from Scryfall's /cards/collection endpoint, with a local cache.

Cache format (cache/cards.json):
    {"cards":  {<normalised name>: <card record>},
     "tokens": {<scryfall id>: <token record>},
     "creature_types": [...]}             # Scryfall's catalog of creature types
A card record holds only what the optimizer needs (see `record_from_scryfall`).
Records are stored before any filtering or type rules are applied, so changing
those rules never needs a re-fetch. Names Scryfall can't find are not cached,
so you can fix a typo and run again.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

from model import front_type_line, parse_subtypes

API_URL = "https://api.scryfall.com/cards/collection"
CATALOG_URL = "https://api.scryfall.com/catalog/creature-types"
BATCH_SIZE = 75          # Scryfall's maximum identifiers per collection request
REQUEST_DELAY = 0.1      # seconds between requests (Scryfall asks for 50-100 ms)
SCHEMA = 3               # bump when record_from_scryfall gains fields; older records are refetched
HEADERS = {
    "User-Agent": "SarekCreatureOptimizer/1.0 (Commander deckbuilding script)",
    "Accept": "application/json",
    "Content-Type": "application/json",
}


def normalise(name: str) -> str:
    """Case- and whitespace-insensitive key for card names."""
    return " ".join(name.lower().split())


def record_from_scryfall(card: dict) -> dict:
    """Reduce a Scryfall card object to the fields the optimizer uses.

    Multi-face cards (transform, MDFC, adventure, ...) use card_faces[0] for
    the type line and oracle text, because only the front face matters for a
    creature cast from hand. Tokens the card makes come from all_parts.
    """
    faces = card.get("card_faces") or []
    front = faces[0] if faces else card
    type_line = front.get("type_line") or front_type_line(card.get("type_line", ""))
    oracle = front.get("oracle_text", card.get("oracle_text", "")) or ""
    cmc = card.get("cmc", front.get("cmc", 0.0))
    token_ids = [p["id"] for p in card.get("all_parts", [])
                 if p.get("component") == "token" and p.get("id")]
    return {
        "schema": SCHEMA,
        "name": card["name"],
        "cmc": float(cmc),
        "mana_cost": front.get("mana_cost", card.get("mana_cost", "")) or "",
        "type_line": type_line,
        "subtypes": parse_subtypes(type_line),
        "keywords": list(card.get("keywords", [])),
        "color_identity": list(card.get("color_identity", [])),
        "oracle_text": oracle,
        "token_ids": token_ids,
    }


def token_record(card: dict) -> dict:
    """What we keep about a token: enough to know its creature types."""
    return {"name": card.get("name", ""), "type_line": card.get("type_line", ""),
            "keywords": list(card.get("keywords", []))}


def _load_cache(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.setdefault("cards", {})
    data.setdefault("tokens", {})
    return data


def _save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")


def _request(session: requests.Session, method: str, url: str, **kw) -> dict:
    """One API request, retrying politely on HTTP 429."""
    for attempt in range(5):
        resp = session.request(method, url, headers=HEADERS, timeout=30, **kw)
        if resp.status_code == 429:
            time.sleep(1.0 * (attempt + 1))
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return resp.json()


def _collection(session: requests.Session, identifiers: list[dict]) -> list[dict]:
    """POST identifiers in batches of 75 and return all matched card objects."""
    out = []
    for start in range(0, len(identifiers), BATCH_SIZE):
        if start:
            time.sleep(REQUEST_DELAY)
        body = _request(session, "POST", API_URL, json={"identifiers": identifiers[start:start + BATCH_SIZE]})
        out += body.get("data", [])
    return out


def fetch_cards(
    names: list[str],
    cache_path: str | Path = "cache/cards.json",
    session: requests.Session | None = None,
    offline: bool = False,
) -> tuple[dict[str, dict], list[str]]:
    """Return ({requested name: record}, [names Scryfall couldn't find]).

    Only names missing from the cache are requested. Each returned record
    carries "tokens": the token records for the tokens it makes. With
    offline=True nothing is fetched and uncached names are reported as not found.
    """
    cache_path = Path(cache_path)
    cache = _load_cache(cache_path)
    cards, tokens = cache["cards"], cache["tokens"]

    def cached(name: str) -> bool:
        rec = cards.get(normalise(name))
        return rec is not None and rec.get("schema", 1) >= SCHEMA

    missing = [n for n in dict.fromkeys(names) if not cached(n)]
    not_found: list[str] = []
    changed = False

    if missing and offline:
        not_found.extend(missing)
        missing = []

    if missing:
        session = session or requests.Session()
        # The response drops unmatched names, so match by name rather than
        # position. A DFC can be requested by its front-face name.
        by_name: dict[str, dict] = {}
        for card in _collection(session, [{"name": n} for n in missing]):
            rec = record_from_scryfall(card)
            by_name[normalise(card["name"])] = rec
            for face in card.get("card_faces") or []:
                by_name.setdefault(normalise(face.get("name", "")), rec)
        for requested in missing:
            rec = by_name.get(normalise(requested))
            if rec is None:
                not_found.append(requested)
            else:
                cards[normalise(requested)] = rec
                cards[normalise(rec["name"])] = rec
        changed = True

    if not offline:
        # Tokens: all_parts gives ids; fetch the tokens themselves for their keywords.
        wanted = {tid for n in names if cached(n) for tid in cards[normalise(n)]["token_ids"]}
        new_ids = sorted(wanted - tokens.keys())
        if new_ids:
            session = session or requests.Session()
            time.sleep(REQUEST_DELAY)
            for tok in _collection(session, [{"id": i} for i in new_ids]):
                tokens[tok["id"]] = token_record(tok)
            changed = True

    if changed:
        _save_cache(cache_path, cache)

    found = {}
    for n in names:
        if cached(n):
            rec = dict(cards[normalise(n)])
            rec["tokens"] = [tokens[i] for i in rec["token_ids"] if i in tokens]
            found[n] = rec
    return found, not_found


def creature_type_catalog(cache_path: str | Path = "cache/cards.json",
                          session: requests.Session | None = None,
                          offline: bool = False) -> list[str] | None:
    """Scryfall's list of every creature type (cached). None if unavailable offline."""
    cache_path = Path(cache_path)
    cache = _load_cache(cache_path)
    if cache.get("creature_types"):
        return cache["creature_types"]
    if offline:
        return None
    session = session or requests.Session()
    cache["creature_types"] = _request(session, "GET", CATALOG_URL)["data"]
    _save_cache(cache_path, cache)
    return cache["creature_types"]
