"""Scryfall fetching (with a fake HTTP session) and candidates.txt parsing."""

import json

import pytest

import fetch
from main import build_pool, format_moxfield, parse_candidates, parse_slots
from model import Card
from scoring import expected_distinct


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    """Answers collection requests from a tiny in-memory card database."""

    DB = {
        "llanowar elves": {"name": "Llanowar Elves", "cmc": 1.0, "type_line": "Creature — Elf Druid",
                           "keywords": [], "color_identity": ["G"]},
        "delver of secrets": {
            "name": "Delver of Secrets // Insectile Aberration", "cmc": 1.0,
            "type_line": "Creature — Human Wizard // Creature — Human Insect",
            "keywords": ["Transform"], "color_identity": ["U"],
            "card_faces": [{"name": "Delver of Secrets", "type_line": "Creature — Human Wizard"},
                           {"name": "Insectile Aberration", "type_line": "Creature — Human Insect"}]},
        "whirler rogue": {
            "name": "Whirler Rogue", "cmc": 4.0, "type_line": "Creature — Human Rogue Artificer",
            "keywords": [], "color_identity": ["U"], "oracle_text": "create two Thopter tokens",
            "all_parts": [
                {"component": "combo_piece", "id": "self-id", "name": "Whirler Rogue"},
                {"component": "token", "id": "thopter-id", "name": "Thopter",
                 "type_line": "Token Artifact Creature — Thopter"}]},
    }
    TOKENS = {"thopter-id": {"id": "thopter-id", "name": "Thopter",
                             "type_line": "Token Artifact Creature — Thopter", "keywords": ["Flying"]}}

    def __init__(self):
        self.requests = []

    def request(self, method, url, json=None, headers=None, timeout=None):
        assert "User-Agent" in headers and headers["Accept"] == "application/json"
        if url == fetch.CATALOG_URL:
            self.requests.append("catalog")
            return FakeResponse({"data": ["Elf", "Druid", "Time Lord"]})
        ids = json["identifiers"]
        assert len(ids) <= fetch.BATCH_SIZE
        if "id" in ids[0]:
            self.requests.append(["id:" + i["id"] for i in ids])
            return FakeResponse({"data": [self.TOKENS[i["id"]] for i in ids if i["id"] in self.TOKENS]})
        names = [i["name"] for i in ids]
        self.requests.append(names)
        data = [self.DB[n.lower()] for n in names if n.lower() in self.DB]
        missing = [{"name": n} for n in names if n.lower() not in self.DB]
        return FakeResponse({"data": data, "not_found": missing})


def test_fetch_caches_and_reports_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "REQUEST_DELAY", 0)
    cache = tmp_path / "cards.json"
    session = FakeSession()
    found, missing = fetch.fetch_cards(["Llanowar Elves", "Delver of Secrets", "Not A Card"], cache, session)
    assert missing == ["Not A Card"]
    assert found["Delver of Secrets"]["subtypes"] == ["Human", "Wizard"]
    assert found["Llanowar Elves"]["subtypes"] == ["Elf", "Druid"]
    assert json.loads(cache.read_text())["cards"]

    # Second call: only the uncached name is requested again.
    session2 = FakeSession()
    fetch.fetch_cards(["Llanowar Elves", "Delver of Secrets", "Not A Card"], cache, session2)
    assert session2.requests == [["Not A Card"]]


def test_fetch_batches_of_75(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "REQUEST_DELAY", 0)
    session = FakeSession()
    names = [f"Card {i}" for i in range(160)]
    _, missing = fetch.fetch_cards(names, tmp_path / "c.json", session)
    assert [len(r) for r in session.requests] == [75, 75, 10]
    assert len(missing) == 160


def test_parse_candidates():
    text = """# comment
!Birds of Paradise
Llanowar Elves | 1.5
-Tarmogoyf
Tarmogoyf
Wood Elves   # trailing comment
"""
    c = parse_candidates(text)
    assert c.names == ["Birds of Paradise", "Llanowar Elves", "Wood Elves"]
    assert c.forced == {"birds of paradise"}
    assert c.banned == {"tarmogoyf"}
    assert c.quality["llanowar elves"] == 1.5


def test_parse_slots():
    assert parse_slots(30) == [30]
    assert parse_slots("25-27") == [25, 26, 27]
    assert parse_slots({"min": 26, "max": 30, "step": 2}) == [26, 28, 30]
    assert parse_slots([28, 32]) == [28, 32]


def test_fetch_tokens_by_id_and_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "REQUEST_DELAY", 0)
    cache = tmp_path / "cards.json"
    session = FakeSession()
    found, _ = fetch.fetch_cards(["Whirler Rogue"], cache, session)
    assert session.requests == [["Whirler Rogue"], ["id:thopter-id"]]
    assert found["Whirler Rogue"]["tokens"][0]["type_line"] == "Token Artifact Creature — Thopter"

    session2 = FakeSession()
    found2, _ = fetch.fetch_cards(["Whirler Rogue"], cache, session2)
    assert session2.requests == []                     # card and token both cached
    assert found2["Whirler Rogue"]["tokens"] == found["Whirler Rogue"]["tokens"]


def test_old_schema_records_are_refetched(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "REQUEST_DELAY", 0)
    cache = tmp_path / "cards.json"
    cache.write_text(json.dumps({"cards": {"llanowar elves": {"name": "Llanowar Elves", "subtypes": []}}}))
    session = FakeSession()
    found, _ = fetch.fetch_cards(["Llanowar Elves"], cache, session)
    assert session.requests == [["Llanowar Elves"]]
    assert found["Llanowar Elves"]["subtypes"] == ["Elf", "Druid"]


def test_catalog_cached(tmp_path):
    cache = tmp_path / "cards.json"
    session = FakeSession()
    assert fetch.creature_type_catalog(cache, session) == ["Elf", "Druid", "Time Lord"]
    assert fetch.creature_type_catalog(cache, FakeSession(), offline=True) == ["Elf", "Druid", "Time Lord"]
    assert session.requests == ["catalog"]


def test_parse_candidates_type_settings():
    text = """Tajuru Paragon | +Rogue Wizard
!Hornet Queen | 2 | tokens none
Odd Card | =Elf Cleric | q=0.5
Doctor Card | +Time Lord, Human
Nothing Card | =
"""
    c = parse_candidates(text)
    assert c.add_types["tajuru paragon"] == ["Rogue", "Wizard"]
    assert c.token_override["hornet queen"] == [] and c.quality["hornet queen"] == 2.0
    assert c.forced == {"hornet queen"}
    assert c.own_override["odd card"] == ["Elf", "Cleric"] and c.quality["odd card"] == 0.5
    assert c.add_types["doctor card"] == ["Time Lord", "Human"]
    assert c.own_override["nothing card"] == []


def test_build_pool_applies_overrides_over_detection():
    records = {
        "Hornet Queen": {"name": "Hornet Queen", "cmc": 7.0, "type_line": "Creature — Insect",
                         "subtypes": ["Insect"], "keywords": [], "color_identity": ["G"],
                         "oracle_text": "", "tokens": [{"type_line": "Token Creature — Insect", "keywords": []}]},
        "Whirler Rogue": {"name": "Whirler Rogue", "cmc": 4.0, "type_line": "Creature — Human Rogue Artificer",
                          "subtypes": ["Human", "Rogue", "Artificer"], "keywords": [], "color_identity": ["U"],
                          "oracle_text": "When this creature enters, create two 1/1 colorless Thopter artifact "
                                         "creature tokens with flying.",
                          "tokens": [{"type_line": "Token Artifact Creature — Thopter",
                                                         "keywords": ["Flying"]}]},
    }
    cands = parse_candidates("Hornet Queen | tokens Bee\nWhirler Rogue | tokens none | +Pilot\n")
    pool = {c.name: c for c in build_pool(cands, records, lambda m: None)}
    assert pool["Hornet Queen"].types == {"Insect", "Bee"}
    assert pool["Whirler Rogue"].types == {"Human", "Rogue", "Artificer", "Pilot"}
    auto = {c.name: c for c in build_pool(parse_candidates("Whirler Rogue\n"), records, lambda m: None)}
    assert auto["Whirler Rogue"].types == {"Human", "Rogue", "Artificer", "Thopter"}


def test_moxfield_list_is_one_quantity_and_name_per_line():
    deck = [Card("Thrummingbird", 2, ("Bird",)), Card("Aven Eternal", 3, ("Zombie",))]
    assert format_moxfield(deck) == "1 Aven Eternal\n1 Thrummingbird"


def test_steals_setting():
    text = "Sower of Temptation | steals\nAgent | 1.5 | Steals 2\nPlain\n"
    cands = parse_candidates(text)
    assert cands.steals == {"sower of temptation": 1, "agent": 2} and cands.quality["agent"] == 1.5
    for bad in ("steals x", "steals -1", "stealsy"):
        with pytest.raises(ValueError, match="line 1"):
            parse_candidates(f"Sower | {bad}")
    rec = {"name": "Sower of Temptation", "cmc": 4.0, "type_line": "Creature — Faerie Wizard",
           "subtypes": ["Faerie", "Wizard"], "color_identity": ["U"]}
    [card] = build_pool(cands, {"Sower of Temptation": rec}, lambda m: None)
    assert card.steals == 1 and len(card.types) == 3
    assert expected_distinct([card], 1) == pytest.approx(3)


def test_maybe_setting():
    c = parse_candidates("Fanatic | maybe Zombie\nOther | tokens Cat | maybe Time Lord, Ooze\n")
    assert c.maybe_override == {"fanatic": ["Zombie"], "other": ["Time Lord", "Ooze"]}
    assert c.token_override == {"other": ["Cat"]}
