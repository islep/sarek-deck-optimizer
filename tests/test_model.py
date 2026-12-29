"""Type-line parsing, Scryfall record extraction and Borg/changeling rules."""

from fetch import record_from_scryfall
from model import (Card, card_from_record, every_type_status, is_creature_type_line, mana_bucket,
                   parse_also_types, parse_subtypes, puts_land_from_hand, split_tokens, taps_for_mana,
                   token_creature_types)


def test_several_subtypes():
    assert parse_subtypes("Legendary Creature — Elf Druid Warrior") == ["Elf", "Druid", "Warrior"]
    assert parse_subtypes("Artifact Creature — Phyrexian Wurm") == ["Phyrexian", "Wurm"]
    assert parse_subtypes("Creature — Jellyfish Hydra Beast") == ["Jellyfish", "Hydra", "Beast"]


def test_no_subtypes():
    assert parse_subtypes("Artifact Creature") == []


def test_double_faced_type_line_uses_front():
    assert parse_subtypes("Creature — Human Wizard // Creature — Human Insect") == ["Human", "Wizard"]
    assert is_creature_type_line("Creature — Human Wizard // Creature — Human Insect")


def test_land_subtypes_dropped():
    # Dryad Arbor: Forest is a land type, not a creature type.
    assert parse_subtypes("Land Creature — Forest Dryad") == ["Dryad"]


def test_is_creature():
    assert is_creature_type_line("Artifact Creature — Golem")
    assert is_creature_type_line("Legendary Enchantment Creature — God")
    assert not is_creature_type_line("Kindred Instant — Elf")
    assert not is_creature_type_line("Artifact — Vehicle")
    assert not is_creature_type_line("Instant")


def test_record_from_transform_card_uses_card_faces_0():
    delver = {
        "name": "Delver of Secrets // Insectile Aberration",
        "cmc": 1.0,
        "type_line": "Creature — Human Wizard // Creature — Human Insect",
        "keywords": ["Transform"],
        "color_identity": ["U"],
        "card_faces": [
            {"name": "Delver of Secrets", "type_line": "Creature — Human Wizard", "oracle_text": "..."},
            {"name": "Insectile Aberration", "type_line": "Creature — Human Insect", "oracle_text": "Flying"},
        ],
    }
    rec = record_from_scryfall(delver)
    assert rec["subtypes"] == ["Human", "Wizard"]
    assert rec["type_line"] == "Creature — Human Wizard"
    assert rec["cmc"] == 1.0
    assert card_from_record(rec).types == {"Human", "Wizard"}


def test_record_from_adventure_card():
    giant = {
        "name": "Bonecrusher Giant // Stomp", "cmc": 3.0,
        "type_line": "Creature — Giant // Instant — Adventure",
        "color_identity": ["R"], "keywords": [],
        "card_faces": [{"name": "Bonecrusher Giant", "type_line": "Creature — Giant"},
                       {"name": "Stomp", "type_line": "Instant — Adventure"}],
    }
    assert record_from_scryfall(giant)["subtypes"] == ["Giant"]


def test_every_creature_type_text_is_detected():
    mistform = {"name": "Mistform Ultimus", "cmc": 4.0, "type_line": "Legendary Creature — Illusion",
                "color_identity": ["U"], "keywords": [],
                "oracle_text": "Mistform Ultimus is every creature type (even if this card isn't on the battlefield)."}
    card = card_from_record(record_from_scryfall(mistform))
    assert card.is_changeling and card.types == frozenset()


def test_borg_contributes_nothing():
    drone = Card("Borg Drone", 3, ("Borg", "Drone"), type_line="Creature — Borg Drone")
    assert drone.is_borg and drone.types == frozenset()


def test_borg_in_type_line_only():
    card = Card("Assimilated Thing", 3, ("Human",), type_line="Creature — Human Borg")
    assert card.types == frozenset()


def test_changeling_contributes_nothing():
    realmwalker = Card("Realmwalker", 3, ("Shapeshifter",), keywords=("Changeling",))
    assert realmwalker.is_changeling and realmwalker.types == frozenset()


def test_ordinary_card_types():
    assert Card("Llanowar Elves", 1, ("Elf", "Druid")).types == {"Elf", "Druid"}


def test_mana_buckets():
    assert [mana_bucket(x) for x in (0, 1, 2, 5, 6, 7, 12)] == [1, 1, 2, 5, 6, 6, 6]


CATALOG = ["Elf", "Cleric", "Rogue", "Warrior", "Wizard", "Human", "Time Lord", "Cat"]
PARAGON = ("Tajuru Paragon is also a Cleric, Rogue, Warrior, and Wizard.\nKicker {3}\n"
           "When this creature enters, if it was kicked, reveal the top six cards of your library. "
           "You may put a card that shares a creature type with it from among them into your hand.")


def test_also_types_tajuru_paragon():
    assert parse_also_types("Tajuru Paragon", PARAGON, CATALOG) == ["Cleric", "Rogue", "Warrior", "Wizard"]
    assert parse_also_types("Tajuru Paragon", PARAGON) == ["Cleric", "Rogue", "Warrior", "Wizard"]  # no catalog


def test_also_types_this_creature_and_legendary_short_name():
    assert parse_also_types("Some Card", "This creature is also a Cat.", CATALOG) == ["Cat"]
    assert parse_also_types("Grand Elf, the Wise", "Grand Elf is also a Wizard.", CATALOG) == ["Wizard"]


def test_also_types_multiword_and_trailing_clause():
    assert parse_also_types("X", "X is also a Time Lord and a Human.", CATALOG) == ["Time Lord", "Human"]
    # Stop at the first non-type word: the Wizard in the condition is not granted.
    assert parse_also_types("X", "X is also a Cleric as long as you control a Wizard.", CATALOG) == ["Cleric"]


def test_also_types_ignores_other_subjects():
    assert parse_also_types("X", "Creatures you control are also Elves.", CATALOG) == []
    assert parse_also_types("X", "Target creature is also a Cat until end of turn.", CATALOG) == []


def test_every_type_status():
    assert every_type_status("Mistform Ultimus is every creature type (even if this card isn't on the battlefield).") == "always"
    assert every_type_status("As long as there are two or more creature cards in your graveyard, "
                             "this creature gets +2/+2 and is all creature types.") == "conditional"
    assert every_type_status("Flying") == "never"


def test_token_types_filtering():
    tokens = [
        {"type_line": "Token Creature — Insect", "keywords": ["Flying", "Deathtouch"]},
        {"type_line": "Token Artifact — Treasure", "keywords": []},                     # not a creature
        {"type_line": "Token Creature — Borg Drone", "keywords": []},                   # Borg
        {"type_line": "Token Creature — Shapeshifter", "keywords": ["Changeling"]},     # every type = Borg
        {"type_line": "Token Artifact — Incubator // Token Artifact Creature — Phyrexian", "keywords": []},
    ]
    assert token_creature_types(tokens) == ["Insect", "Phyrexian"]


def test_card_with_also_types_and_tokens():
    rec = {"name": "Tajuru Paragon", "cmc": 3, "type_line": "Creature — Elf", "subtypes": ["Elf"],
           "oracle_text": PARAGON, "tokens": [{"type_line": "Token Creature — Elf Warrior", "keywords": []}]}
    card = card_from_record(rec, known_types=CATALOG)
    assert card.types == {"Elf", "Cleric", "Rogue", "Warrior", "Wizard"}
    assert card_from_record(rec, known_types=CATALOG, auto_also=False, auto_tokens=False).types == {"Elf"}


def test_borg_card_tokens_still_count():
    # The Borg card adds nothing itself, but its non-Borg tokens are separate creatures.
    card = Card("Borg Factory", 4, ("Borg",), token_types=("Thopter",))
    assert card.types == {"Thopter"}
    assert card.own_contributes_nothing and not card.contributes_nothing


def test_manual_override_replaces_types():
    rec = {"name": "X", "cmc": 2, "type_line": "Creature — Human", "subtypes": ["Human"], "oracle_text": ""}
    assert card_from_record(rec, own_override=["Cat", "Bird"]).types == {"Cat", "Bird"}
    assert card_from_record(rec, own_override=[]).types == frozenset()
    assert card_from_record(rec, add_types=["Rogue"]).types == {"Human", "Rogue"}


def test_x_spells_fit_from_min_x_upwards():
    rec = {"name": "Hydroid Krasis", "cmc": 2.0, "mana_cost": "{X}{G}{U}",
           "type_line": "Creature — Jellyfish Hydra Beast", "subtypes": ["Jellyfish", "Hydra", "Beast"]}
    assert card_from_record(rec, min_x=2).buckets == (4, 5, 6)
    assert card_from_record(rec).buckets == (2,)
    assert card_from_record({**rec, "mana_cost": "{X}{X}{G}", "cmc": 1.0}, min_x=2).buckets == (5, 6)
    assert card_from_record({**rec, "mana_cost": "{G}{U}"}, min_x=2).buckets == (2,)


def test_taps_for_mana():
    for text in ("{T}: Add {G}.",
                 "Flying\n{T}: Add one mana of any color.",
                 "Ferocious — {T}: Add {G}{G}{G}{G}. Activate only if you control a creature with power 4 or greater.",
                 "{T}: For each color among permanents you control, add one mana of that color.",
                 "{T}, Sacrifice a Food: Add one mana of any color."):
        assert taps_for_mana(text), text
    for text in ("",
                 "{2}: Add one mana of any color.",                                   # no tap
                 "Landfall — Whenever a land you control enters, add one mana of any color.",
                 "{T}: You may put a land card from your hand onto the battlefield.",
                 "{T}: Draw a card.\nWhenever you cast a spell, add {G}.",             # separate abilities
                 "When this creature enters, create a Treasure token. (It's an artifact with "
                 "\"{T}, Sacrifice this token: Add one mana of any color.\")",
                 "Lands you control have \"{T}: Add one mana of any color.\""):
        assert not taps_for_mana(text), text


def test_ramp_needs_mana_value_two_or_less():
    rec = {"name": "Dork", "type_line": "Creature — Elf", "subtypes": ["Elf"], "oracle_text": "{T}: Add {G}."}
    assert card_from_record({**rec, "cmc": 2.0}).is_ramp
    assert not card_from_record({**rec, "cmc": 3.0}).is_ramp
    assert not card_from_record({**rec, "cmc": 1.0, "oracle_text": ""}).is_ramp


def test_stolen_types_are_unique_to_each_card():
    a = Card("Sower", 4, ("Faerie", "Wizard"), steals=1)
    b = Card("Agent", 7, ("Faerie", "Wizard"), steals=2)
    assert len(a.types) == 3 and len(b.types) == 4
    assert a.types & b.types == {"Faerie", "Wizard"}
    assert len(Card("Borg Thief", 4, ("Borg",), steals=1).types) == 1    # the stolen creature isn't Borg


def test_putting_lands_from_hand_is_ramp():
    scout = "{T}: You may put a land card from your hand onto the battlefield."
    assert puts_land_from_hand(scout)
    for text in ("Sacrifice this creature: Search your library for a basic land card, put that card onto the "
                 "battlefield tapped, then shuffle.",
                 "Reveal the top card of your library. If it's a land card, put it onto the battlefield. "
                 "Otherwise, put that card into your hand.",
                 "{1}{W}, {T}: You may put an Equipment card from your hand onto the battlefield."):
        assert not puts_land_from_hand(text), text
    rec = {"name": "Scout", "type_line": "Creature — Snake", "subtypes": ["Snake"], "oracle_text": scout}
    assert card_from_record({**rec, "cmc": 1.0}).is_ramp
    assert not card_from_record({**rec, "cmc": 5.0}).is_ramp


def test_split_tokens_by_whether_entering_is_enough():
    def tok(types, name=""):
        return {"name": name or types, "type_line": f"Token Creature — {types}", "keywords": []}

    sure = [
        ("When Captain Archer enters, create Porthos, a legendary 1/1 green Dog creature token.", "Dog"),
        ("When this creature enters, create two 1/1 colorless Thopter artifact creature tokens with flying.", "Thopter"),
        ("When Toby enters, create a 4/4 white Beast creature token with \"This token can't attack if alone.\"", "Beast"),
        ("When Shuri enters, choose one —\n• Create a 1/1 Robot Hero artifact creature token.\n• Draw a card.", "Robot Hero"),
        ("Flying\nWhen this creature enters, amass Zombies 1. (Put a +1/+1 counter on an Army you control. It's also a "
         "Zombie. If you don't control an Army, create a 0/0 black Zombie Army creature token first.)", "Zombie Army"),
        ("Fabricate 2 (When this creature enters, put two +1/+1 counters on it or create two 1/1 colorless Servo "
         "artifact creature tokens.)", "Servo"),
        ("Whenever Bob enters or attacks, create a 1/1 Cat creature token.", "Cat"),
        ("When you cast this spell, create a 0/1 Eldrazi Spawn creature token.", "Eldrazi Spawn"),
    ]
    maybe = [
        ("Whenever you cast a creature spell, create a 4/4 black Zombie Warrior creature token.", "Zombie Warrior"),
        ("When this creature dies, create X 1/1 blue Squid creature tokens.", "Squid"),
        ("Whenever Brimaz attacks, create a 1/1 white Cat Soldier creature token.", "Cat Soldier"),
        ("Whenever another creature you control enters, create a 1/1 Cat creature token.", "Cat"),
        ("When Beza enters, create a Treasure token if an opponent has more lands. Create two 1/1 blue Fish creature "
         "tokens if an opponent controls more creatures than you.", "Fish"),
        ("When this creature enters, if it was kicked, create a 1/1 Elf creature token.", "Elf"),
        ("When this creature enters, you may pay {2}. If you do, create a 1/1 Elf creature token.", "Elf"),
        ("When this creature enters, exile target creature. That creature's controller creates a 4/3 Salamander "
         "Warrior creature token.", "Salamander Warrior"),
        ("When this creature enters, draw a card.\n{T}: Create a 1/1 Elf creature token.", "Elf"),
        ("Eternalize {2}{G}{G}", "Zombie Snake Druid"),
        ("", "Skeleton"),
    ]
    for text, types in sure:
        assert split_tokens(text, [tok(types)]) == ([tok(types)], []), text
    for text, types in maybe:
        assert split_tokens(text, [tok(types)]) == ([], [tok(types)]), text


def test_maybe_types_exclude_types_the_card_always_has():
    rec = {"name": "Fanatic", "cmc": 2.0, "type_line": "Creature — Snake Druid", "subtypes": ["Snake", "Druid"],
           "oracle_text": "", "tokens": [{"type_line": "Token Creature — Zombie Snake Druid", "keywords": []}]}
    card = card_from_record(rec, maybe_chance=0.3)
    assert card.types == {"Snake", "Druid"} and card.maybe_types == {"Zombie"} and card.maybe_chance == 0.3
    assert card_from_record(rec, token_override=[]).maybe_types == frozenset()      # "| tokens none"
    manual = card_from_record(rec, token_override=["Cat"], maybe_override=["Ooze"])
    assert manual.types == {"Snake", "Druid", "Cat"} and manual.maybe_types == {"Ooze"}


def test_fast_ramp_needs_three_types_besides_sareks():
    def fast(types, ramp=True, **kw):
        return Card("c", 2, types, is_ramp=ramp, **kw).is_fast_ramp

    assert fast(("Bear", "Druid", "Human"))
    assert fast(("Elf", "Druid"), token_types=("Cat",))
    assert not fast(("Bear", "Druid", "Human"), ramp=False)
    assert not fast(("Elf", "Druid"))
    assert not fast(("Elf", "Druid", "Advisor"))                       # Sarek already is one
    assert not fast(("Snake", "Druid"), maybe_token_types=("Zombie",))   # may not be there on turn 3
    assert not fast(("Elf", "Druid", "Borg"))
