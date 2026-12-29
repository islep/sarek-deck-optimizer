"""Card model and type-line parsing for the Sarek creature optimizer.

Sarek, Federation Ambassador counts *creature types among non-Borg creatures*.
This module turns Scryfall data into `Card` objects whose `types` attribute is
exactly the set of creature types that card contributes to Sarek's count:

* Ordinary creature: its creature subtypes (e.g. {"Elf", "Druid"}).
* Anything with "Borg" in its type line: contributes nothing.
* Changelings (and "is every creature type" cards such as Mistform Ultimus):
  they are Borg too, so they also contribute nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

# Sarek is always the commander and always on the board for his own trigger.
COMMANDER_NAME = "Sarek, Federation Ambassador"
SAREK_TYPES: frozenset[str] = frozenset({"Vulcan", "Advisor"})

# Sarek's colour identity: green, white, blue.
ALLOWED_COLORS: frozenset[str] = frozenset({"G", "W", "U"})

# Land subtypes can appear after the dash on land creatures (Dryad Arbor is a
# "Land Creature — Forest Dryad"). They are not creature types, so drop them.
LAND_SUBTYPES: frozenset[str] = frozenset({
    "Plains", "Island", "Swamp", "Mountain", "Forest", "Desert", "Gate",
    "Lair", "Locus", "Mine", "Power-Plant", "Tower", "Urza's", "Cave",
    "Sphere", "Town",
})

EM_DASH = "\u2014"

# "is every creature type" / "is all creature types" (and "is also every ...").
ALL_TYPES_RE = re.compile(r"\bis (?:also )?(?:every creature type|all creature types)\b", re.IGNORECASE)
# Words that make such a sentence conditional ("as long as ..., this creature is all creature types").
CONDITIONAL_RE = re.compile(r"\b(?:as long as|if|while|until|during)\b", re.IGNORECASE)
# Separators allowed inside an "is also a Cleric, Rogue, and Wizard" list.
LIST_GLUE = {"a", "an", "and", "or", "also"}


def front_type_line(type_line: str) -> str:
    """Return the front face of a (possibly multi-face) type line.

    Scryfall joins faces with " // ", e.g.
    "Creature — Human Wizard // Creature — Human Insect".
    """
    return type_line.split("//")[0].strip()


def split_type_line(type_line: str) -> tuple[str, list[str]]:
    """Split a single-face type line into (types part, list of subtypes)."""
    line = front_type_line(type_line)
    # Scryfall uses an em dash; accept a plain " - " as a fallback for hand-typed data.
    if EM_DASH in line:
        left, right = line.split(EM_DASH, 1)
    elif " - " in line:
        left, right = line.split(" - ", 1)
    else:
        left, right = line, ""
    return left.strip(), right.split()


def is_creature_type_line(type_line: str) -> bool:
    """True if the front face's card types include Creature."""
    left, _ = split_type_line(type_line)
    return "Creature" in left.split()


def parse_subtypes(type_line: str) -> list[str]:
    """Creature subtypes of the front face, in printed order.

    >>> parse_subtypes("Legendary Creature — Elf Druid Warrior")
    ['Elf', 'Druid', 'Warrior']
    """
    _, subtypes = split_type_line(type_line)
    return [s for s in subtypes if s not in LAND_SUBTYPES]


def every_type_status(oracle_text: str) -> str:
    """'always', 'conditional' or 'never': does the text make the card every creature type?

    Mistform Ultimus "is every creature type" (always). Undercover Skrull "is
    all creature types" only "as long as" a condition holds (conditional).
    """
    status = "never"
    for sentence in re.split(r"(?<=[.])\s+|\n", oracle_text or ""):
        if ALL_TYPES_RE.search(sentence):
            # Reminder text "(even if this card isn't on the battlefield)" is not a condition.
            if not CONDITIONAL_RE.search(re.sub(r"\([^)]*\)", "", sentence)):
                return "always"
            status = "conditional"
    return status


def _read_type_list(phrase: str, known_types: Iterable[str] | None) -> list[str]:
    """Read creature types from the start of a phrase like "Cleric, Rogue, and Wizard".

    Stops at the first word that is neither a type nor list glue, so trailing
    clauses ("... as long as you control a Wizard") are not misread. With a
    catalog of real creature types, multi-word types (Time Lord) are matched;
    without one, any capitalised word counts as a type.
    """
    known = set(known_types) if known_types else None
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", phrase)
    found, i = [], 0
    while i < len(words):
        two = " ".join(words[i:i + 2])
        if known is not None and len(words) > i + 1 and two in known:
            found.append(two)
            i += 2
        elif (known is not None and words[i] in known) or (known is None and words[i][0].isupper()):
            found.append(words[i])
            i += 1
        elif words[i].lower() in LIST_GLUE:
            i += 1
        else:
            break
    return found


def parse_also_types(name: str, oracle_text: str, known_types: Iterable[str] | None = None) -> list[str]:
    """Extra creature types granted by "<this card> is also a X, Y, and Z."

    The subject must be the card itself (its name, the part before a comma for
    legendary names, or "this creature"), not "creatures you control".
    """
    front = name.split("//")[0].strip()
    subjects = {front, front.split(",")[0].strip(), "this creature"}
    subject_re = "|".join(re.escape(s) for s in sorted(subjects, key=len, reverse=True))
    pattern = re.compile(rf"(?:^|(?<=[\s.(]))(?:{subject_re}) is also (?:an? )?([^.;\n]+)", re.IGNORECASE)
    out: list[str] = []
    for match in pattern.finditer(oracle_text or ""):
        if ALL_TYPES_RE.search(match.group(0)):
            continue                                   # handled by every_type_status
        for t in _read_type_list(match.group(1), known_types):
            if t not in out:
                out.append(t)
    return out


def token_creature_types(tokens: Iterable[dict]) -> list[str]:
    """Creature types of the tokens a card makes, from Scryfall token records.

    Each token record has "type_line" and "keywords". Non-creature tokens
    (Treasure, Clue), Borg tokens and changeling tokens add nothing. For a
    double-faced token (Incubator // Phyrexian) every creature face counts.
    """
    out: list[str] = []
    for token in tokens:
        if any(k.lower() == "changeling" for k in token.get("keywords", ())):
            continue
        for face in token.get("type_line", "").split("//"):
            if not is_creature_type_line(face):
                continue
            subtypes = parse_subtypes(face)
            if "Borg" in subtypes:
                continue
            out += [t for t in subtypes if t not in out]
    return out


# "When this creature enters", "When Captain Archer enters", "Whenever Sauron enters or
# attacks", "When you cast this spell" - but not "Whenever another creature enters".
ARRIVAL_RE = re.compile(r"\b[Ww]hen(?:ever)? (?:this \w+|[A-Z][^.,]*?) enters?\b|\b[Ww]hen you cast this spell\b")
# Wording that makes token creation uncertain, or gives the token to someone else.
TOKEN_CONDITION_RE = re.compile(
    r"\b(?:if|unless|for each|as long as|pay)\b|\b(?:controller|opponents?) creates?\b", re.IGNORECASE)
MAKES_TOKEN_RE = re.compile(r"\b(?:creates?|amass|fabricate|incubate)\b", re.IGNORECASE)


def _arrival_token_sentences(oracle_text: str) -> list[str]:
    """Sentences that make tokens, with no strings attached, when the creature is cast or enters.

    A mode or "or" choice is yours to make, so it counts as unconditional.
    """
    text = re.sub(r'"[^"]*"', "", oracle_text or "")          # abilities the token has
    text = text.replace("If you don't control an Army, ", "")  # amass always leaves you with an Army
    text = re.sub(r"\n\s*\u2022", " \u2022", text)             # keep modes with their "choose one" line
    out = []
    for ability in text.split("\n"):
        trigger = ARRIVAL_RE.search(ability)
        if not trigger or re.match(r"[^.,]*, if\b", ability[trigger.end():]):
            continue                                          # "When ~ enters, if it was kicked, ..."
        # Start at the sentence holding the trigger, so "If you do, when ~ enters" is seen whole.
        start = max(ability.rfind(". ", 0, trigger.start()), ability.rfind("(", 0, trigger.start())) + 1
        out += [s for s in re.split(r"(?<=[.)])\s+", ability[start:])
                if MAKES_TOKEN_RE.search(s) and not TOKEN_CONDITION_RE.search(s)]
    return out


def split_tokens(oracle_text: str, tokens: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """Split token records into (made whenever the creature enters, made only conditionally).

    Conditional covers attack, death and activated abilities, kicker-style costs,
    "if ..." clauses, and any token whose creation can't be found in the text.
    """
    sentences = [set(re.findall(r"[\w'\-]+", s)) for s in _arrival_token_sentences(oracle_text)]
    sure, maybe = [], []
    for token in tokens:
        types = set(parse_subtypes(token.get("type_line", "")))
        (sure if types and any(types <= words for words in sentences) else maybe).append(token)
    return sure, maybe


# A ramp creature costs at most this much and either has a "{T}: Add ..." mana
# ability or puts lands from your hand onto the battlefield.
RAMP_MAX_MANA_VALUE = 2
# Ramp on turn 2 casts Sarek on turn 3; with this many types besides his own, the pair
# already makes the five types he needs to draw a card that turn.
FAST_RAMP_TYPES = 5 - len(SAREK_TYPES)
TAP_FOR_MANA_RE = re.compile(r"\{T\}[^:\n]*:[^\n]*\badd\b[^\n]*(?:\{[WUBRGC]\}|\bmana\b)", re.IGNORECASE)

LAND_FROM_HAND_RE = re.compile(r"\bput\b[^.\n]*\blands?\b[^.\n]*\bfrom your hand\b[^.\n]*\bonto the battlefield\b",
                               re.IGNORECASE)


def taps_for_mana(oracle_text: str) -> bool:
    """True if the creature itself has a {T} ability that adds mana.

    Reminder text and quoted abilities are ignored: they belong to tokens or
    other permanents ('create a Treasure', 'Lands you control have "{T}: Add ..."').
    """
    own_text = re.sub(r'\([^)]*\)|"[^"]*"', "", oracle_text or "")
    return bool(TAP_FOR_MANA_RE.search(own_text))


def puts_land_from_hand(oracle_text: str) -> bool:
    """True for "put a land card from your hand onto the battlefield" (Sakura-Tribe Scout)."""
    return bool(LAND_FROM_HAND_RE.search(oracle_text or ""))


MAX_BUCKET = 6


def mana_bucket(cmc: float) -> int:
    """Curve bucket for a mana value: 1..6, where 1 also holds 0-drops and 6 is 6+."""
    return min(max(int(cmc), 1), MAX_BUCKET)


def x_flex_from(mana_cost: str, cmc: float, min_x: int | None) -> float | None:
    """Mana value of an {X} spell cast with X = min_x; None if it has no {X} (or min_x is None).

    Scryfall's cmc counts X as 0, so Hydroid Krasis ({X}{G}{U}) with min_x 2 gives 4.
    """
    n = (mana_cost or "").upper().count("{X}")
    return cmc + n * min_x if n and min_x is not None else None


@dataclass(frozen=True)
class Card:
    """One candidate creature.

    `subtypes` is what is printed; `types` is what Sarek actually counts:

        own types   = subtypes + extra_types   (or own_override, if given)
        types       = own types (empty if the card is Borg/changeling)
                      + token_types            (tokens are separate creatures)
                      + stolen_types           (so are creatures it steals)
        maybe_types = maybe_token_types not already in types

    The model treats token_types as arriving on the board with the card, and
    maybe_types (tokens made only under some condition) as being there, all
    together, with probability maybe_chance.
    """

    name: str
    cmc: float
    subtypes: tuple[str, ...]
    keywords: tuple[str, ...] = ()
    color_identity: tuple[str, ...] = ()
    quality: float = 1.0
    type_line: str = ""
    # Set when the oracle text says the card "is every creature type"
    # without having the Changeling keyword (e.g. Mistform Ultimus).
    every_type: bool = False
    # Additional types the card itself has ("is also a Cleric, Rogue ...").
    extra_types: tuple[str, ...] = ()
    # Creature types of the tokens the card makes (already Borg/changeling-filtered).
    token_types: tuple[str, ...] = ()
    # Creature types of tokens it makes only under some condition, and how likely they are.
    maybe_token_types: tuple[str, ...] = ()
    maybe_chance: float = 0.5
    # Manual "= Type Type" from candidates.txt: replaces subtypes + extra_types.
    own_override: tuple[str, ...] | None = None
    # For {X} spells: lowest mana value it counts as; it may fill any bucket from there up.
    flex_from: float | None = None
    # Mana value 2 or less and taps for mana or puts lands in from hand; counts towards min_ramp_creatures.
    is_ramp: bool = False
    # Manual "steals" from candidates.txt: how many types a stolen creature is assumed to add.
    steals: int = 0
    types: frozenset[str] = field(init=False)
    maybe_types: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        own = frozenset() if self.is_borg or self.is_changeling else frozenset(self.own_types)
        object.__setattr__(self, "types", own | frozenset(self.token_types) | frozenset(self.stolen_types))
        object.__setattr__(self, "maybe_types", frozenset(self.maybe_token_types) - self.types)

    @property
    def stolen_types(self) -> tuple[str, ...]:
        """Placeholder types for a stolen creature, unique to this card so they are always new."""
        return tuple(f"Unknown#{k} ({self.name})" for k in range(1, self.steals + 1))

    @property
    def own_types(self) -> tuple[str, ...]:
        """The card's own creature types, before the Borg/changeling rule."""
        if self.own_override is not None:
            return self.own_override
        return self.subtypes + tuple(t for t in self.extra_types if t not in self.subtypes)

    @property
    def is_borg(self) -> bool:
        """Any card with "Borg" in its type line (or among its granted types)."""
        return "Borg" in self.own_types or "Borg" in self.type_line.split()

    @property
    def is_changeling(self) -> bool:
        """Changelings have every type, Borg included, so Sarek ignores them."""
        return self.every_type or any(k.lower() == "changeling" for k in self.keywords)

    @property
    def bucket(self) -> int:
        """The card's curve bucket (for {X} spells, the lowest one it may fill)."""
        return self.buckets[0]

    @property
    def buckets(self) -> tuple[int, ...]:
        """Every curve bucket the card may fill: one, or several for {X} spells."""
        if self.flex_from is None:
            return (mana_bucket(self.cmc),)
        return tuple(range(mana_bucket(self.flex_from), MAX_BUCKET + 1))

    @property
    def is_fast_ramp(self) -> bool:
        """Ramp that gives Sarek five types on its own (conditional tokens don't count)."""
        return self.is_ramp and len(self.types - SAREK_TYPES) >= FAST_RAMP_TYPES

    @property
    def contributes_nothing(self) -> bool:
        """True if neither the card, its tokens nor what it steals add any type."""
        return not self.types and not self.maybe_types

    @property
    def own_contributes_nothing(self) -> bool:
        """True if the card itself is Borg or a changeling (its tokens may still count)."""
        return self.is_borg or self.is_changeling


def card_from_record(record: dict, quality: float = 1.0, *,
                     known_types: Iterable[str] | None = None,
                     auto_also: bool = True, auto_tokens: bool = True,
                     add_types: Iterable[str] = (),
                     own_override: Iterable[str] | None = None,
                     token_override: Iterable[str] | None = None,
                     maybe_override: Iterable[str] | None = None,
                     maybe_chance: float = 0.5,
                     min_x: int | None = None, steals: int = 0) -> Card:
    """Build a Card from a cached Scryfall record (see fetch.py).

    auto_also / auto_tokens turn on the automatic detection of "is also a ..."
    types and token types. add_types, own_override, token_override and
    maybe_override are the manual "+", "=", "tokens" and "maybe" settings from
    candidates.txt; manual settings win over automatic ones ("tokens" or "maybe"
    replaces all detected tokens). maybe_chance: how likely conditional tokens are. min_x: {X} spells may fill any curve bucket from
    their mana value at X = min_x upwards (None = treat X as 0). steals: number of unknown, always-new types
    assumed to come from a creature it steals.
    """
    oracle = record.get("oracle_text", "")
    extra = parse_also_types(record["name"], oracle, known_types) if auto_also else []
    extra += [t for t in add_types if t not in extra]
    tokens, maybe = [], []
    if token_override is not None or maybe_override is not None:
        tokens = [t for t in token_override or () if t != "Borg"]
        maybe = [t for t in maybe_override or () if t != "Borg"]
    elif auto_tokens:
        tokens, maybe = map(token_creature_types, split_tokens(oracle, record.get("tokens", ())))
    return Card(
        name=record["name"],
        cmc=float(record.get("cmc", 0.0)),
        subtypes=tuple(record.get("subtypes", ())),
        keywords=tuple(record.get("keywords", ())),
        color_identity=tuple(record.get("color_identity", ())),
        quality=quality,
        type_line=record.get("type_line", ""),
        every_type=every_type_status(oracle) == "always" or bool(record.get("every_type", False)),
        extra_types=tuple(extra),
        token_types=tuple(tokens),
        maybe_token_types=tuple(maybe),
        maybe_chance=maybe_chance,
        own_override=tuple(own_override) if own_override is not None else None,
        flex_from=x_flex_from(record.get("mana_cost", ""), float(record.get("cmc", 0.0)), min_x),
        is_ramp=(float(record.get("cmc", 0.0)) <= RAMP_MAX_MANA_VALUE
                 and (taps_for_mana(oracle) or puts_land_from_hand(oracle))),
        steals=steals,
    )
