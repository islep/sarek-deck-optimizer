# Sarek creature type optimizer

Picks the creatures for a Magic: The Gathering Commander deck led by **Sarek, Federation Ambassador**.

Sarek draws a card for every five creature types among the non-Borg creatures you control, and puts two +1/+1 counters on each of your creatures if you draw three or more. This program chooses creatures from a list of candidates so that you have as many different types on the battlefield as possible, while respecting your mana curve and a minimum number of ramp creatures.

## Setup

Requires Python 3.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
python main.py                   # uses config.yaml and candidates.txt
python main.py --slots 30        # try a different number of creatures (or a range: 25-35)
python main.py --offline         # use only card data that is already downloaded
```

Card data comes from [Scryfall](https://scryfall.com) and is saved in `cache/`, so the first run needs an internet connection.

Results are written to:

- `output/deck.txt`: the full report, with the curve, type counts and scores
- `output/moxfield.txt`: a plain list to paste into Moxfield

## Choosing candidates

List one card per line in `candidates.txt`. Settings after `|` can be combined.

| Line | Meaning |
|---|---|
| `Card Name` | Consider this card |
| `!Card Name` | Always include it |
| `-Card Name` | Never include it |
| `Card Name \| 1.5` | Quality score (default 1.0), used when `quality_weight` is above 0 |
| `Card Name \| +Rogue Wizard` | The card has these extra types |
| `Card Name \| =Elf Cleric` | The card has exactly these types |
| `Card Name \| tokens Insect` | It makes tokens of these types (`tokens none` to ignore its tokens) |
| `Card Name \| maybe Zombie` | It makes these tokens only under some condition |
| `Card Name \| steals` | It takes a creature, assumed to add one new type (`steals 2` for two) |

Token types are normally detected from the card text. Tokens made just by the creature entering count in full; tokens that need something else count as there half the time.

## Settings

`config.yaml` explains each setting. The main ones are:

- `slots`: number of creatures, not counting Sarek
- `curve`: minimum and maximum creatures at each mana value
- `min_ramp_creatures`: minimum number of creatures with mana value 2 or less that tap for mana or put lands from your hand onto the battlefield
- `fast_ramp_bonus`: preference for ramp creatures with three or more types, which let Sarek draw a card on turn 3
- `board_weights`: how much each number of other creatures on your side matters
- `quality_weight`: how much your quality scores count against creature types

## How it works

1. An integer linear program finds the deck with the most expected creature types.
2. A local search looks for swaps that improve Sarek's actual payout, which goes up in steps of five types.
3. Both decks are scored again on many fresh random boards, and the better one is kept.

Every creature is treated as equally likely to be on the battlefield. The program does not simulate mana or turns.

## Tests

```bash
python -m pytest
```
