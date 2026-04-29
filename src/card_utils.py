"""Card representation and utilities for Texas Hold'em."""

RANKS = "23456789TJQKA"
SUITS = "cdhs"
RANK_TO_INT = {r: i for i, r in enumerate(RANKS)}
SUIT_TO_INT = {s: i for i, s in enumerate(SUITS)}

NUM_CARDS = 52


def card_to_int(rank_char: str, suit_char: str) -> int:
    return RANK_TO_INT[rank_char] * 4 + SUIT_TO_INT[suit_char]


def int_to_card(c: int) -> str:
    return RANKS[c // 4] + SUITS[c % 4]


def parse_card(s: str) -> int:
    return card_to_int(s[0], s[1])


def parse_cards(s: str) -> list[int]:
    """Parse a string like 'AhKs' or 'Ah Ks' into card ints."""
    s = s.replace(" ", "")
    return [parse_card(s[i:i+2]) for i in range(0, len(s), 2)]


def card_str(cards: list[int]) -> str:
    return " ".join(int_to_card(c) for c in cards)


def full_deck() -> list[int]:
    return list(range(NUM_CARDS))
