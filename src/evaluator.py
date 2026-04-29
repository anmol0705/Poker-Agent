"""Hand evaluation and equity calculation for Texas Hold'em.

Uses the treys library for fast 5/6/7 card hand evaluation.
Adds Monte Carlo equity calculation for arbitrary board states.
"""

import random
from typing import Optional
from treys import Card as TreysCard, Evaluator as TreysEvaluator

from src.card_utils import int_to_card, RANKS, SUITS, NUM_CARDS

_evaluator = TreysEvaluator()


def _to_treys(card_int: int) -> int:
    s = int_to_card(card_int)
    return TreysCard.new(s)


def evaluate_hand(hole_cards: list[int], board: list[int]) -> int:
    """Evaluate a hand. Lower score = better hand. Range: 1 (royal flush) to 7462 (worst)."""
    treys_hole = [_to_treys(c) for c in hole_cards]
    treys_board = [_to_treys(c) for c in board]
    return _evaluator.evaluate(treys_board, treys_hole)


def hand_rank_class(score: int) -> int:
    """Convert score to rank class (1=straight flush, ..., 9=high card)."""
    return _evaluator.get_rank_class(score)


def hand_rank_string(score: int) -> str:
    return _evaluator.class_to_string(hand_rank_class(score))


def equity_monte_carlo(
    hole_cards: list[int],
    board: list[int],
    num_opponents: int = 1,
    num_simulations: int = 1000,
) -> float:
    """Estimate equity via Monte Carlo simulation.

    Returns win probability (0.0 to 1.0) against random opponent hands.
    """
    dead = set(hole_cards) | set(board)
    deck = [c for c in range(NUM_CARDS) if c not in dead]
    cards_needed = (5 - len(board)) + num_opponents * 2

    wins = 0
    ties = 0
    total = 0

    for _ in range(num_simulations):
        random.shuffle(deck)
        drawn = deck[:cards_needed]
        idx = 0

        remaining_board = drawn[:5 - len(board)]
        idx = 5 - len(board)
        full_board = board + remaining_board

        my_score = evaluate_hand(hole_cards, full_board)
        i_win = True
        any_tie = False

        for opp in range(num_opponents):
            opp_cards = [drawn[idx], drawn[idx + 1]]
            idx += 2
            opp_score = evaluate_hand(opp_cards, full_board)
            if opp_score < my_score:
                i_win = False
                break
            elif opp_score == my_score:
                any_tie = True

        if i_win:
            if any_tie:
                ties += 1
            else:
                wins += 1
        total += 1

    return (wins + ties * 0.5) / total if total > 0 else 0.5


def hand_strength(hole_cards: list[int], board: list[int], num_simulations: int = 500) -> float:
    """Compute hand strength = equity vs 1 random opponent."""
    return equity_monte_carlo(hole_cards, board, num_opponents=1, num_simulations=num_simulations)
