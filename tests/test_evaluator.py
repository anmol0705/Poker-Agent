"""Tests for hand evaluator."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluator import evaluate_hand, hand_rank_string, equity_monte_carlo
from src.card_utils import parse_cards


class TestEvaluator:
    def test_royal_flush_beats_straight(self):
        # Royal flush: Ah Kh Qh Jh Th
        royal = parse_cards("AhKh")
        board_royal = parse_cards("QhJhTh2c3d")
        score_royal = evaluate_hand(royal, board_royal)

        # Straight: 9h 8h 7d 6d 5c
        straight = parse_cards("9c8c")
        board_straight = parse_cards("7d6d5c2h3s")
        score_straight = evaluate_hand(straight, board_straight)

        assert score_royal < score_straight  # lower = better

    def test_pair_vs_high_card(self):
        pair = parse_cards("AhAd")
        board = parse_cards("2c3d5sKhQc")
        score_pair = evaluate_hand(pair, board)

        high = parse_cards("JhTd")
        score_high = evaluate_hand(high, board)

        assert score_pair < score_high

    def test_equity_aces_vs_random(self):
        aces = parse_cards("AhAd")
        equity = equity_monte_carlo(aces, [], num_opponents=1, num_simulations=2000)
        assert 0.75 < equity < 0.95, f"AA equity {equity} not in expected range"

    def test_equity_with_board(self):
        hand = parse_cards("AhKh")
        board = parse_cards("QhJhTh")
        equity = equity_monte_carlo(hand, board, num_opponents=1, num_simulations=1000)
        assert equity > 0.95, f"Royal flush draw equity {equity} should be > 0.95"
