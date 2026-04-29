"""Tests for Leduc Hold'em game engine."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.leduc import LeducGame, Card, Action, RANK, deal_leduc, all_deals


class TestLeducDeal:
    def test_all_deals_count(self):
        """6 * 5 * 4 = 120 possible deals."""
        deals = list(all_deals())
        assert len(deals) == 120

    def test_all_deals_unique(self):
        deals = list(all_deals())
        assert len(set(deals)) == 120

    def test_deal_random_valid(self):
        g = deal_leduc()
        assert len(g.cards) == 3
        assert len(set(g.cards)) == 3  # all different cards


class TestLeducGame:
    def test_initial_state(self):
        g = LeducGame()
        g.cards = [Card.J1, Card.Q1, Card.K1]
        assert g.current_player == 0
        assert g.round == 0
        assert not g.is_terminal()
        assert g.player_bets == [1, 1]

    def test_check_check_moves_to_round_2(self):
        g = LeducGame()
        g.cards = [Card.J1, Card.Q1, Card.K1]
        g = g.apply_action(Action.CHECK)
        assert g.current_player == 1
        g = g.apply_action(Action.CHECK)
        # Should move to round 2
        assert g.round == 1
        assert g.current_player == 0
        assert not g.is_terminal()

    def test_fold_is_terminal(self):
        g = LeducGame()
        g.cards = [Card.J1, Card.Q1, Card.K1]
        g = g.apply_action(Action.RAISE)
        g = g.apply_action(Action.FOLD)
        assert g.is_terminal()

    def test_fold_payoff(self):
        g = LeducGame()
        g.cards = [Card.J1, Card.Q1, Card.K1]
        # P0 raises, P1 folds
        g = g.apply_action(Action.RAISE)
        g = g.apply_action(Action.FOLD)
        # P1 folded, P0 wins P1's ante (1)
        assert g.terminal_payoff(0) == 1.0
        assert g.terminal_payoff(1) == -1.0

    def test_showdown_high_card(self):
        g = LeducGame()
        g.cards = [Card.K1, Card.J1, Card.Q1]  # K vs J, board Q
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        # Round 2
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        assert g.is_terminal()
        # K beats J
        assert g.terminal_payoff(0) == 1.0
        assert g.terminal_payoff(1) == -1.0

    def test_showdown_pair_beats_high(self):
        g = LeducGame()
        g.cards = [Card.J1, Card.K1, Card.J2]  # J vs K, board J -> J has pair
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        assert g.is_terminal()
        # J pair beats K high
        assert g.terminal_payoff(0) == 1.0
        assert g.terminal_payoff(1) == -1.0

    def test_raise_call_showdown(self):
        g = LeducGame()
        g.cards = [Card.K1, Card.Q1, Card.J1]
        g = g.apply_action(Action.RAISE)  # P0 raises 2, bets=[3,1]
        g = g.apply_action(Action.CALL)   # P1 calls, bets=[3,3]
        # Round 2
        assert g.round == 1
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        assert g.is_terminal()
        # K beats Q, pot is 6
        assert g.terminal_payoff(0) == 3.0
        assert g.terminal_payoff(1) == -3.0

    def test_info_set_key(self):
        g = LeducGame()
        g.cards = [Card.K1, Card.Q1, Card.J1]
        key0 = g.info_set_key(0)
        assert key0 == "K::"  # K, no board, no actions
        key1 = g.info_set_key(1)
        assert key1 == "Q::"  # Q, no board, no actions

    def test_info_set_key_with_actions(self):
        g = LeducGame()
        g.cards = [Card.K1, Card.Q1, Card.J1]
        g = g.apply_action(Action.RAISE)
        key = g.info_set_key(1)
        assert key == "Q::r"  # Q sees raise

    def test_info_set_round2(self):
        g = LeducGame()
        g.cards = [Card.K1, Card.Q1, Card.J1]
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        key = g.info_set_key(0)
        assert key == "K:J:k|k"

    def test_max_raises(self):
        g = LeducGame()
        g.cards = [Card.K1, Card.Q1, Card.J1]
        g = g.apply_action(Action.RAISE)    # r1
        g = g.apply_action(Action.RAISE)    # r2 (max)
        actions = g.get_actions()
        assert Action.RAISE not in actions
        assert Action.FOLD in actions
        assert Action.CALL in actions

    def test_tie(self):
        g = LeducGame()
        g.cards = [Card.J1, Card.J2, Card.K1]  # Both J, board K
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        g = g.apply_action(Action.CHECK)
        assert g.is_terminal()
        assert g.terminal_payoff(0) == 0.0
        assert g.terminal_payoff(1) == 0.0
