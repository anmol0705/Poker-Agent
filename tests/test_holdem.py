"""Tests for NLHE game engine."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.holdem import (
    HoldemState, Action, Street, deal_holdem,
    STARTING_STACK, SMALL_BLIND, BIG_BLIND,
)
from src.card_utils import parse_cards


class TestDeal:
    def test_deal_creates_valid_state(self):
        s = deal_holdem()
        assert len(s.hole_cards[0]) == 2
        assert len(s.hole_cards[1]) == 2
        assert len(set(s.hole_cards[0] + s.hole_cards[1])) == 4
        assert s.bets == [SMALL_BLIND, BIG_BLIND]
        assert s.stacks[0] == STARTING_STACK - SMALL_BLIND
        assert s.stacks[1] == STARTING_STACK - BIG_BLIND
        assert s.street == Street.PREFLOP
        assert not s.is_terminal()


class TestActions:
    def test_preflop_actions(self):
        s = deal_holdem()
        actions = s.get_actions()
        assert Action.FOLD in actions
        assert Action.CALL in actions
        assert len(actions) >= 3  # fold, call, + at least one raise

    def test_fold_is_terminal(self):
        s = deal_holdem()
        s = s.apply_action(Action.FOLD)
        assert s.is_terminal()

    def test_fold_payoff(self):
        s = deal_holdem()
        # P0 (SB) folds preflop
        s = s.apply_action(Action.FOLD)
        # P0 loses SB (1)
        assert s.terminal_payoff(0) == -SMALL_BLIND
        # P1 wins SB
        assert s.terminal_payoff(1) == SMALL_BLIND

    def test_call_then_check_to_flop(self):
        s = deal_holdem()
        s = s.apply_action(Action.CALL)   # SB calls BB
        assert s.bets == [BIG_BLIND, BIG_BLIND]
        s = s.apply_action(Action.CHECK)  # BB checks
        assert s.street == Street.FLOP
        assert len(s.board) == 3
        assert s.current_player == 1  # BB acts first postflop in heads-up

    def test_full_hand_check_down(self):
        s = deal_holdem()
        s = s.apply_action(Action.CALL)   # SB calls
        s = s.apply_action(Action.CHECK)  # BB checks -> flop
        assert s.street == Street.FLOP
        assert s.current_player == 1  # BB acts first postflop

        s = s.apply_action(Action.CHECK)  # BB checks
        s = s.apply_action(Action.CHECK)  # SB checks -> turn
        assert s.street == Street.TURN
        assert len(s.board) == 4

        s = s.apply_action(Action.CHECK)  # BB checks
        s = s.apply_action(Action.CHECK)  # SB checks -> river
        assert s.street == Street.RIVER
        assert len(s.board) == 5

        s = s.apply_action(Action.CHECK)  # BB checks
        s = s.apply_action(Action.CHECK)  # SB checks -> showdown
        assert s.is_terminal()

    def test_raise_and_call(self):
        s = deal_holdem()
        s = s.apply_action(Action.BET_POT)  # SB raises pot
        assert s.current_player == 1
        actions = s.get_actions()
        assert Action.FOLD in actions
        assert Action.CALL in actions

    def test_all_in(self):
        s = deal_holdem()
        s = s.apply_action(Action.ALL_IN)
        assert s.current_player == 1
        s = s.apply_action(Action.CALL)
        assert s.is_terminal()

    def test_payoff_conservation(self):
        """Total payoffs should sum to 0 (zero-sum game)."""
        for _ in range(50):
            s = deal_holdem()
            s = s.apply_action(Action.CALL)
            s = s.apply_action(Action.CHECK)
            # Flop
            s = s.apply_action(Action.CHECK)
            s = s.apply_action(Action.CHECK)
            # Turn
            s = s.apply_action(Action.CHECK)
            s = s.apply_action(Action.CHECK)
            # River
            s = s.apply_action(Action.CHECK)
            s = s.apply_action(Action.CHECK)

            if s.is_terminal():
                p0 = s.terminal_payoff(0)
                p1 = s.terminal_payoff(1)
                assert abs(p0 + p1) < 0.01, f"Payoffs don't sum to 0: {p0} + {p1}"


class TestMinRaise:
    def test_min_raise_available_after_large_raise(self):
        s = deal_holdem()
        s = s.apply_action(Action.BET_POT)  # SB raises pot
        actions = s.get_actions()
        assert Action.BET_MIN in actions  # min-raise is smaller than half new pot

    def test_min_raise_not_when_equals_half_pot(self):
        s = deal_holdem()
        actions = s.get_actions()
        # Preflop opening: min_raise=2, half_pot=2, they're equal so no BET_MIN
        assert Action.BET_MIN not in actions

    def test_min_raise_applies_correctly(self):
        s = deal_holdem()
        s = s.apply_action(Action.BET_POT)  # SB pot-raises
        initial_bet = s.bets[1]  # BB hasn't acted yet
        s2 = s.apply_action(Action.BET_MIN)  # BB min-raises
        assert s2.current_player == 0
        assert s2.bets[1] > initial_bet


class TestPosition:
    def test_bb_acts_first_postflop(self):
        s = deal_holdem()
        s = s.apply_action(Action.CALL)
        s = s.apply_action(Action.CHECK)
        assert s.street == Street.FLOP
        assert s.current_player == 1

    def test_position_correct_through_streets(self):
        s = deal_holdem()
        # Preflop: SB (0) acts first
        assert s.current_player == 0
        s = s.apply_action(Action.CALL)
        assert s.current_player == 1
        s = s.apply_action(Action.CHECK)
        # Flop: BB (1) acts first
        assert s.current_player == 1
        s = s.apply_action(Action.CHECK)
        assert s.current_player == 0
        s = s.apply_action(Action.CHECK)
        # Turn: BB (1) acts first
        assert s.current_player == 1


class TestInfoSet:
    def test_info_set_key_preflop(self):
        s = deal_holdem()
        key = s.info_set_key(0)
        assert key.startswith("0:")  # street 0

    def test_info_set_key_with_bucket(self):
        s = deal_holdem()
        bucket_fn = lambda hole, board: 5
        key = s.info_set_key(0, bucket_fn)
        assert "5" in key
