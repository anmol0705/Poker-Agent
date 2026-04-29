"""Opponent agents for evaluation."""

import random
import numpy as np
from typing import Optional

from src.holdem import HoldemState, Action, ACTION_NAMES
from src.evaluator import hand_strength


class RandomAgent:
    """Picks a random legal action with equal probability."""

    def act(self, state: HoldemState, player: int) -> Action:
        actions = state.get_actions()
        return random.choice(actions)


class CallStation:
    """Always calls or checks. Never folds, never raises."""

    def act(self, state: HoldemState, player: int) -> Action:
        actions = state.get_actions()
        if Action.CALL in actions:
            return Action.CALL
        if Action.CHECK in actions:
            return Action.CHECK
        return actions[0]


class TightAggressive:
    """Simple TAG strategy based on hand strength.

    - Preflop: raise with top 15%, call with top 40%, fold rest
    - Postflop: bet with top 30%, call with top 50%, fold rest
    """

    def act(self, state: HoldemState, player: int) -> Action:
        actions = state.get_actions()
        hs = hand_strength(state.hole_cards[player], state.board, num_simulations=200)

        if len(state.board) == 0:  # preflop
            if hs > 0.70:
                for a in [Action.BET_POT, Action.BET_HALF, Action.ALL_IN]:
                    if a in actions:
                        return a
            if hs > 0.50:
                if Action.CALL in actions:
                    return Action.CALL
                if Action.CHECK in actions:
                    return Action.CHECK
            if Action.CHECK in actions:
                return Action.CHECK
            return Action.FOLD
        else:  # postflop
            if hs > 0.75:
                for a in [Action.BET_POT, Action.ALL_IN]:
                    if a in actions:
                        return a
            if hs > 0.60:
                for a in [Action.BET_HALF, Action.BET_POT]:
                    if a in actions:
                        return a
            if hs > 0.40:
                if Action.CALL in actions:
                    return Action.CALL
                if Action.CHECK in actions:
                    return Action.CHECK
            if Action.CHECK in actions:
                return Action.CHECK
            return Action.FOLD


class SimpleRuleBased:
    """Simple rule-based agent using basic preflop hand rankings and board matching.

    Postflop: checks if hole cards pair with board cards (no equity computation).
    """

    def act(self, state: HoldemState, player: int) -> Action:
        actions = state.get_actions()
        hole = state.hole_cards[player]
        r0, r1 = hole[0] // 4, hole[1] // 4
        suited = (hole[0] % 4) == (hole[1] % 4)
        pair = r0 == r1
        high = max(r0, r1)

        if len(state.board) == 0:
            premium = pair and high >= 9
            good = (pair and high >= 4) or (high >= 11 and min(r0, r1) >= 9)
            playable = high >= 10 or (suited and abs(r0 - r1) <= 2) or pair

            if premium:
                for a in [Action.BET_POT, Action.BET_HALF]:
                    if a in actions:
                        return a
            if good:
                for a in [Action.BET_HALF, Action.CALL]:
                    if a in actions:
                        return a
            if playable:
                if Action.CALL in actions:
                    return Action.CALL
                if Action.CHECK in actions:
                    return Action.CHECK
            if Action.CHECK in actions:
                return Action.CHECK
            return Action.FOLD
        else:
            board_ranks = [c // 4 for c in state.board]
            paired_board = r0 in board_ranks or r1 in board_ranks
            over_pair = pair and r0 > max(board_ranks)
            top_pair = max(r0, r1) == max(board_ranks) and (r0 in board_ranks or r1 in board_ranks)

            if over_pair or (pair and paired_board):
                for a in [Action.BET_POT, Action.BET_HALF]:
                    if a in actions:
                        return a
            if top_pair or paired_board:
                for a in [Action.BET_HALF, Action.CALL]:
                    if a in actions:
                        return a
                if Action.CHECK in actions:
                    return Action.CHECK
            if high >= 11:
                if Action.CHECK in actions:
                    return Action.CHECK
                if Action.CALL in actions:
                    return Action.CALL
            if Action.CHECK in actions:
                return Action.CHECK
            return Action.FOLD


class CFRAgent:
    """Agent that plays according to a trained CFR strategy.

    Looks up the blueprint strategy from training. If the exact info set
    isn't found (abstraction mismatch), falls back to uniform random.
    """

    def __init__(self, trainer, bucket_fn=None):
        self.trainer = trainer
        self.bucket_fn = bucket_fn

    def act(self, state: HoldemState, player: int) -> Action:
        actions = state.get_actions()
        if not actions:
            return Action.FOLD

        key = state.info_set_key(player, self.bucket_fn)
        result = self.trainer.get_strategy(key)

        if result is None:
            return random.choice(actions)

        strategy, _ = result
        n = min(len(strategy), len(actions))
        probs = strategy[:n].copy()

        probs = np.maximum(probs, 0)
        total = probs.sum()
        if total > 0:
            probs = probs / total
        else:
            probs = np.ones(n) / n

        idx = np.random.choice(n, p=probs)
        return actions[idx]
