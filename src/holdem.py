"""
No-Limit Texas Hold'em game engine for CFR training.

Heads-up (2 player) with abstracted bet sizes:
- FOLD, CHECK, CALL
- BET/RAISE: half-pot, pot, all-in

4 streets: preflop, flop, turn, river.
"""

import random
from enum import IntEnum
from typing import Optional

from src.card_utils import NUM_CARDS, full_deck, card_str


class Street(IntEnum):
    PREFLOP = 0
    FLOP = 1
    TURN = 2
    RIVER = 3


class Action(IntEnum):
    FOLD = 0
    CHECK = 1
    CALL = 2
    BET_HALF = 3    # half pot
    BET_POT = 4     # pot
    ALL_IN = 5
    BET_MIN = 6     # min raise (1 BB or last raise size)

ACTION_NAMES = ["fold", "check", "call", "half-pot", "pot", "all-in", "min-raise"]

SMALL_BLIND = 1
BIG_BLIND = 2
STARTING_STACK = 200  # 100 BB


class HoldemState:
    """Game state for heads-up NLHE."""

    def __init__(self, stacks: Optional[list[int]] = None):
        self.stacks = list(stacks) if stacks else [STARTING_STACK, STARTING_STACK]
        self.hole_cards: list[list[int]] = [[], []]  # [p0_cards, p1_cards]
        self.board: list[int] = []
        self.deck: list[int] = []

        self.street = Street.PREFLOP
        self.bets = [0, 0]  # current street bets
        self.pot = 0  # pot from previous streets
        self.current_player = 0
        self.history: list[tuple[int, Action]] = []
        self.street_actions = 0
        self.num_raises_this_street = 0
        self.max_raises_per_street = 4
        self.is_allin = [False, False]
        self.has_acted_this_street = [False, False]

    def clone(self) -> "HoldemState":
        s = HoldemState()
        s.stacks = self.stacks.copy()
        s.hole_cards = [h.copy() for h in self.hole_cards]
        s.board = self.board.copy()
        s.deck = self.deck.copy()
        s.street = self.street
        s.bets = self.bets.copy()
        s.pot = self.pot
        s.current_player = self.current_player
        s.history = self.history.copy()
        s.street_actions = self.street_actions
        s.num_raises_this_street = self.num_raises_this_street
        s.max_raises_per_street = self.max_raises_per_street
        s.is_allin = self.is_allin.copy()
        s.has_acted_this_street = self.has_acted_this_street.copy()
        return s

    @property
    def total_pot(self) -> int:
        return self.pot + self.bets[0] + self.bets[1]

    @property
    def chips_to_call(self) -> int:
        return self.bets[1 - self.current_player] - self.bets[self.current_player]

    def is_terminal(self) -> bool:
        if self.history and self.history[-1][1] == Action.FOLD:
            return True
        if self.is_allin[0] and self.is_allin[1]:
            return True
        if (self.is_allin[0] or self.is_allin[1]) and self._street_over():
            return True
        if self.street == Street.RIVER and self._street_over():
            return True
        return False

    def _street_over(self) -> bool:
        if not self.has_acted_this_street[0] or not self.has_acted_this_street[1]:
            return False
        if self.bets[0] == self.bets[1]:
            return True
        return False

    def terminal_payoff(self, player: int) -> float:
        """Returns payoff for `player`. Positive = profit."""
        if self.history and self.history[-1][1] == Action.FOLD:
            folder = self.history[-1][0]
            if folder == player:
                return float(-(STARTING_STACK - self.stacks[player]))
            else:
                return float(STARTING_STACK - self.stacks[1 - player])

        # Showdown — need to deal remaining board cards
        board = self.board.copy()
        deck_idx = 0
        remaining_deck = self.deck.copy()
        while len(board) < 5:
            board.append(remaining_deck[deck_idx])
            deck_idx += 1

        from src.evaluator import evaluate_hand
        score0 = evaluate_hand(self.hole_cards[0], board)
        score1 = evaluate_hand(self.hole_cards[1], board)

        total = self.total_pot
        my_investment = STARTING_STACK - self.stacks[player]

        if score0 < score1:  # lower = better
            winner = 0
        elif score1 < score0:
            winner = 1
        else:
            # Tie — split pot
            return float(total / 2 - my_investment)

        if winner == player:
            return float(total - my_investment)
        else:
            return float(-my_investment)

    def get_actions(self) -> list[Action]:
        if self.is_terminal():
            return []

        p = self.current_player
        opp = 1 - p
        to_call = self.chips_to_call

        actions = []

        if to_call > 0:
            actions.append(Action.FOLD)
            if self.stacks[p] >= to_call:
                actions.append(Action.CALL)
        else:
            actions.append(Action.CHECK)

        if not self.is_allin[opp] and self.num_raises_this_street < self.max_raises_per_street:
            pot_after_call = self.total_pot + to_call
            remaining = self.stacks[p] - to_call

            if remaining > 0:
                min_raise = max(BIG_BLIND, to_call)
                half_pot = max(pot_after_call // 2, BIG_BLIND)
                pot_bet = max(pot_after_call, BIG_BLIND)

                if min_raise < half_pot and min_raise < remaining:
                    actions.append(Action.BET_MIN)
                if half_pot < remaining:
                    actions.append(Action.BET_HALF)
                if pot_bet < remaining:
                    actions.append(Action.BET_POT)
                actions.append(Action.ALL_IN)

        return actions

    def apply_action(self, action: Action) -> "HoldemState":
        s = self.clone()
        p = s.current_player
        opp = 1 - p

        s.history.append((p, action))
        s.has_acted_this_street[p] = True
        s.street_actions += 1

        if action == Action.FOLD:
            pass
        elif action == Action.CHECK:
            pass
        elif action == Action.CALL:
            call_amt = min(s.chips_to_call, s.stacks[p])
            s.stacks[p] -= call_amt
            s.bets[p] += call_amt
            if s.stacks[p] == 0:
                s.is_allin[p] = True
        elif action in (Action.BET_HALF, Action.BET_POT, Action.ALL_IN, Action.BET_MIN):
            to_call = s.chips_to_call
            s.stacks[p] -= to_call
            s.bets[p] += to_call

            if action == Action.ALL_IN:
                raise_amt = s.stacks[p]
            elif action == Action.BET_MIN:
                raise_amt = max(BIG_BLIND, to_call)
                raise_amt = min(raise_amt, s.stacks[p])
            else:
                pot_after_call = s.total_pot
                if action == Action.BET_HALF:
                    raise_amt = max(pot_after_call // 2, BIG_BLIND)
                else:
                    raise_amt = max(pot_after_call, BIG_BLIND)
                raise_amt = min(raise_amt, s.stacks[p])

            s.stacks[p] -= raise_amt
            s.bets[p] += raise_amt
            s.num_raises_this_street += 1
            if s.stacks[p] == 0:
                s.is_allin[p] = True

        # Check for street transition
        if not s.is_terminal() and s._street_over():
            s.pot += s.bets[0] + s.bets[1]
            s.bets = [0, 0]
            s.street = Street(s.street + 1)
            s.street_actions = 0
            s.num_raises_this_street = 0
            s.has_acted_this_street = [False, False]
            # Heads-up: BB (player 1) acts first postflop (OOP)
            s.current_player = 1

            # Deal community cards
            if s.street == Street.FLOP:
                for _ in range(3):
                    s.board.append(s.deck.pop())
            elif s.street in (Street.TURN, Street.RIVER):
                s.board.append(s.deck.pop())
        elif not s.is_terminal():
            s.current_player = opp

        return s

    def info_set_key(self, player: int, bucket_fn=None) -> str:
        """Information set key for the given player.

        If bucket_fn is provided, uses it to abstract the cards.
        Otherwise uses raw cards (only feasible for very small tests).
        """
        if bucket_fn:
            card_bucket = bucket_fn(self.hole_cards[player], self.board)
        else:
            card_bucket = f"{sorted(self.hole_cards[player])}|{sorted(self.board)}"

        action_str = ",".join(
            f"{p}{a.value}" for p, a in self.history
        )
        return f"{self.street.value}:{card_bucket}:{action_str}"


def deal_holdem(stacks: Optional[list[int]] = None) -> HoldemState:
    """Deal a fresh heads-up NLHE hand."""
    s = HoldemState(stacks)
    deck = full_deck()
    random.shuffle(deck)

    s.deck = deck
    s.hole_cards[0] = [deck.pop(), deck.pop()]
    s.hole_cards[1] = [deck.pop(), deck.pop()]

    # Post blinds: P0 = small blind, P1 = big blind
    sb = min(SMALL_BLIND, s.stacks[0])
    bb = min(BIG_BLIND, s.stacks[1])
    s.stacks[0] -= sb
    s.bets[0] = sb
    s.stacks[1] -= bb
    s.bets[1] = bb
    s.current_player = 0  # SB acts first preflop
    s.has_acted_this_street = [False, False]

    return s
