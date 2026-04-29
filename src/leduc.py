"""
Leduc Hold'em — a simplified poker game for verifying CFR correctness.

Rules:
- 6-card deck: Jack, Queen, King in 2 suits
- 2 players, ante of 1 each
- Round 1 (preflop): each player dealt 1 card, betting round (max 2 raises of size 2)
- Round 2 (flop): 1 community card revealed, betting round (max 2 raises of size 4)
- Showdown: pair (hole == board) beats high card; else highest card wins
"""

from enum import IntEnum
from typing import Optional
import random


class Card(IntEnum):
    J1 = 0
    J2 = 1
    Q1 = 2
    Q2 = 3
    K1 = 4
    K2 = 5


RANK = {Card.J1: 0, Card.J2: 0, Card.Q1: 1, Card.Q2: 1, Card.K1: 2, Card.K2: 2}
RANK_NAME = {0: "J", 1: "Q", 2: "K"}
NUM_CARDS = 6


class Action(IntEnum):
    FOLD = 0
    CHECK = 1
    CALL = 2
    RAISE = 3


CHANCE = -1


class LeducGame:
    """Full game state for Leduc Hold'em, immutable-style for tree traversal."""

    ANTE = 1
    BET_SIZES = [2, 4]  # round 1 bet = 2, round 2 bet = 4
    MAX_RAISES_PER_ROUND = 2

    def __init__(self):
        self.cards: list[int] = []  # [p0_card, p1_card, board_card]
        self.history: list[Action] = []
        self.round = 0  # 0 = preflop, 1 = flop
        self.round_raises = 0
        self.player_bets = [self.ANTE, self.ANTE]  # total chips committed
        self.current_player = 0
        self.round_actions = 0  # actions taken this round

    def clone(self) -> "LeducGame":
        g = LeducGame()
        g.cards = self.cards.copy()
        g.history = self.history.copy()
        g.round = self.round
        g.round_raises = self.round_raises
        g.player_bets = self.player_bets.copy()
        g.current_player = self.current_player
        g.round_actions = self.round_actions
        return g

    def is_terminal(self) -> bool:
        if not self.history:
            return False
        last = self.history[-1]
        if last == Action.FOLD:
            return True
        if self.round == 1 and self._round_over():
            return True
        return False

    def _round_over(self) -> bool:
        if self.round_actions < 2:
            return False
        last = self.history[-1]
        if last == Action.CHECK:
            prev = self.history[-2] if len(self.history) >= 2 else None
            if prev == Action.CHECK:
                return True
        if last == Action.CALL:
            return True
        return False

    def terminal_payoff(self, player: int) -> float:
        """Returns payoff for `player` at a terminal node."""
        assert self.is_terminal()
        if self.history[-1] == Action.FOLD:
            folder = self.current_player
            if folder == player:
                return -self.player_bets[player]
            else:
                return self.player_bets[1 - player]

        # Showdown
        p0_rank = RANK[self.cards[0]]
        p1_rank = RANK[self.cards[1]]
        board_rank = RANK[self.cards[2]]

        p0_pair = p0_rank == board_rank
        p1_pair = p1_rank == board_rank

        if p0_pair and not p1_pair:
            winner = 0
        elif p1_pair and not p0_pair:
            winner = 1
        elif p0_rank > p1_rank:
            winner = 0
        elif p1_rank > p0_rank:
            winner = 1
        else:
            winner = -1  # tie

        if winner == -1:
            return 0.0
        elif winner == player:
            return float(self.player_bets[1 - player])
        else:
            return float(-self.player_bets[player])

    def get_actions(self) -> list[Action]:
        if self.is_terminal():
            return []
        actions = []
        if self.round_actions == 0:
            actions = [Action.CHECK, Action.RAISE]
        else:
            last = self.history[-1]
            if last == Action.CHECK:
                actions = [Action.CHECK, Action.RAISE]
            elif last == Action.RAISE:
                actions = [Action.FOLD, Action.CALL]
                if self.round_raises < self.MAX_RAISES_PER_ROUND:
                    actions.append(Action.RAISE)
        return actions

    def apply_action(self, action: Action) -> "LeducGame":
        g = self.clone()
        g.history.append(action)
        g.round_actions += 1

        if action == Action.RAISE:
            bet_size = self.BET_SIZES[self.round]
            other = 1 - self.current_player
            g.player_bets[self.current_player] = g.player_bets[other] + bet_size
            g.round_raises += 1
        elif action == Action.CALL:
            other = 1 - self.current_player
            g.player_bets[self.current_player] = g.player_bets[other]

        if not g.is_terminal() and g._round_over():
            g.round = 1
            g.round_raises = 0
            g.round_actions = 0
            g.current_player = 0
        else:
            if not g.is_terminal():
                g.current_player = 1 - self.current_player

        return g

    def info_set_key(self, player: int) -> str:
        """Information set key: what the player can see."""
        card_rank = RANK_NAME[RANK[self.cards[player]]]
        board_str = ""
        if self.round == 1 and len(self.cards) > 2:
            board_str = RANK_NAME[RANK[self.cards[2]]]

        action_str = "|".join(
            ["f", "k", "c", "r"][a] for a in self.history
        )
        return f"{card_rank}:{board_str}:{action_str}"


def deal_leduc() -> LeducGame:
    """Deal a fresh Leduc game with random cards."""
    deck = list(range(NUM_CARDS))
    random.shuffle(deck)
    g = LeducGame()
    g.cards = [deck[0], deck[1], deck[2]]
    return g


def all_deals():
    """Yield all possible (p0_card, p1_card, board_card) permutations."""
    for c0 in range(NUM_CARDS):
        for c1 in range(NUM_CARDS):
            if c1 == c0:
                continue
            for c2 in range(NUM_CARDS):
                if c2 == c0 or c2 == c1:
                    continue
                yield (c0, c1, c2)
