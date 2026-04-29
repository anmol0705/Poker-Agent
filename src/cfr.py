"""
Monte Carlo Counterfactual Regret Minimization (MCCFR).

Implements:
1. Vanilla CFR (full tree traversal) — used for Leduc to get exact exploitability
2. External sampling MCCFR — used for NLHE where the tree is too large

Based on:
- Zinkevich et al. (2007) "Regret Minimization in Games with Incomplete Information"
- Lanctot et al. (2009) "Monte Carlo Sampling for Regret Minimization in Extensive Games"
"""

import os
import numpy as np
from collections import defaultdict
from typing import Optional
import pickle
import logging

logger = logging.getLogger(__name__)


class InfoSetData:
    """Stores regret sums and strategy sums for one information set."""

    __slots__ = ["regret_sum", "strategy_sum", "num_actions"]

    def __init__(self, num_actions: int):
        self.num_actions = num_actions
        self.regret_sum = np.zeros(num_actions, dtype=np.float64)
        self.strategy_sum = np.zeros(num_actions, dtype=np.float64)

    def current_strategy(self) -> np.ndarray:
        """Regret-matching: positive regrets normalized to a probability distribution."""
        positive = np.maximum(self.regret_sum, 0)
        total = positive.sum()
        if total > 0:
            return positive / total
        return np.ones(self.num_actions, dtype=np.float64) / self.num_actions

    def average_strategy(self) -> np.ndarray:
        """The average strategy over all iterations — converges to Nash equilibrium."""
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return np.ones(self.num_actions, dtype=np.float64) / self.num_actions


class CFRTrainer:
    """Vanilla CFR trainer for small games (Leduc)."""

    def __init__(self):
        self.info_sets: dict[str, InfoSetData] = {}
        self.iterations = 0

    def get_info_set(self, key: str, num_actions: int) -> InfoSetData:
        if key not in self.info_sets:
            self.info_sets[key] = InfoSetData(num_actions)
        return self.info_sets[key]

    def train_iteration(self, game_module):
        """Run one full iteration of vanilla CFR over all possible deals."""
        from src.leduc import all_deals, LeducGame

        total_util = 0.0
        deals = list(all_deals())
        for cards in deals:
            g = LeducGame()
            g.cards = list(cards)
            for traverser in [0, 1]:
                total_util += self._cfr(g, traverser, 1.0, 1.0)
        self.iterations += 1
        return total_util / len(deals)

    def _cfr(self, game, traverser: int, pi_0: float, pi_1: float) -> float:
        if game.is_terminal():
            return game.terminal_payoff(traverser)

        player = game.current_player
        actions = game.get_actions()
        num_actions = len(actions)
        key = game.info_set_key(player)
        info = self.get_info_set(key, num_actions)
        strategy = info.current_strategy()

        action_utils = np.zeros(num_actions, dtype=np.float64)
        node_util = 0.0

        for i, action in enumerate(actions):
            next_game = game.apply_action(action)
            if player == 0:
                action_utils[i] = self._cfr(next_game, traverser, pi_0 * strategy[i], pi_1)
            else:
                action_utils[i] = self._cfr(next_game, traverser, pi_0, pi_1 * strategy[i])
            node_util += strategy[i] * action_utils[i]

        if player == traverser:
            pi_opponent = pi_1 if player == 0 else pi_0
            pi_self = pi_0 if player == 0 else pi_1
            for i in range(num_actions):
                info.regret_sum[i] += pi_opponent * (action_utils[i] - node_util)
                info.strategy_sum[i] += pi_self * strategy[i]

        return node_util

    def compute_exploitability(self, game_module) -> float:
        """Compute exploitability using info-set-constrained best response.

        For each BR player:
        1. Traverse all deals, accumulating counterfactual values per action
           at each BR info set (weighted by opponent reach probability)
        2. At each BR info set, pick the action with highest total CF value
        3. Re-traverse to compute actual BR EV using those fixed actions
        """
        from src.leduc import all_deals, LeducGame

        deals = list(all_deals())
        n_deals = len(deals)
        exploit = 0.0

        for br_player in [0, 1]:
            # Pass 1: collect counterfactual action values per BR info set
            info_set_action_cfvs: dict[str, list[float]] = {}

            for cards in deals:
                g = LeducGame()
                g.cards = list(cards)
                self._br_collect_cfvs(g, br_player, 1.0, info_set_action_cfvs)

            # Build BR policy: pick best action per info set
            br_policy: dict[str, int] = {}
            for key, cfvs in info_set_action_cfvs.items():
                br_policy[key] = int(np.argmax(cfvs))

            # Pass 2: compute actual BR EV using fixed policy
            total_val = 0.0
            for cards in deals:
                g = LeducGame()
                g.cards = list(cards)
                total_val += self._br_eval(g, br_player, br_policy)

            exploit += total_val / n_deals

        return exploit / 2.0

    def _br_collect_cfvs(self, game, br_player: int, opp_reach: float,
                         action_cfvs: dict) -> float:
        """Traverse game tree, accumulating counterfactual action values at BR info sets.

        Returns the value at this node assuming BR plays per-deal optimally
        (used as a heuristic for the traversal — the actual BR value comes from pass 2).
        """
        if game.is_terminal():
            return game.terminal_payoff(br_player)

        player = game.current_player
        actions = game.get_actions()
        num_actions = len(actions)

        if player != br_player:
            key = game.info_set_key(player)
            info = self.get_info_set(key, num_actions)
            strategy = info.average_strategy()
            val = 0.0
            for i, action in enumerate(actions):
                if strategy[i] > 0:
                    val += strategy[i] * self._br_collect_cfvs(
                        game.apply_action(action), br_player,
                        opp_reach * strategy[i], action_cfvs
                    )
            return val
        else:
            key = game.info_set_key(player)
            if key not in action_cfvs:
                action_cfvs[key] = [0.0] * num_actions

            child_vals = []
            for i, action in enumerate(actions):
                v = self._br_collect_cfvs(
                    game.apply_action(action), br_player,
                    opp_reach, action_cfvs
                )
                action_cfvs[key][i] += opp_reach * v
                child_vals.append(v)

            return max(child_vals)

    def _br_eval(self, game, br_player: int, br_policy: dict) -> float:
        """Evaluate BR EV using a fixed BR policy."""
        if game.is_terminal():
            return game.terminal_payoff(br_player)

        player = game.current_player
        actions = game.get_actions()
        num_actions = len(actions)

        if player == br_player:
            key = game.info_set_key(player)
            if key in br_policy:
                a_idx = br_policy[key]
                return self._br_eval(game.apply_action(actions[a_idx]), br_player, br_policy)
            return max(
                self._br_eval(game.apply_action(a), br_player, br_policy)
                for a in actions
            )
        else:
            key = game.info_set_key(player)
            info = self.get_info_set(key, num_actions)
            strategy = info.average_strategy()
            val = 0.0
            for i, action in enumerate(actions):
                if strategy[i] > 0:
                    val += strategy[i] * self._br_eval(
                        game.apply_action(action), br_player, br_policy
                    )
            return val

    def get_strategy(self, info_set_key: str) -> Optional[tuple[np.ndarray, list]]:
        """Get the average strategy for an info set. Returns (probs, action_names) or None."""
        if info_set_key not in self.info_sets:
            return None
        info = self.info_sets[info_set_key]
        return info.average_strategy(), None

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump({
                "info_sets": self.info_sets,
                "iterations": self.iterations,
            }, f)
        logger.info(f"Saved CFR trainer to {path} ({len(self.info_sets)} info sets)")

    @classmethod
    def load(cls, path: str) -> "CFRTrainer":
        with open(path, "rb") as f:
            data = pickle.load(f)
        trainer = cls()
        trainer.info_sets = data["info_sets"]
        trainer.iterations = data["iterations"]
        logger.info(f"Loaded CFR trainer from {path} ({len(trainer.info_sets)} info sets, {trainer.iterations} iters)")
        return trainer


class MCCFRTrainer:
    """External Sampling MCCFR for larger games.

    Supports Linear CFR discounting (LCFR) and regret-based pruning.
    """

    REGRET_PRUNE_THRESHOLD = -1_000_000
    PRUNE_AFTER_ITERS = 5000

    def __init__(self, info_set_fn=None, use_lcfr=True):
        """
        info_set_fn: optional function(game, player) -> str to compute info set keys.
                     If None, calls game.info_set_key(player).
        use_lcfr: enable Linear CFR discounting (weights recent iterations more).
        """
        self.info_sets: dict[str, InfoSetData] = {}
        self.iterations = 0
        self._info_set_fn = info_set_fn
        self.use_lcfr = use_lcfr
        self._lcfr_last: dict[str, int] = {}

    def _get_key(self, game, player: int) -> str:
        if self._info_set_fn:
            return self._info_set_fn(game, player)
        return game.info_set_key(player)

    def get_info_set(self, key: str, num_actions: int) -> InfoSetData:
        if key not in self.info_sets:
            self.info_sets[key] = InfoSetData(num_actions)
        return self.info_sets[key]

    def train_iteration(self, deal_fn, traverser: int = None):
        """One iteration of external sampling MCCFR.

        deal_fn: callable that returns a new game state with random cards dealt.
        traverser: which player to update (alternates if None).
        """
        if traverser is None:
            traverser = self.iterations % 2

        if self.use_lcfr and self.iterations > 0 and self.iterations % 1000 == 0:
            self._apply_lcfr_discount()

        game = deal_fn()
        use_pruning = (self.iterations > self.PRUNE_AFTER_ITERS and traverser == self.iterations % 2)
        util = self._external_cfr(game, traverser, use_pruning)
        self.iterations += 1
        return util

    def _apply_lcfr_discount(self):
        """Linear CFR: discount older regrets and strategy sums.

        At iteration t, multiply regrets by t/(t+1) and strategies by sqrt(t)/(sqrt(t)+1).
        This weights recent iterations more heavily, speeding convergence.
        """
        t = self.iterations
        regret_discount = t / (t + 1)
        strategy_discount = np.sqrt(t) / (np.sqrt(t) + 1)
        for info in self.info_sets.values():
            info.regret_sum *= regret_discount
            info.strategy_sum *= strategy_discount

    def _external_cfr(self, game, traverser: int, use_pruning: bool = False) -> float:
        if game.is_terminal():
            return game.terminal_payoff(traverser)

        player = game.current_player
        actions = game.get_actions()
        num_actions = len(actions)
        key = self._get_key(game, player)
        info = self.get_info_set(key, num_actions)
        strategy = info.current_strategy()

        if player != traverser:
            action_idx = np.random.choice(num_actions, p=strategy)
            next_game = game.apply_action(actions[action_idx])
            util = self._external_cfr(next_game, traverser, use_pruning)
            info.strategy_sum[action_idx] += 1.0
            return util
        else:
            action_utils = np.zeros(num_actions, dtype=np.float64)
            explored = np.ones(num_actions, dtype=bool)

            for i, action in enumerate(actions):
                if use_pruning and info.regret_sum[i] < self.REGRET_PRUNE_THRESHOLD:
                    explored[i] = False
                    continue
                next_game = game.apply_action(action)
                action_utils[i] = self._external_cfr(next_game, traverser, use_pruning)

            node_util = np.dot(strategy, action_utils)
            for i in range(num_actions):
                if explored[i]:
                    info.regret_sum[i] += action_utils[i] - node_util
            return node_util

    def get_strategy(self, info_set_key: str) -> Optional[tuple[np.ndarray, list]]:
        if info_set_key not in self.info_sets:
            return None
        info = self.info_sets[info_set_key]
        return info.average_strategy(), None

    def save(self, path: str):
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as f:
            pickle.dump({
                "info_sets": self.info_sets,
                "iterations": self.iterations,
            }, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        logger.info(f"Saved MCCFR trainer to {path} ({len(self.info_sets)} info sets)")

    @classmethod
    def load(cls, path: str) -> "MCCFRTrainer":
        with open(path, "rb") as f:
            data = pickle.load(f)
        trainer = cls()
        trainer.info_sets = data["info_sets"]
        trainer.iterations = data["iterations"]
        logger.info(f"Loaded MCCFR trainer from {path}")
        return trainer
