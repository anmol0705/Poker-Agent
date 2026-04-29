#!/usr/bin/env python3
"""Evaluate trained MCCFR agent against various opponents."""

import sys
import os
import logging
import argparse
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cfr import MCCFRTrainer
from src.holdem import deal_holdem, Action, STARTING_STACK, BIG_BLIND
from src.abstraction import get_bucket
from src.agents import RandomAgent, CallStation, TightAggressive, SimpleRuleBased, CFRAgent

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def play_hand(agent_0, agent_1):
    """Play one hand. Returns profit for player 0 in big blinds."""
    state = deal_holdem()
    max_actions = 100

    for _ in range(max_actions):
        if state.is_terminal():
            break
        p = state.current_player
        agent = agent_0 if p == 0 else agent_1
        action = agent.act(state, p)
        state = state.apply_action(action)

    if not state.is_terminal():
        return 0.0

    return state.terminal_payoff(0) / BIG_BLIND


def evaluate(agent_0, agent_1, num_hands: int = 20000, label: str = ""):
    """Evaluate agent_0 vs agent_1, alternating positions.

    Returns (bb_per_100, ci_95_half_width) — the 95% confidence interval
    is bb_per_100 +/- ci_95_half_width.
    """
    results = []

    for i in range(num_hands):
        if i % 2 == 0:
            bb = play_hand(agent_0, agent_1)
        else:
            bb = -play_hand(agent_1, agent_0)
        results.append(bb)

    mean_bb = sum(results) / num_hands
    bb_per_100 = mean_bb * 100

    variance = sum((r - mean_bb) ** 2 for r in results) / (num_hands - 1)
    std_err = math.sqrt(variance / num_hands) * 100
    ci_95 = 1.96 * std_err

    logger.info(
        f"{label}: {bb_per_100:+.1f} BB/100 "
        f"(95% CI: [{bb_per_100 - ci_95:+.1f}, {bb_per_100 + ci_95:+.1f}]) "
        f"over {num_hands} hands"
    )
    return bb_per_100, ci_95


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="checkpoints/holdem_mccfr.pkl")
    parser.add_argument("--num-hands", type=int, default=20000)
    args = parser.parse_args()

    trainer = MCCFRTrainer.load(args.model_path)
    cfr_agent = CFRAgent(trainer, bucket_fn=get_bucket)

    logger.info(f"Loaded model with {len(trainer.info_sets):,} info sets, {trainer.iterations} iterations")
    logger.info(f"Evaluating over {args.num_hands} hands per matchup...\n")

    results = {}

    results["vs_random"] = evaluate(
        cfr_agent, RandomAgent(), args.num_hands, "CFR vs Random"
    )

    results["vs_callstation"] = evaluate(
        cfr_agent, CallStation(), args.num_hands, "CFR vs Call Station"
    )

    results["vs_simple"] = evaluate(
        cfr_agent, SimpleRuleBased(), args.num_hands, "CFR vs Simple Rule-Based"
    )

    results["vs_tag"] = evaluate(
        cfr_agent, TightAggressive(), args.num_hands, "CFR vs Tight-Aggressive"
    )

    logger.info("\n=== RESULTS ===")
    for name, (bb100, ci) in results.items():
        sig = "***" if abs(bb100) > ci else ""
        logger.info(f"  {name:20s}: {bb100:+.1f} +/- {ci:.1f} BB/100  {sig}")

    r = results["vs_random"][0]
    s = results["vs_simple"][0]
    targets_met = r > 5 and s > 0
    logger.info(f"\n  All targets met: {'YES' if targets_met else 'NO'}")


if __name__ == "__main__":
    main()
