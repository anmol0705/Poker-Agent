#!/usr/bin/env python3
"""Train CFR on Leduc Hold'em and verify convergence to Nash equilibrium."""

import sys
import os
import time
import logging
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cfr import CFRTrainer
from src import leduc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/train_leduc.log"),
    ],
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-path", type=str, default="checkpoints/leduc_cfr.pkl")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(project="poker-mind", name="leduc-cfr", config=vars(args))
        except Exception as e:
            logger.warning(f"wandb init failed: {e}, continuing without wandb")
            use_wandb = False

    trainer = CFRTrainer()
    exploitabilities = []
    start = time.time()

    logger.info(f"Starting Leduc CFR training for {args.iterations} iterations")

    for i in range(1, args.iterations + 1):
        trainer.train_iteration(leduc)

        if i % args.eval_every == 0 or i == 1:
            exploit = trainer.compute_exploitability(leduc)
            elapsed = time.time() - start
            exploitabilities.append((i, exploit))
            logger.info(
                f"Iter {i:5d} | Exploitability: {exploit:.6f} | "
                f"Info sets: {len(trainer.info_sets)} | Time: {elapsed:.1f}s"
            )
            if use_wandb:
                import wandb
                wandb.log({"iteration": i, "exploitability": exploit, "info_sets": len(trainer.info_sets)})

    final_exploit = trainer.compute_exploitability(leduc)
    logger.info(f"Final exploitability: {final_exploit:.6f}")
    logger.info(f"Target: < 0.1 | {'PASS' if final_exploit < 0.1 else 'FAIL'}")

    trainer.save(args.save_path)

    # Save exploitability plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        iters, exploits = zip(*exploitabilities)
        plt.figure(figsize=(10, 6))
        plt.plot(iters, exploits, "b-", linewidth=2)
        plt.xlabel("Iteration", fontsize=14)
        plt.ylabel("Exploitability", fontsize=14)
        plt.title("Leduc Hold'em CFR Convergence", fontsize=16)
        plt.yscale("log")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("assets/leduc_exploitability.png", dpi=150)
        logger.info("Saved exploitability plot to assets/leduc_exploitability.png")
    except Exception as e:
        logger.warning(f"Could not save plot: {e}")

    # Print some example strategies
    logger.info("\n=== Example Strategies (Average) ===")
    example_keys = ["K::r", "Q::r", "J::r", "K::k", "Q::k", "J::k"]
    for key in example_keys:
        if key in trainer.info_sets:
            info = trainer.info_sets[key]
            strat = info.average_strategy()
            actions = ["fold", "check", "call", "raise"][:info.num_actions]
            strat_str = " | ".join(f"{a}: {p:.3f}" for a, p in zip(actions, strat))
            logger.info(f"  {key:12s} -> {strat_str}")

    if use_wandb:
        import wandb
        wandb.finish()

    return final_exploit


if __name__ == "__main__":
    main()
