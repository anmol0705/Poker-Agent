#!/usr/bin/env python3
"""Train MCCFR on abstracted NLHE."""

import sys
import os
import time
import logging
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cfr import MCCFRTrainer
from src.holdem import deal_holdem
from src.abstraction import get_bucket

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/train_holdem.log"),
    ],
)
logger = logging.getLogger(__name__)


def holdem_info_set_fn(game, player):
    return game.info_set_key(player, bucket_fn=get_bucket)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--log-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=25000)
    parser.add_argument("--save-path", type=str, default="checkpoints/holdem_mccfr.pkl")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    use_wandb = not args.no_wandb
    if use_wandb:
        try:
            import wandb
            wandb.init(project="poker-mind", name="holdem-mccfr", config=vars(args))
        except Exception as e:
            logger.warning(f"wandb init failed: {e}, continuing without wandb")
            use_wandb = False

    if args.resume:
        trainer = MCCFRTrainer.load(args.resume)
        trainer._info_set_fn = holdem_info_set_fn
        logger.info(f"Resumed from {args.resume} at iteration {trainer.iterations}")
    else:
        trainer = MCCFRTrainer(info_set_fn=holdem_info_set_fn)

    start = time.time()
    start_iter = trainer.iterations

    logger.info(f"Starting NLHE MCCFR training for {args.iterations} iterations")

    for i in range(1, args.iterations + 1):
        trainer.train_iteration(deal_holdem)
        current_iter = start_iter + i

        if i % args.log_every == 0:
            elapsed = time.time() - start
            iters_per_sec = i / elapsed
            logger.info(
                f"Iter {current_iter:7d} | Info sets: {len(trainer.info_sets):,} | "
                f"Speed: {iters_per_sec:.0f} it/s | Time: {elapsed:.0f}s"
            )
            if use_wandb:
                import wandb
                wandb.log({
                    "iteration": current_iter,
                    "info_sets": len(trainer.info_sets),
                    "iters_per_sec": iters_per_sec,
                })

        if i % args.save_every == 0:
            trainer.save(args.save_path)
            logger.info(f"Checkpoint saved to {args.save_path}")

    trainer.save(args.save_path)
    elapsed = time.time() - start
    logger.info(
        f"Training complete. {args.iterations} iterations in {elapsed:.0f}s. "
        f"{len(trainer.info_sets):,} info sets."
    )

    if use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
