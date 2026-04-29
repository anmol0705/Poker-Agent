#!/usr/bin/env python3
"""Parallel MCCFR training using independent workers that merge at the end.

Each worker runs a full independent MCCFR trainer. Since all workers converge
toward the same Nash equilibrium, we merge their regret/strategy sums at the end.
This is mathematically equivalent to running N times as many iterations sequentially.
"""

import sys
import os
import time
import logging
import argparse
import pickle
import numpy as np
from multiprocessing import Process, Queue

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cfr import MCCFRTrainer, InfoSetData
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


def worker_train(worker_id: int, iterations: int, save_path: str):
    """Independent worker: train MCCFR and save to disk."""
    trainer = MCCFRTrainer(info_set_fn=holdem_info_set_fn, use_lcfr=True)
    start = time.time()

    for i in range(1, iterations + 1):
        trainer.train_iteration(deal_holdem)
        if i % 50000 == 0:
            elapsed = time.time() - start
            speed = i / elapsed
            print(
                f"  Worker {worker_id}: {i:,}/{iterations:,} iters | "
                f"{len(trainer.info_sets):,} info sets | {speed:.0f} it/s",
                flush=True,
            )

    trainer.save(save_path)
    elapsed = time.time() - start
    print(
        f"  Worker {worker_id} done: {iterations:,} iters in {elapsed:.0f}s "
        f"({iterations/elapsed:.0f} it/s), {len(trainer.info_sets):,} info sets",
        flush=True,
    )


def merge_trainers(paths: list[str], output_path: str):
    """Merge multiple independently trained MCCFR models."""
    logger.info(f"Merging {len(paths)} trained models...")

    merged = MCCFRTrainer(info_set_fn=holdem_info_set_fn, use_lcfr=True)
    total_iters = 0

    for path in paths:
        with open(path, "rb") as f:
            data = pickle.load(f)

        info_sets = data["info_sets"]
        total_iters += data["iterations"]

        for key, info in info_sets.items():
            if key not in merged.info_sets:
                merged.info_sets[key] = InfoSetData(info.num_actions)
            m = merged.info_sets[key]
            if m.num_actions == info.num_actions:
                m.regret_sum += info.regret_sum
                m.strategy_sum += info.strategy_sum

        logger.info(f"  Merged {path}: {len(info_sets):,} info sets, {data['iterations']} iters")

    merged.iterations = total_iters
    merged.save(output_path)
    logger.info(
        f"Merged model: {len(merged.info_sets):,} info sets, "
        f"{merged.iterations:,} total iterations"
    )
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=500000,
                        help="Total iterations (split across workers)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-path", type=str, default="checkpoints/holdem_mccfr_v2.pkl")
    args = parser.parse_args()

    os.makedirs("logs", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    iters_per_worker = args.iterations // args.workers
    worker_paths = [f"checkpoints/_worker_{i}.pkl" for i in range(args.workers)]

    logger.info(
        f"Parallel MCCFR: {args.iterations:,} total iters, "
        f"{args.workers} workers x {iters_per_worker:,} each"
    )

    start = time.time()

    # Launch all workers
    processes = []
    for i in range(args.workers):
        p = Process(target=worker_train, args=(i, iters_per_worker, worker_paths[i]))
        p.start()
        processes.append(p)
        logger.info(f"  Started worker {i} (PID {p.pid})")

    # Wait for all workers
    for p in processes:
        p.join()

    train_time = time.time() - start
    logger.info(f"All workers complete in {train_time:.0f}s")

    # Merge results
    merge_trainers(worker_paths, args.save_path)

    # Cleanup worker files
    for path in worker_paths:
        if os.path.exists(path):
            os.remove(path)

    total_time = time.time() - start
    logger.info(
        f"Total time: {total_time:.0f}s | "
        f"Effective speed: {args.iterations/total_time:.0f} it/s"
    )


if __name__ == "__main__":
    main()
