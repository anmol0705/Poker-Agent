"""Tests for CFR implementation."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from src.cfr import InfoSetData, CFRTrainer, MCCFRTrainer
from src import leduc
from src.leduc import deal_leduc


class TestInfoSetData:
    def test_uniform_default(self):
        info = InfoSetData(3)
        strat = info.current_strategy()
        np.testing.assert_allclose(strat, [1/3, 1/3, 1/3])

    def test_regret_matching(self):
        info = InfoSetData(3)
        info.regret_sum = np.array([10.0, 5.0, 0.0])
        strat = info.current_strategy()
        np.testing.assert_allclose(strat, [10/15, 5/15, 0.0])

    def test_negative_regrets_ignored(self):
        info = InfoSetData(3)
        info.regret_sum = np.array([-5.0, 10.0, 5.0])
        strat = info.current_strategy()
        np.testing.assert_allclose(strat, [0.0, 10/15, 5/15])

    def test_average_strategy(self):
        info = InfoSetData(2)
        info.strategy_sum = np.array([100.0, 300.0])
        avg = info.average_strategy()
        np.testing.assert_allclose(avg, [0.25, 0.75])


class TestVanillaCFR:
    def test_converges_on_leduc(self):
        """Vanilla CFR should reach exploitability < 0.1 within 200 iterations on Leduc."""
        trainer = CFRTrainer()
        for _ in range(200):
            trainer.train_iteration(leduc)
        exploit = trainer.compute_exploitability(leduc)
        assert exploit < 0.1, f"Exploitability {exploit} >= 0.1 after 200 iterations"

    def test_info_sets_populated(self):
        trainer = CFRTrainer()
        trainer.train_iteration(leduc)
        assert len(trainer.info_sets) > 0

    def test_strategies_are_valid(self):
        trainer = CFRTrainer()
        for _ in range(10):
            trainer.train_iteration(leduc)
        for key, info in trainer.info_sets.items():
            strat = info.average_strategy()
            assert abs(strat.sum() - 1.0) < 1e-6, f"Strategy for {key} doesn't sum to 1"
            assert np.all(strat >= 0), f"Negative probability in strategy for {key}"


class TestMCCFR:
    def test_runs_without_error(self):
        trainer = MCCFRTrainer()
        for _ in range(100):
            trainer.train_iteration(deal_leduc)
        assert len(trainer.info_sets) > 0

    def test_strategies_valid(self):
        trainer = MCCFRTrainer()
        for _ in range(100):
            trainer.train_iteration(deal_leduc)
        for key, info in trainer.info_sets.items():
            strat = info.average_strategy()
            assert abs(strat.sum() - 1.0) < 1e-6
            assert np.all(strat >= 0)

    def test_lcfr_discount_applies(self):
        trainer = MCCFRTrainer(use_lcfr=True)
        for _ in range(1100):
            trainer.train_iteration(deal_leduc)
        for info in trainer.info_sets.values():
            assert np.all(np.isfinite(info.regret_sum))
            assert np.all(np.isfinite(info.strategy_sum))

    def test_no_lcfr_flag(self):
        trainer = MCCFRTrainer(use_lcfr=False)
        for _ in range(100):
            trainer.train_iteration(deal_leduc)
        assert len(trainer.info_sets) > 0
