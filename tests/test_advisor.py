"""Tests for advisor API and abstraction."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluator import equity_monte_carlo
from src.card_utils import parse_cards
from src.abstraction import (
    get_bucket, preflop_bucket, preflop_hand_type,
    _draw_potential, _ehs2, _fast_hand_strength,
)


class TestAbstraction:
    def test_preflop_hand_types(self):
        assert preflop_hand_type(parse_cards("AhAs")) == "AA"
        assert preflop_hand_type(parse_cards("AhKh")) == "AKs"
        assert preflop_hand_type(parse_cards("AhKd")) == "AKo"
        assert preflop_hand_type(parse_cards("2h3h")) == "32s"

    def test_preflop_buckets_ordered(self):
        aa = preflop_bucket(parse_cards("AhAs"))
        kk = preflop_bucket(parse_cards("KhKs"))
        low = preflop_bucket(parse_cards("2h3d"))
        assert aa >= kk >= low

    def test_get_bucket_preflop(self):
        b = get_bucket(parse_cards("AhKs"), [])
        assert 0 <= b < 15

    def test_get_bucket_flop(self):
        b = get_bucket(parse_cards("AhKs"), parse_cards("QhJhTh"))
        assert 100 <= b < 115

    def test_get_bucket_turn(self):
        b = get_bucket(parse_cards("AhKs"), parse_cards("QhJhTh2c"))
        assert 200 <= b < 215

    def test_get_bucket_river(self):
        b = get_bucket(parse_cards("AhKs"), parse_cards("QhJhTh2c3d"))
        assert 300 <= b < 315


class TestEquity:
    def test_aces_high_equity(self):
        eq = equity_monte_carlo(parse_cards("AhAd"), [], num_simulations=1000)
        assert eq > 0.7

    def test_trash_low_equity(self):
        eq = equity_monte_carlo(parse_cards("2h7d"), [], num_simulations=1000)
        assert eq < 0.5

    def test_equity_bounds(self):
        eq = equity_monte_carlo(parse_cards("KhQh"), parse_cards("JhTh9h"), num_simulations=1000)
        assert 0.0 <= eq <= 1.0

    def test_response_time(self):
        import time
        start = time.time()
        equity_monte_carlo(parse_cards("AhKs"), parse_cards("QhJhTh"), num_simulations=2000)
        elapsed = time.time() - start
        assert elapsed < 1.0, f"Equity calculation took {elapsed:.2f}s (target: < 1s)"


class TestDrawPotential:
    def test_flush_draw_detected(self):
        hole = parse_cards("AhKh")
        board = parse_cards("2h5h9c")
        dp = _draw_potential(hole, board)
        assert dp >= 0.15, f"Flush draw should have high potential, got {dp}"

    def test_no_draw(self):
        hole = parse_cards("2c7d")
        board = parse_cards("AhKs9c")
        dp = _draw_potential(hole, board)
        assert dp < 0.10, f"No draw should have low potential, got {dp}"

    def test_straight_draw_detected(self):
        hole = parse_cards("JdTc")
        board = parse_cards("9h8d2c")
        dp = _draw_potential(hole, board)
        assert dp >= 0.10, f"OESD should have draw potential, got {dp}"


class TestEHS2:
    def test_flush_draw_higher_than_raw(self):
        hole = parse_cards("AhKh")
        board = parse_cards("2h5h9c")
        hs = _fast_hand_strength(hole, board)
        ehs2 = _ehs2(hole, board)
        assert ehs2 > hs, f"EHS2 ({ehs2}) should exceed raw strength ({hs}) with flush draw"

    def test_river_equals_raw(self):
        hole = parse_cards("AhKs")
        board = parse_cards("QhJhTh2c3d")
        hs = _fast_hand_strength(hole, board)
        ehs2 = _ehs2(hole, board)
        assert abs(ehs2 - hs) < 0.01, f"River EHS2 ({ehs2}) should equal raw strength ({hs})"

    def test_ehs2_bounds(self):
        hole = parse_cards("AhAd")
        board = parse_cards("2c3d5s")
        ehs2 = _ehs2(hole, board)
        assert 0.0 <= ehs2 <= 1.0
