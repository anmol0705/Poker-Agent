"""FastAPI backend for the poker advisor."""

import os
import sys
import logging
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np

from src.cfr import MCCFRTrainer
from src.holdem import HoldemState, Action, ACTION_NAMES, Street, BIG_BLIND, deal_holdem
from src.abstraction import get_bucket, get_bucket_slow
from src.evaluator import equity_monte_carlo, hand_rank_string, evaluate_hand
from src.card_utils import parse_cards, card_str

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="PokerMind Advisor", version="2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

trainer: Optional[MCCFRTrainer] = None


def _find_model():
    for path in [
        os.environ.get("MODEL_PATH", ""),
        "checkpoints/holdem_mccfr.pkl",
    ]:
        if path and os.path.exists(path):
            return path
    return None


def load_model():
    global trainer
    if trainer is None:
        path = _find_model()
        if not path:
            logger.warning("No model found")
            return
        trainer = MCCFRTrainer.load(path)
        logger.info(f"Loaded model: {len(trainer.info_sets):,} info sets, {trainer.iterations} iterations")


@app.on_event("startup")
def startup():
    load_model()


class AdvisorRequest(BaseModel):
    hole_cards: str
    board: str = ""
    pot: int = 6
    to_call: int = 0
    stack: int = 200
    position: str = "IP"


class ActionRecommendation(BaseModel):
    action: str
    raise_amount: Optional[int] = None
    equity: float
    hand_strength_desc: str
    strategy: dict[str, float]
    expected_values: dict[str, float]
    reasoning: str


@app.post("/advise", response_model=ActionRecommendation)
def advise(req: AdvisorRequest):
    try:
        hole = parse_cards(req.hole_cards)
    except Exception:
        raise HTTPException(400, f"Invalid hole cards: {req.hole_cards}")

    try:
        board = parse_cards(req.board) if req.board else []
    except Exception:
        raise HTTPException(400, f"Invalid board: {req.board}")

    if len(hole) != 2:
        raise HTTPException(400, "Need exactly 2 hole cards")
    if len(board) not in (0, 3, 4, 5):
        raise HTTPException(400, "Board must have 0, 3, 4, or 5 cards")

    equity = equity_monte_carlo(hole, board, num_opponents=1, num_simulations=2000)

    hand_desc = "Preflop"
    if board:
        score = evaluate_hand(hole, board)
        hand_desc = hand_rank_string(score)

    strategy = _get_cfr_strategy(hole, board, req.to_call > 0)
    evs = _compute_evs(strategy, equity, req.pot, req.to_call, req.stack)
    best_action, raise_amount = _pick_best_action(strategy, evs, req.pot, req.stack)

    reasoning = _generate_reasoning(
        hole, board, equity, hand_desc, strategy, best_action, req.pot, req.to_call
    )

    return ActionRecommendation(
        action=best_action,
        raise_amount=raise_amount,
        equity=round(equity * 100, 1),
        hand_strength_desc=hand_desc,
        strategy={k: round(v * 100, 1) for k, v in strategy.items()},
        expected_values={k: round(v, 2) for k, v in evs.items()},
        reasoning=reasoning,
    )


def _get_cfr_strategy(hole: list[int], board: list[int], facing_bet: bool) -> dict[str, float]:
    if trainer is None:
        return _heuristic_strategy(hole, board, facing_bet)

    bucket = get_bucket(hole, board)
    street = len(board)
    street_idx = {0: 0, 3: 1, 4: 2, 5: 3}.get(street, 0)

    if facing_bet:
        action_names = ["fold", "call", "min-raise", "half-pot", "pot", "all-in"]
    else:
        action_names = ["check", "min-raise", "half-pot", "pot", "all-in"]

    key_prefix = f"{street_idx}:{bucket}:"
    for key, info in trainer.info_sets.items():
        if key.startswith(key_prefix):
            strat = info.average_strategy()
            n = min(info.num_actions, len(action_names))
            return dict(zip(action_names[:n], strat[:n].tolist()))

    return _heuristic_strategy(hole, board, facing_bet)


def _heuristic_strategy(hole: list[int], board: list[int], facing_bet: bool) -> dict[str, float]:
    equity = equity_monte_carlo(hole, board, num_opponents=1, num_simulations=500)
    if facing_bet:
        if equity > 0.75:
            return {"fold": 0.0, "call": 0.2, "half-pot": 0.3, "pot": 0.3, "all-in": 0.2}
        elif equity > 0.55:
            return {"fold": 0.1, "call": 0.5, "half-pot": 0.3, "pot": 0.1, "all-in": 0.0}
        elif equity > 0.35:
            return {"fold": 0.4, "call": 0.5, "half-pot": 0.1, "pot": 0.0, "all-in": 0.0}
        else:
            return {"fold": 0.85, "call": 0.1, "half-pot": 0.05, "pot": 0.0, "all-in": 0.0}
    else:
        if equity > 0.75:
            return {"check": 0.1, "half-pot": 0.3, "pot": 0.4, "all-in": 0.2}
        elif equity > 0.55:
            return {"check": 0.3, "half-pot": 0.4, "pot": 0.2, "all-in": 0.1}
        elif equity > 0.35:
            return {"check": 0.6, "half-pot": 0.3, "pot": 0.1, "all-in": 0.0}
        else:
            return {"check": 0.7, "half-pot": 0.2, "pot": 0.1, "all-in": 0.0}


def _compute_evs(strategy: dict, equity: float, pot: int, to_call: int, stack: int) -> dict[str, float]:
    evs = {}
    for action in strategy:
        if action == "fold":
            evs[action] = float(-to_call) if to_call > 0 else 0.0
        elif action == "check":
            evs[action] = equity * pot
        elif action == "call":
            evs[action] = equity * (pot + to_call) - (1 - equity) * to_call
        elif action == "min-raise":
            bet = max(2, to_call)
            evs[action] = equity * (pot + bet) - (1 - equity) * bet
        elif action == "half-pot":
            bet = pot // 2
            evs[action] = equity * (pot + bet) - (1 - equity) * bet
        elif action == "pot":
            evs[action] = equity * (pot + pot) - (1 - equity) * pot
        elif action == "all-in":
            evs[action] = equity * (pot + stack) - (1 - equity) * stack
    return evs


def _pick_best_action(strategy: dict, evs: dict, pot: int, stack: int) -> tuple[str, Optional[int]]:
    if not strategy:
        return "check", None
    best = max(strategy.items(), key=lambda x: x[1])
    action = best[0]
    raise_amount = None
    if action == "min-raise":
        raise_amount = 2
        action = "RAISE"
    elif action == "half-pot":
        raise_amount = pot // 2
        action = "RAISE"
    elif action == "pot":
        raise_amount = pot
        action = "RAISE"
    elif action == "all-in":
        raise_amount = stack
        action = "ALL-IN"
    else:
        action = action.upper()
    return action, raise_amount


def _generate_reasoning(hole, board, equity, hand_desc, strategy, best_action, pot, to_call) -> str:
    parts = []
    parts.append(f"Hand: {card_str(hole)} ({hand_desc})")
    if board:
        parts.append(f"Board: {card_str(board)}")
    parts.append(f"Equity vs random: {equity*100:.1f}%")

    top_actions = sorted(strategy.items(), key=lambda x: -x[1])[:3]
    mix_str = ", ".join(f"{a} {p*100:.0f}%" for a, p in top_actions if p > 0.01)
    parts.append(f"GTO mix: {mix_str}")

    if equity > 0.75:
        parts.append("Strong hand — value bet for maximum extraction")
    elif equity > 0.55:
        parts.append("Decent hand — thin value or pot control")
    elif equity > 0.35:
        parts.append("Marginal hand — check or small bet to control pot")
    else:
        if strategy.get("half-pot", 0) + strategy.get("pot", 0) > 0.2:
            parts.append("Weak hand but bluffing at GTO frequency")
        else:
            parts.append("Weak hand — check/fold is usually correct")

    return " | ".join(parts)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": trainer is not None,
        "info_sets": len(trainer.info_sets) if trainer else 0,
        "iterations": trainer.iterations if trainer else 0,
    }
