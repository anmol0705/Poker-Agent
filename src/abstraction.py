"""Card abstraction for NLHE via equity bucketing.

Preflop: 169 canonical hand types mapped to equity buckets.
Postflop: EHS2 (Expected Hand Strength Squared) for draw-aware bucketing.

EHS2 accounts for hand potential by evaluating not just current hand strength
but also the probability of improving on future streets. A flush draw with
low current strength but high potential gets a different bucket than a low
pair with no draw.
"""

import random
from src.card_utils import NUM_CARDS, RANKS

NUM_PREFLOP_BUCKETS = 15
NUM_FLOP_BUCKETS = 15
NUM_TURN_BUCKETS = 15
NUM_RIVER_BUCKETS = 15


def _rank(card: int) -> int:
    return card // 4


def _suit(card: int) -> int:
    return card % 4


def preflop_hand_type(hole_cards: list[int]) -> str:
    r0, r1 = _rank(hole_cards[0]), _rank(hole_cards[1])
    s0, s1 = _suit(hole_cards[0]), _suit(hole_cards[1])
    high = max(r0, r1)
    low = min(r0, r1)
    hr = RANKS[high]
    lr = RANKS[low]
    if r0 == r1:
        return f"{hr}{lr}"
    elif s0 == s1:
        return f"{hr}{lr}s"
    else:
        return f"{hr}{lr}o"


_PREFLOP_EQUITY = {
    "AA": 0.85, "KK": 0.82, "QQ": 0.80, "JJ": 0.77, "TT": 0.75,
    "99": 0.72, "88": 0.69, "77": 0.66, "66": 0.63, "55": 0.60,
    "44": 0.57, "33": 0.54, "22": 0.50,
    "AKs": 0.67, "AQs": 0.66, "AJs": 0.65, "ATs": 0.65, "A9s": 0.63,
    "A8s": 0.62, "A7s": 0.61, "A6s": 0.60, "A5s": 0.60, "A4s": 0.59,
    "A3s": 0.58, "A2s": 0.57,
    "KQs": 0.63, "KJs": 0.63, "KTs": 0.62, "K9s": 0.60, "K8s": 0.59,
    "K7s": 0.58, "K6s": 0.57, "K5s": 0.56, "K4s": 0.55, "K3s": 0.54,
    "K2s": 0.53,
    "QJs": 0.60, "QTs": 0.59, "Q9s": 0.58, "Q8s": 0.56, "Q7s": 0.55,
    "Q6s": 0.54, "Q5s": 0.53, "Q4s": 0.52, "Q3s": 0.52, "Q2s": 0.51,
    "JTs": 0.57, "J9s": 0.56, "J8s": 0.54, "J7s": 0.53, "J6s": 0.52,
    "J5s": 0.51, "J4s": 0.50, "J3s": 0.49, "J2s": 0.49,
    "T9s": 0.54, "T8s": 0.53, "T7s": 0.51, "T6s": 0.50, "T5s": 0.49,
    "T4s": 0.48, "T3s": 0.47, "T2s": 0.47,
    "98s": 0.51, "97s": 0.50, "96s": 0.48, "95s": 0.47, "94s": 0.46,
    "93s": 0.45, "92s": 0.44,
    "87s": 0.49, "86s": 0.47, "85s": 0.46, "84s": 0.44, "83s": 0.43,
    "82s": 0.43,
    "76s": 0.46, "75s": 0.45, "74s": 0.43, "73s": 0.42, "72s": 0.41,
    "65s": 0.44, "64s": 0.43, "63s": 0.41, "62s": 0.40,
    "54s": 0.42, "53s": 0.41, "52s": 0.39,
    "43s": 0.39, "42s": 0.38, "32s": 0.36,
    "AKo": 0.65, "AQo": 0.64, "AJo": 0.63, "ATo": 0.62, "A9o": 0.60,
    "A8o": 0.59, "A7o": 0.58, "A6o": 0.57, "A5o": 0.57, "A4o": 0.56,
    "A3o": 0.55, "A2o": 0.54,
    "KQo": 0.61, "KJo": 0.60, "KTo": 0.59, "K9o": 0.57, "K8o": 0.55,
    "K7o": 0.54, "K6o": 0.53, "K5o": 0.52, "K4o": 0.51, "K3o": 0.50,
    "K2o": 0.49,
    "QJo": 0.57, "QTo": 0.56, "Q9o": 0.54, "Q8o": 0.52, "Q7o": 0.51,
    "Q6o": 0.50, "Q5o": 0.49, "Q4o": 0.48, "Q3o": 0.47, "Q2o": 0.47,
    "JTo": 0.55, "J9o": 0.53, "J8o": 0.51, "J7o": 0.49, "J6o": 0.48,
    "J5o": 0.47, "J4o": 0.46, "J3o": 0.45, "J2o": 0.45,
    "T9o": 0.52, "T8o": 0.50, "T7o": 0.48, "T6o": 0.46, "T5o": 0.45,
    "T4o": 0.44, "T3o": 0.43, "T2o": 0.43,
    "98o": 0.49, "97o": 0.47, "96o": 0.45, "95o": 0.43, "94o": 0.42,
    "93o": 0.41, "92o": 0.40,
    "87o": 0.46, "86o": 0.44, "85o": 0.42, "84o": 0.40, "83o": 0.39,
    "82o": 0.38,
    "76o": 0.43, "75o": 0.41, "74o": 0.39, "73o": 0.38, "72o": 0.36,
    "65o": 0.41, "64o": 0.39, "63o": 0.37, "62o": 0.36,
    "54o": 0.39, "53o": 0.37, "52o": 0.35,
    "43o": 0.36, "42o": 0.34, "32o": 0.32,
}


def preflop_bucket(hole_cards: list[int]) -> int:
    hand_type = preflop_hand_type(hole_cards)
    equity = _PREFLOP_EQUITY.get(hand_type, 0.5)
    bucket = int(equity * NUM_PREFLOP_BUCKETS)
    return min(bucket, NUM_PREFLOP_BUCKETS - 1)


def _fast_hand_strength(hole_cards: list[int], board: list[int]) -> float:
    """Fast hand strength estimate using treys evaluator.

    Score 1 = royal flush (rank 1), score 7462 = worst high card.
    """
    from src.evaluator import evaluate_hand
    if len(board) < 3:
        return 0.5
    full_board = board[:5]
    score = evaluate_hand(hole_cards, full_board)
    return 1.0 - (score - 1) / 7461.0


def _draw_potential(hole_cards: list[int], board: list[int]) -> float:
    """Estimate draw potential — probability of improving on the next card.

    Checks flush draws (4 to a flush) and straight draws (open-ended / gutshot).
    Returns a bonus in [0.0, 0.35] reflecting how likely the hand improves.
    """
    all_cards = hole_cards + board
    suits = [c % 4 for c in all_cards]
    ranks = sorted(set(c // 4 for c in all_cards))

    potential = 0.0

    suit_counts = [0, 0, 0, 0]
    for s in suits:
        suit_counts[s] += 1
    max_suited = max(suit_counts)
    if max_suited == 4:
        potential += 0.18  # flush draw: ~9 outs / 47 remaining ≈ 0.19
    elif max_suited >= 3 and len(board) == 3:
        potential += 0.06  # backdoor flush draw

    for i in range(len(ranks)):
        window = [r for r in ranks if ranks[i] <= r <= ranks[i] + 4]
        if len(window) >= 4:
            potential += 0.14  # OESD: ~8 outs ≈ 0.17
            break
        elif len(window) >= 3 and len(board) <= 4:
            potential += 0.06  # gutshot
            break

    return min(potential, 0.35)


def _ehs2(hole_cards: list[int], board: list[int]) -> float:
    """Expected Hand Strength Squared — draw-aware hand evaluation.

    Combines current hand strength with draw potential. On the river,
    this is just hand strength (no more cards to come).
    """
    hs = _fast_hand_strength(hole_cards, board)
    if len(board) >= 5:
        return hs

    dp = _draw_potential(hole_cards, board)
    return hs * 0.7 + (hs + dp) * 0.3


def postflop_bucket(hole_cards: list[int], board: list[int], num_buckets: int) -> int:
    """Postflop bucketing using EHS2 for draw awareness."""
    strength = _ehs2(hole_cards, board)
    bucket = int(strength * num_buckets)
    return min(bucket, num_buckets - 1)


def get_bucket(hole_cards: list[int], board: list[int]) -> int:
    if len(board) == 0:
        return preflop_bucket(hole_cards)
    elif len(board) == 3:
        return 100 + postflop_bucket(hole_cards, board, NUM_FLOP_BUCKETS)
    elif len(board) == 4:
        return 200 + postflop_bucket(hole_cards, board, NUM_TURN_BUCKETS)
    else:
        return 300 + postflop_bucket(hole_cards, board, NUM_RIVER_BUCKETS)


def get_bucket_slow(hole_cards: list[int], board: list[int]) -> int:
    """Slower but more accurate bucketing using Monte Carlo equity.
    Used for the advisor UI, not for training.
    """
    from src.evaluator import equity_monte_carlo
    if len(board) == 0:
        return preflop_bucket(hole_cards)
    equity = equity_monte_carlo(hole_cards, board, num_opponents=1, num_simulations=500)
    if len(board) == 3:
        bucket = int(equity * NUM_FLOP_BUCKETS)
        return 100 + min(bucket, NUM_FLOP_BUCKETS - 1)
    elif len(board) == 4:
        bucket = int(equity * NUM_TURN_BUCKETS)
        return 200 + min(bucket, NUM_TURN_BUCKETS - 1)
    else:
        bucket = int(equity * NUM_RIVER_BUCKETS)
        return 300 + min(bucket, NUM_RIVER_BUCKETS - 1)
