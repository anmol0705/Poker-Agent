"""PokerMind Advisor — Streamlit UI for real-time GTO poker advice."""

import sys
import os
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import numpy as np

from src.cfr import MCCFRTrainer
from src.evaluator import equity_monte_carlo, evaluate_hand, hand_rank_string
from src.card_utils import parse_cards, card_str, int_to_card, RANKS, SUITS
from src.abstraction import get_bucket

st.set_page_config(
    page_title="PokerMind — GTO Advisor",
    page_icon="🃏",
    layout="wide",
    initial_sidebar_state="expanded",
)

SUIT_SYMBOL = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}
SUIT_COLOR = {"c": "#2E7D32", "d": "#1565C0", "h": "#C62828", "s": "#212121"}
ACTION_COLORS = {
    "fold": "#EF5350", "check": "#66BB6A", "call": "#42A5F5",
    "min-raise": "#FFCA28", "half-pot": "#FFA726", "pot": "#AB47BC",
    "all-in": "#EC407A",
}


def _inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    .main { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0d1117 0%, #161b22 50%, #0d1117 100%); }
    .block-container { max-width: 1200px; padding-top: 1rem; }
    h1, h2, h3 { color: #e6edf3 !important; }
    .card-container { display:flex; gap:8px; flex-wrap:wrap; justify-content:center; padding:12px 0; }
    .poker-card {
        display:inline-flex; flex-direction:column; align-items:center; justify-content:center;
        width:72px; height:100px; background:white; border-radius:10px;
        box-shadow:0 4px 12px rgba(0,0,0,0.3); font-family:serif; cursor:default;
        transition: transform 0.2s; border: 2px solid #ddd;
    }
    .poker-card:hover { transform: translateY(-4px); box-shadow:0 8px 20px rgba(0,0,0,0.4); }
    .poker-card .rank { font-size:28px; font-weight:bold; line-height:1; }
    .poker-card .suit { font-size:22px; line-height:1; margin-top:2px; }
    .empty-card {
        display:inline-flex; align-items:center; justify-content:center;
        width:72px; height:100px; background:#1a2332; border:2px dashed #30363d;
        border-radius:10px; color:#484f58; font-size:28px;
    }
    .stat-box {
        background:linear-gradient(145deg, #161b22, #1c2128); border:1px solid #30363d;
        border-radius:12px; padding:20px; text-align:center;
    }
    .stat-box .label { color:#8b949e; font-size:13px; text-transform:uppercase; letter-spacing:1px; }
    .stat-box .value { color:#e6edf3; font-size:32px; font-weight:700; margin:8px 0; }
    .stat-box .sub { color:#8b949e; font-size:12px; }
    .strategy-bar {
        display:flex; border-radius:10px; overflow:hidden; height:48px; margin:12px 0;
        box-shadow:0 2px 8px rgba(0,0,0,0.2);
    }
    .strategy-segment {
        display:flex; align-items:center; justify-content:center; color:white;
        font-weight:600; font-size:12px; text-align:center; line-height:1.2;
        transition: flex 0.3s;
    }
    .ev-positive { color: #3fb950 !important; }
    .ev-negative { color: #f85149 !important; }
    .reasoning-box {
        background:#161b22; border:1px solid #30363d; border-left:4px solid #58a6ff;
        border-radius:8px; padding:16px 20px; margin:12px 0; color:#c9d1d9;
    }
    .badge {
        display:inline-block; padding:3px 10px; border-radius:12px; font-size:11px;
        font-weight:600; letter-spacing:0.5px;
    }
    .badge-green { background:#1a3a2a; color:#3fb950; border:1px solid #238636; }
    .badge-yellow { background:#3a2e1a; color:#d29922; border:1px solid #9e6a03; }
    .badge-red { background:#3a1a1a; color:#f85149; border:1px solid #da3633; }
    .model-info {
        background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px;
        color:#8b949e; font-size:12px; margin-top:16px;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    path = os.environ.get("MODEL_PATH", "checkpoints/holdem_mccfr.pkl")
    if os.path.exists(path):
        return MCCFRTrainer.load(path)
    return None


def render_card(card_int: int) -> str:
    s = int_to_card(card_int)
    rank, suit = s[0], s[1]
    color = SUIT_COLOR.get(suit, "#000")
    symbol = SUIT_SYMBOL.get(suit, suit)
    return (
        f'<div class="poker-card" style="color:{color};">'
        f'<span class="rank">{rank}</span>'
        f'<span class="suit">{symbol}</span>'
        f'</div>'
    )


def render_cards(cards: list[int], empty_count: int = 0) -> str:
    html = '<div class="card-container">'
    for c in cards:
        html += render_card(c)
    for _ in range(empty_count):
        html += '<div class="empty-card">?</div>'
    html += '</div>'
    return html


def render_strategy_bar(strategy: dict[str, float]) -> str:
    total = sum(strategy.values())
    if total == 0:
        return ""
    html = '<div class="strategy-bar">'
    for action, prob in strategy.items():
        if prob < 0.005:
            continue
        pct = prob / total * 100
        color = ACTION_COLORS.get(action, "#666")
        label = f"{action}" if pct < 8 else f"{action}<br>{pct:.0f}%"
        html += f'<div class="strategy-segment" style="background:{color};flex:{pct};">{label}</div>'
    html += '</div>'
    return html


def stat_box(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return f'<div class="stat-box"><div class="label">{label}</div><div class="value">{value}</div>{sub_html}</div>'


def equity_badge(equity: float) -> str:
    if equity >= 0.65:
        cls = "badge-green"
        text = "STRONG"
    elif equity >= 0.45:
        cls = "badge-yellow"
        text = "MARGINAL"
    else:
        cls = "badge-red"
        text = "WEAK"
    return f'<span class="badge {cls}">{text}</span>'


def main():
    _inject_css()
    trainer = load_model()

    st.markdown(
        '<div style="text-align:center;padding:20px 0 10px;">'
        '<h1 style="font-size:48px;margin:0;">🃏 PokerMind</h1>'
        '<p style="color:#8b949e;font-size:18px;margin:4px 0 0;">GTO Poker Advisor &mdash; '
        'Powered by Monte Carlo Counterfactual Regret Minimization</p></div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        if trainer:
            st.success(f"Model: {len(trainer.info_sets):,} strategies | {trainer.iterations:,} iterations")
        else:
            st.warning("No model — using heuristic strategy")

        st.markdown("### Your Hand")
        col1, col2 = st.columns(2)
        with col1:
            c1r = st.selectbox("Card 1", list(RANKS)[::-1], key="c1r")
            c1s = st.selectbox("Suit", list(SUIT_SYMBOL.keys()), key="c1s",
                               format_func=lambda s: f"{SUIT_SYMBOL[s]}")
        with col2:
            c2r = st.selectbox("Card 2", list(RANKS)[::-1], index=1, key="c2r")
            c2s = st.selectbox("Suit ", list(SUIT_SYMBOL.keys()), index=1, key="c2s",
                               format_func=lambda s: f"{SUIT_SYMBOL[s]}")

        hole_str = f"{c1r}{c1s}{c2r}{c2s}"
        try:
            hole = parse_cards(hole_str)
            if hole[0] == hole[1]:
                st.error("Cards must be different")
                return
        except Exception:
            st.error("Invalid cards")
            return

        st.markdown("### Board")
        board_input = st.text_input(
            "Community cards", value="", placeholder="e.g. QhJhTh",
            help="Leave empty for preflop. 3 for flop, 4 for turn, 5 for river."
        )

        board = []
        if board_input.strip():
            try:
                board = parse_cards(board_input.strip())
                if len(board) not in (3, 4, 5):
                    st.error("Board must have 3, 4, or 5 cards")
                    return
                all_cards = hole + board
                if len(set(all_cards)) != len(all_cards):
                    st.error("Duplicate cards!")
                    return
            except Exception:
                st.error("Invalid board cards")
                return

        st.markdown("### Situation")
        pot = st.number_input("Pot (BB)", min_value=1, value=6, step=1)
        to_call = st.number_input("To call (BB)", min_value=0, value=0, step=1)
        stack = st.number_input("Stack (BB)", min_value=1, value=100, step=10)

        analyze = st.button("Analyze", type="primary", use_container_width=True)

    if not analyze:
        st.markdown(
            '<div style="text-align:center;padding:60px 20px;color:#484f58;">'
            '<p style="font-size:64px;margin:0;">♠ ♥ ♦ ♣</p>'
            '<p style="font-size:16px;margin-top:16px;">Select your hand and click Analyze</p>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    start = time.time()

    with st.spinner("Computing GTO strategy..."):
        equity = equity_monte_carlo(hole, board, num_opponents=1, num_simulations=3000)
        hand_desc = "Preflop"
        if board and len(board) >= 3:
            score = evaluate_hand(hole, board)
            hand_desc = hand_rank_string(score)

        strategy = _get_strategy(trainer, hole, board, to_call > 0)
        evs = _compute_evs(strategy, equity, pot, to_call, stack)
        best_action, raise_amount = _pick_best(strategy, evs, pot, stack)

    elapsed = time.time() - start
    street_name = {0: "Preflop", 3: "Flop", 4: "Turn", 5: "River"}.get(len(board), "Preflop")

    # Cards display
    col_hand, col_board = st.columns([1, 2])
    with col_hand:
        st.markdown(f"#### Your Hand")
        st.markdown(render_cards(hole), unsafe_allow_html=True)
    with col_board:
        st.markdown(f"#### Board &mdash; {street_name}")
        if board:
            empty = 5 - len(board)
            st.markdown(render_cards(board, empty_count=empty), unsafe_allow_html=True)
        else:
            st.markdown(render_cards([], empty_count=5), unsafe_allow_html=True)

    st.markdown("---")

    # Key metrics
    action_display = best_action
    if raise_amount:
        action_display = f"{best_action} {raise_amount}BB"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(stat_box("Equity", f"{equity*100:.1f}%", equity_badge(equity)), unsafe_allow_html=True)
    with c2:
        st.markdown(stat_box("Recommendation", action_display, hand_desc), unsafe_allow_html=True)
    with c3:
        best_ev = max(evs.values()) if evs else 0
        ev_class = "ev-positive" if best_ev >= 0 else "ev-negative"
        st.markdown(stat_box("Best EV", f"{best_ev:+.1f} BB", f"pot: {pot} BB"), unsafe_allow_html=True)
    with c4:
        st.markdown(stat_box("Speed", f"{elapsed*1000:.0f}ms", f"{len(trainer.info_sets) if trainer else 0:,} info sets"), unsafe_allow_html=True)

    st.markdown("---")

    # Strategy distribution
    col_strat, col_ev = st.columns([3, 2])
    with col_strat:
        st.markdown("#### Strategy Distribution")
        st.markdown(render_strategy_bar(strategy), unsafe_allow_html=True)
        legend_items = []
        for action, prob in strategy.items():
            if prob >= 0.005:
                color = ACTION_COLORS.get(action, "#666")
                total = sum(strategy.values())
                pct = prob / total * 100 if total > 0 else 0
                legend_items.append(
                    f'<span style="color:{color};font-weight:600;">{action}: {pct:.1f}%</span>'
                )
        st.markdown(" &nbsp;|&nbsp; ".join(legend_items), unsafe_allow_html=True)

    with col_ev:
        st.markdown("#### Expected Value")
        for action, ev in sorted(evs.items(), key=lambda x: -x[1]):
            color = "#3fb950" if ev >= 0 else "#f85149"
            bar_width = min(abs(ev) / (max(abs(v) for v in evs.values()) + 0.01) * 100, 100)
            st.markdown(
                f'<div style="display:flex;align-items:center;margin:4px 0;">'
                f'<span style="width:80px;color:#8b949e;font-size:13px;">{action}</span>'
                f'<div style="flex:1;background:#21262d;border-radius:4px;height:20px;margin:0 8px;">'
                f'<div style="width:{bar_width}%;background:{color};height:100%;border-radius:4px;"></div>'
                f'</div>'
                f'<span style="color:{color};font-weight:600;font-size:13px;width:60px;text-align:right;">{ev:+.1f}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # Analysis
    st.markdown("#### Analysis")
    reasoning = _build_reasoning(equity, hand_desc, strategy, best_action, pot, to_call, board)
    st.markdown(f'<div class="reasoning-box">{reasoning}</div>', unsafe_allow_html=True)

    # Model info footer
    if trainer:
        st.markdown(
            f'<div class="model-info">'
            f'Model: MCCFR with Linear CFR discounting | '
            f'{trainer.iterations:,} training iterations | '
            f'{len(trainer.info_sets):,} information sets | '
            f'EHS2 draw-aware abstraction | '
            f'Computed in {elapsed*1000:.0f}ms</div>',
            unsafe_allow_html=True,
        )


def _get_strategy(trainer, hole, board, facing_bet):
    if trainer is None:
        return _heuristic(hole, board, facing_bet)

    bucket = get_bucket(hole, board)
    street = {0: 0, 3: 1, 4: 2, 5: 3}.get(len(board), 0)

    if facing_bet:
        names = ["fold", "call", "min-raise", "half-pot", "pot", "all-in"]
    else:
        names = ["check", "min-raise", "half-pot", "pot", "all-in"]

    prefix = f"{street}:{bucket}:"
    for key, info in trainer.info_sets.items():
        if key.startswith(prefix):
            strat = info.average_strategy()
            n = min(info.num_actions, len(names))
            return dict(zip(names[:n], strat[:n].tolist()))

    return _heuristic(hole, board, facing_bet)


def _heuristic(hole, board, facing_bet):
    equity = equity_monte_carlo(hole, board, num_opponents=1, num_simulations=500)
    if facing_bet:
        if equity > 0.7:
            return {"fold": 0.0, "call": 0.2, "half-pot": 0.3, "pot": 0.3, "all-in": 0.2}
        elif equity > 0.5:
            return {"fold": 0.1, "call": 0.5, "half-pot": 0.3, "pot": 0.1, "all-in": 0.0}
        elif equity > 0.3:
            return {"fold": 0.5, "call": 0.4, "half-pot": 0.1, "pot": 0.0, "all-in": 0.0}
        else:
            return {"fold": 0.85, "call": 0.1, "half-pot": 0.05, "pot": 0.0, "all-in": 0.0}
    else:
        if equity > 0.7:
            return {"check": 0.1, "half-pot": 0.3, "pot": 0.4, "all-in": 0.2}
        elif equity > 0.5:
            return {"check": 0.3, "half-pot": 0.4, "pot": 0.2, "all-in": 0.1}
        elif equity > 0.3:
            return {"check": 0.6, "half-pot": 0.3, "pot": 0.1, "all-in": 0.0}
        else:
            return {"check": 0.7, "half-pot": 0.2, "pot": 0.1, "all-in": 0.0}


def _compute_evs(strategy, equity, pot, to_call, stack):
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
            bet = max(pot // 2, 1)
            evs[action] = equity * (pot + bet) - (1 - equity) * bet
        elif action == "pot":
            evs[action] = equity * (pot * 2) - (1 - equity) * pot
        elif action == "all-in":
            evs[action] = equity * (pot + stack) - (1 - equity) * stack
    return evs


def _pick_best(strategy, evs, pot, stack):
    if not strategy:
        return "CHECK", None
    best = max(strategy.items(), key=lambda x: x[1])
    action = best[0]
    raise_amount = None
    if action == "min-raise":
        raise_amount = 2
        action = "RAISE"
    elif action == "half-pot":
        raise_amount = max(pot // 2, 1)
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


def _build_reasoning(equity, hand_desc, strategy, best_action, pot, to_call, board):
    parts = []

    if equity >= 0.75:
        parts.append("<b>Strong hand</b> &mdash; significant equity advantage. Value bet to build the pot.")
    elif equity >= 0.55:
        parts.append("<b>Above average</b> &mdash; slight edge. Consider thin value or pot control.")
    elif equity >= 0.40:
        parts.append("<b>Marginal hand</b> &mdash; close to break-even. Check for free cards or small defensive bet.")
    else:
        top_raise = sum(strategy.get(a, 0) for a in ["half-pot", "pot", "all-in", "min-raise"])
        if top_raise > 0.3:
            parts.append("<b>Weak hand, but GTO suggests bluffing</b> &mdash; betting at equilibrium frequency to stay unexploitable.")
        else:
            parts.append("<b>Weak hand</b> &mdash; check/fold is usually correct.")

    if to_call > 0:
        pot_odds = to_call / (pot + to_call) * 100
        parts.append(f"Pot odds: <b>{pot_odds:.1f}%</b> &mdash; need {pot_odds:.1f}% equity to call profitably.")
        if equity * 100 > pot_odds * 1.1:
            parts.append("Equity exceeds pot odds &mdash; <span style='color:#3fb950;'>calling is profitable</span>.")
        elif equity * 100 > pot_odds:
            parts.append("Equity barely covers pot odds &mdash; borderline call.")
        else:
            parts.append("Equity below pot odds &mdash; <span style='color:#f85149;'>folding is correct</span>.")

    if board:
        board_suits = [c % 4 for c in board]
        suit_counts = [board_suits.count(s) for s in range(4)]
        if max(suit_counts) >= 3:
            parts.append("Flush-heavy board texture &mdash; drawing hands have extra value.")
        board_ranks = sorted(set(c // 4 for c in board))
        if len(board_ranks) >= 3:
            consec = sum(1 for i in range(len(board_ranks)-1) if board_ranks[i+1] - board_ranks[i] == 1)
            if consec >= 2:
                parts.append("Connected board &mdash; straight draws are possible.")

    return "<br>".join(parts)


if __name__ == "__main__":
    main()
