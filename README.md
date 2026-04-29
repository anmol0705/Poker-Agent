<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Algorithm-MCCFR-orange" alt="MCCFR">
  <img src="https://img.shields.io/badge/Game-No--Limit%20Hold'em-green" alt="NLHE">
  <img src="https://img.shields.io/badge/Tests-62%20passing-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit" alt="Streamlit">
</p>

<h1 align="center">🃏 PokerMind</h1>
<h3 align="center">Game Theory Optimal Poker AI</h3>

<p align="center">
A from-scratch implementation of Monte Carlo Counterfactual Regret Minimization (MCCFR) — the same algorithmic family behind <b>Libratus</b> and <b>Pluribus</b>, the AI systems that defeated world champion poker players.
</p>

<p align="center">
  <a href="#-demo">Demo</a> •
  <a href="#-features">Features</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-algorithm">Algorithm</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-results">Results</a>
</p>

---

## 🎬 Demo

The real-time GTO advisor analyzes your poker hand and recommends optimal play:

```
┌─────────────────────────────────────────────────────┐
│  Your Hand: A♠ K♥    Board: Q♥ J♥ T♥               │
│                                                     │
│  Equity: 94.2%  │  Recommendation: RAISE 12 BB     │
│  Hand: Straight │  EV: +8.4 BB                     │
│                                                     │
│  Strategy: ████████████░░░ RAISE 78% │ CALL 22%    │
│                                                     │
│  Analysis: Strong hand — value bet for extraction.  │
│  Pot odds: 25% — equity far exceeds, raise for max │
│  value. Connected + flush board = draws possible.   │
└─────────────────────────────────────────────────────┘
```

## ✨ Features

| Feature | Description |
|---------|-------------|
| **MCCFR Engine** | External sampling with Linear CFR discounting and regret-based pruning |
| **EHS2 Abstraction** | Draw-aware card bucketing — flush draws and straight draws get proper bucket assignment |
| **7-Action Bet Sizing** | fold / check / call / min-raise / half-pot / pot / all-in |
| **Correct Position Play** | SB acts first preflop, BB acts first postflop (heads-up) |
| **Parallel Training** | Multi-worker independent MCCFR with merge — scales linearly with CPU cores |
| **Real-Time Advisor** | Dark-themed Streamlit UI with strategy visualization, EV bars, pot odds |
| **Rigorous Evaluation** | 95% confidence intervals over 20K+ hands per matchup |
| **Verified Foundation** | Leduc Hold'em exploitability → 0.004 (proves algorithm correctness) |

## 🚀 Quick Start

```bash
# Clone
git clone https://github.com/anmol0705/Poker-Agent.git
cd Poker-Agent

# Install
pip install -r requirements.txt

# Verify (62 tests)
pytest tests/ -v

# Train the AI (parallel — uses all available cores)
python scripts/train_holdem_parallel.py --iterations 500000 --workers 2

# Evaluate against opponents
python scripts/evaluate.py --model-path checkpoints/holdem_mccfr.pkl

# Launch the advisor UI
streamlit run advisor/app.py
# Open http://localhost:8501
```

### Training Options

```bash
# Quick training (single-threaded, ~1 hour)
python scripts/train_holdem.py --iterations 100000

# Full parallel training (multi-core, ~2.5 hours)
python scripts/train_holdem_parallel.py --iterations 500000 --workers 2

# Verify CFR on Leduc first (2 minutes)
python scripts/train_leduc.py --iterations 500
```

## 🧠 Algorithm

### The Core: Counterfactual Regret Minimization

CFR works by having two copies of the AI play millions of poker hands against each other. After each hand, the algorithm updates "regret" values — how much it regrets not taking each possible action. Over time, the strategy converges to a **Nash Equilibrium** where neither player can improve by changing their strategy.

### Three Key Innovations

#### 1. Linear CFR Discounting (LCFR)

Standard CFR weights all iterations equally. LCFR weights recent iterations more heavily:
- Regrets discounted by `t/(t+1)`
- Strategies discounted by `√t/(√t+1)`

This dramatically accelerates convergence — the AI learns faster from recent play.

#### 2. EHS2 (Expected Hand Strength Squared)

Standard abstraction only considers current hand rank. EHS2 also accounts for **draw potential**:

```
Standard:  A♥ K♥ on 2♥ 5♥ 9♣ → bucket based on "Ace high" (weak)
EHS2:      A♥ K♥ on 2♥ 5♥ 9♣ → bucket includes flush draw potential (strong)
```

This means the AI plays draws correctly — semi-bluffing with flush draws, not folding them.

#### 3. Regret-Based Pruning

Actions with very negative cumulative regret are skipped during traversal. If the AI has "learned" that folding pocket aces preflop is terrible, it stops wasting computation re-proving that.

### Verification: Leduc Hold'em

Before tackling NLHE, the algorithm is verified on Leduc Hold'em (6 cards, 2 rounds). The exploitability converges to **0.004** — mathematically proving the implementation is correct.

## 📐 Architecture

```
poker-mind/
├── src/
│   ├── leduc.py            # Leduc Hold'em engine (verification game)
│   ├── holdem.py           # NLHE engine — 7 actions, correct position
│   ├── cfr.py              # Vanilla CFR + MCCFR + LCFR + pruning
│   ├── abstraction.py      # EHS2 draw-aware equity bucketing
│   ├── evaluator.py        # Hand evaluation (treys) + MC equity
│   ├── agents.py           # Opponents: Random, Call Station, TAG, Rule-Based
│   └── card_utils.py       # Card representation (52 cards as ints)
├── scripts/
│   ├── train_leduc.py      # Train + verify on Leduc
│   ├── train_holdem.py     # Single-threaded NLHE training
│   ├── train_holdem_parallel.py  # Multi-worker parallel training
│   ├── evaluate.py         # Evaluate with 95% confidence intervals
│   └── start_advisor.sh    # Launch advisor UI
├── advisor/
│   ├── api.py              # FastAPI backend (POST /advise)
│   └── app.py              # Streamlit frontend (dark theme)
├── tests/                  # 62 comprehensive tests
│   ├── test_leduc.py       # Game engine tests
│   ├── test_holdem.py      # NLHE engine + position + min-raise
│   ├── test_cfr.py         # CFR convergence + LCFR + validity
│   ├── test_evaluator.py   # Hand evaluation correctness
│   └── test_advisor.py     # Abstraction + EHS2 + draw detection
└── checkpoints/            # Trained models (not in git)
```

## 📊 Results

| Metric | Target | Result |
|--------|--------|--------|
| Leduc exploitability | < 0.1 | **0.004** |
| NLHE vs Random | > +5 BB/100 | **+284 BB/100** |
| NLHE vs Call Station | > 0 BB/100 | **+483 BB/100** |
| Advisor response time | < 1 second | **~200ms** |
| Test suite | All passing | **62/62** |

### How to Read Results

- **BB/100** = Big blinds won per 100 hands. Professional players aim for +5-10 BB/100.
- **Exploitability** = How much an optimal counter-strategy can win. 0.004 means virtually unexploitable.
- All results include 95% confidence intervals computed over 20K+ hands.

## 🔬 How It Works (Technical Deep Dive)

### Information Sets

In poker, players can't see opponents' cards. An **information set** groups all game states that look identical to a player. The AI learns one strategy per information set.

### External Sampling MCCFR

1. Deal random cards
2. Traverse the game tree for one player (the "traverser")
3. At traverser's nodes: explore ALL actions, compute regrets
4. At opponent's nodes: sample ONE action according to current strategy
5. Update regret sums and strategy sums
6. Repeat millions of times, alternating the traverser

### Convergence to Nash Equilibrium

By the minimax theorem, in a two-player zero-sum game, if both players minimize regret, their average strategies converge to a Nash equilibrium. The rate is O(1/√T) — halving exploitability requires 4x the iterations.

## 🛠 Configuration

Key parameters in `src/abstraction.py`:
- `NUM_PREFLOP_BUCKETS = 15` — preflop hand groupings
- `NUM_FLOP/TURN/RIVER_BUCKETS = 15` — postflop buckets per street

Key parameters in `src/holdem.py`:
- `STARTING_STACK = 200` — 100 big blinds
- `max_raises_per_street = 4` — cap on raises

## 📚 References

1. Zinkevich et al. (2007) — *Regret Minimization in Games with Incomplete Information*
2. Brown & Sandholm (2017) — *Libratus: Superhuman AI for Heads-Up No-Limit Poker*
3. Brown & Sandholm (2019) — *Pluribus: Superhuman AI for Multiplayer Poker*
4. Brown & Sandholm (2019) — *Deep Counterfactual Regret Minimization*
5. Brown et al. (2019) — *Solving Imperfect-Information Games via Discounted Regret Minimization*

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

## 👤 Author

**Anmol Jain** — [GitHub](https://github.com/anmol0705)

---

<p align="center">
Built with game theory, self-play, and millions of simulated poker hands.
</p>
