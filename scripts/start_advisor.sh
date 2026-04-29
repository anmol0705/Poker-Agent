#!/bin/bash
# Start the PokerMind advisor UI
# Usage: ./scripts/start_advisor.sh [model_path]

DEFAULT_MODEL="checkpoints/holdem_mccfr.pkl"
MODEL_PATH="${1:-$DEFAULT_MODEL}"
export MODEL_PATH

echo "Starting PokerMind Advisor..."
echo "Model: $MODEL_PATH"
echo ""

streamlit run advisor/app.py --server.port 8501 --server.address 0.0.0.0
