#!/bin/sh
# Evaluate every method on N held-out hours per scenario (default 50) -> results/eval50/*.csv
EP=${1:-50}
cd "$(dirname "$0")/.."
( printf '%s\n' "Static rules" "Round-robin" "Greedy min-load" "Greedy earliest-finish"
  ls results/runs/*_z5_s*.zip results/runs2/dqn_s*.zip results/runs2/ppov2_s*.zip results/runs2/llmv2_s*.zip results/runs2/sparse_*.zip 2>/dev/null
) | tr '\n' '\0' | xargs -0 -P2 -I{} python scripts/eval_one.py {} --episodes "$EP" --out results/eval50
