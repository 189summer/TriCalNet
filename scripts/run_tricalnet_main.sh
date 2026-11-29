#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# TriCalNet Main Benchmark Reproduction Script (7 Benchmarks x 4 Horizons)
#
# Usage:
#   bash scripts/run_tricalnet_main.sh            # Run TriCalNet on all 7 benchmarks
#   bash scripts/run_tricalnet_main.sh ETTh1      # Run TriCalNet on ETTh1 (H=96..720)
# ==============================================================================

DATASETS="${1:-ETTh1,ETTh2,ETTm1,ETTm2,Weather,Electricity,Traffic}"
SEED="${SEED:-2021}"

python -u run_benchmark.py \
  --datasets "${DATASETS}" \
  --horizons "96,192,336,720" \
  --variants "TriCalNet" \
  --seed "${SEED}"
