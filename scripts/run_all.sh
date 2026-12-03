#!/usr/bin/env bash
set -euo pipefail
TARGET="${1:-smoke}"
export PYTHONPATH="."

case "$TARGET" in
  smoke)
    python3 tests/run_tests.py
    python3 experiments/run_main_nsweep.py --config configs/cfg5_v2_g5_bg060.yaml --N 20 --seeds 7000-7000 --smoke
    python3 analysis/verify_numbers.py --data-dir data/results
    ;;
  quick)
    python3 tests/run_tests.py
    python3 experiments/run_main_nsweep.py --config configs/cfg5_v2_g5_bg060.yaml --N 60 --seeds 7000-7004
    python3 experiments/run_matched_budget.py --config configs/cfg5_v2_g5_bg060.yaml --N 60 --seeds 7000-7004
    python3 experiments/run_solver_and_k_sens.py --seeds 2000-2004
    python3 analysis/verify_numbers.py --data-dir data/results
    ;;
  main)
    python3 experiments/run_main_nsweep.py --config configs/cfg5_v2_g5_bg060.yaml --N 10 20 30 40 50 60 70 80 85 90 95 100 110 115 120 --seeds 7000-7049
    python3 experiments/run_main_nsweep.py --config configs/cfg2_v0_g2_bg080.yaml --N 10 20 30 35 40 45 50 55 60 70 80 90 100 110 120 --seeds 7000-7049
    python3 experiments/run_matched_budget.py --config configs/cfg5_v2_g5_bg060.yaml --N 10 20 30 40 50 60 70 80 85 90 95 100 110 115 120 --seeds 7000-7049
    python3 experiments/run_matched_budget.py --config configs/cfg2_v0_g2_bg080.yaml --N 10 20 30 35 40 45 50 55 60 70 80 90 100 110 120 --seeds 7000-7049
    ;;
  all)
    "$0" main
    python3 experiments/run_q_sweep.py --N 60 90 --seeds 7000-7049
    python3 experiments/run_anchor_election_coldstart.py --seeds 7000-7019
    python3 experiments/run_mobility_extrap.py --seeds 7000-7019
    python3 experiments/run_solver_and_k_sens.py --seeds 2000-2019
    python3 analysis/verify_numbers.py --data-dir data/results
    ;;
  verify)
    python3 analysis/verify_numbers.py --data-dir data/results
    ;;
  *)
    echo "Usage: $0 {smoke|quick|main|all|verify}"
    exit 1
    ;;
esac
