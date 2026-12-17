#!/usr/bin/env bash
# Matched full-budget Single control; plan-only unless --submit is explicit.
set -euo pipefail
cd "$(dirname "$0")/.."
budget="${1:-}"
mode="${2:---plan-only}"
case "$budget" in 1024|2048|4096) ;; *) echo 'Usage: bash scripts/run_sc_single_followup.sh 1024|2048|4096 [--plan-only|--submit]' >&2; exit 2;; esac
case "$mode" in --plan-only|--submit) ;; *) echo 'Choose --plan-only or --submit' >&2; exit 2;; esac
args=(--dataset-dir counterfactual_pilot_bundle/shared_baseline_train200_v1
      --total-budget "$budget" --num-samples 1 --batch-size 2 --seed 42
      --output-dir results/modal_sc_single_control)
export MODAL_SC_GPU=L40S
if [[ "$mode" == --submit ]]; then
  exec python -m modal run --detach scripts/modal_sc_team.py "${args[@]}"
fi
exec python -m modal run scripts/modal_sc_team.py "${args[@]}" --plan-only
