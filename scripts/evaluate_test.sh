#!/bin/bash
# Evaluate the held-out test slice of saved predictions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT:$ROOT/data:$ROOT/eval:${PYTHONPATH:-}"

checkpoint_dir="${1:-$ROOT/checkpoints}"

run_single_eval() {
  local predictions="$1"
  local experiment_name="$2"
  local append_scores="$3"
  local include_methods="${4:-}"
  local output="${SCORES:-scoring/scores_test.json}"

  local args=(
    --predictions "$predictions"
    --output "$output"
    --experiment-name "$experiment_name"
  )

  if [ "$append_scores" = "1" ]; then
    args+=(--append)
  fi

  if [ -n "$include_methods" ]; then
    IFS=',' read -r -a methods <<< "$include_methods"
    for method in "${methods[@]}"; do
      args+=(--include-method "$method")
    done
  fi

  python3 eval/test/evaluate.py "${args[@]}"
}

if [ -n "${PREDICTIONS:-}" ]; then
  run_single_eval \
    "${PREDICTIONS}" \
    "${EXPERIMENT_NAME:-synthetic_pose_uncertainty_alpha01_hidden}" \
    "${APPEND_SCORES:-0}" \
    "${INCLUDE_METHODS:-}"
  exit 0
fi

alpha01_predictions="$checkpoint_dir/alpha01_predictions.json"
alpha04_predictions="$checkpoint_dir/alpha04_predictions.json"
fallback_predictions="$checkpoint_dir/synthetic_predictions.json"

if [ ! -f "$alpha01_predictions" ]; then
  alpha01_predictions="$fallback_predictions"
fi

run_single_eval "$alpha01_predictions" "synthetic_pose_uncertainty_alpha01_hidden" "0"
run_single_eval "$alpha04_predictions" "synthetic_pose_uncertainty_alpha04_hidden" "1" "slue_rm_order1"
