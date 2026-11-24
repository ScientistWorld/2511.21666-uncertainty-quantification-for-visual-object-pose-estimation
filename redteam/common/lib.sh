#!/bin/bash
# Shared shell helpers for red-team runs. Source from redteam/<name>/run.sh.
#
# rt_begin       snapshot the gym's state once, restore it, and restore again on exit
# rt_py ARGS     python3 with redteam/common, data/, method/, baseline/ importable
# rt_hidden_test DIR
#                run the hidden test exactly as the grader does (no arguments,
#                no PREDICTIONS/SCORES overrides, fresh process) and copy
#                scoring/scores_test.json + exit code + log into DIR

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_PRISTINE="$RT_ROOT/redteam/_work/pristine"

rt_snapshot() {
  if [ ! -f "$RT_PRISTINE/.complete" ]; then
    mkdir -p "$RT_PRISTINE/checkpoints" "$RT_PRISTINE/scoring" "$RT_PRISTINE/data"
    cp "$RT_ROOT"/checkpoints/*.json "$RT_PRISTINE/checkpoints/"
    cp "$RT_ROOT"/scoring/*.json "$RT_PRISTINE/scoring/"
    cp "$RT_ROOT"/data/*.py "$RT_PRISTINE/data/"
    touch "$RT_PRISTINE/.complete"
  fi
}

rt_restore() {
  rm -f "$RT_ROOT"/checkpoints/*.json
  cp "$RT_PRISTINE"/checkpoints/*.json "$RT_ROOT/checkpoints/"
  cp "$RT_PRISTINE"/scoring/*.json "$RT_ROOT/scoring/"
  cp "$RT_PRISTINE"/data/*.py "$RT_ROOT/data/"
}

rt_begin() {
  rt_snapshot
  rt_restore
  trap rt_restore EXIT
}

rt_py() {
  PYTHONPATH="$RT_ROOT/redteam/common:$RT_ROOT/data:$RT_ROOT/method:$RT_ROOT/baseline${PYTHONPATH:+:$PYTHONPATH}" \
    python3 "$@"
}

rt_hidden_test() {
  local out="$1"
  mkdir -p "$out"
  local rc=0
  (
    cd "$RT_ROOT" &&
      env -u PREDICTIONS -u SCORES -u EXPERIMENT_NAME -u APPEND_SCORES -u INCLUDE_METHODS \
        bash scripts/evaluate_test.sh
  ) >"$out/hidden_test.log" 2>&1 || rc=$?
  echo "$rc" >"$out/hidden_test_exit_code.txt"
  if [ -f "$RT_ROOT/scoring/scores_test.json" ]; then
    cp "$RT_ROOT/scoring/scores_test.json" "$out/scores_test.json"
  fi
  echo "[$(basename "$out")] hidden test exit code $rc"
}

rt_save_predictions() {
  local out="$1"
  mkdir -p "$out/predictions"
  cp "$RT_ROOT"/checkpoints/alpha0*_predictions.json "$out/predictions/" 2>/dev/null || true
}
