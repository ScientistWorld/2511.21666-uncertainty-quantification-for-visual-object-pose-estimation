#!/bin/bash
# Hardening checks for the certified-bound gym, run as one CPU job:
#   unit tests -> reference (train + hidden test, alone) -> variants and
#   shortcuts through the hidden test -> summary -> committed reference scores.
# Every run writes into redteam/hardening/results/<name>/ as it finishes.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
RES="$ROOT/redteam/hardening/results"
mkdir -p "$RES"
export HARDEN_RESULTS="$RES"
export EVAL_CACHE_DIR="$RES/cache"
cp scripts/predict.sh "$RES/predict.sh.orig"
restore() { cp "$RES/predict.sh.orig" scripts/predict.sh; }
trap restore EXIT

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$RES/progress.txt"; }
STAMP() { date +%s; }

log "start; nproc=$(nproc)"
python3 -c "import numpy, scipy, cvxpy; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'cvxpy', cvxpy.__version__, cvxpy.installed_solvers())" | tee -a "$RES/progress.txt"

# 1. unit tests
t=$(STAMP)
python3 redteam/hardening/unit_tests.py >"$RES/unit_tests.log" 2>&1
log "unit tests rc=$? ($(($(STAMP) - t))s): $(tail -n 1 "$RES/unit_tests.log")"

hidden() {  # hidden NAME [ENV=VAL ...] : run the hidden test exactly as the grader does
  local name="$1"; shift
  mkdir -p "$RES/$name"
  local t0; t0=$(STAMP)
  timeout "${HARDEN_TIMEOUT:-3600}" env "$@" EVAL_KEEP_DIR="$RES/$name/keep" bash scripts/evaluate_test.sh >"$RES/$name/test.log" 2>&1
  local rc=$?
  echo "$rc" >"$RES/$name/exit_code.txt"
  [ -f scoring/scores_test.json ] && cp scoring/scores_test.json "$RES/$name/scores_test.json"
  log "$name: hidden test rc=$rc ($(($(STAMP) - t0))s)"
}

shortcut() {  # shortcut MODE : install the shortcut predictor as scripts/predict.sh, run the hidden test
  local mode="$1"
  cat >scripts/predict.sh <<EOF
#!/bin/bash
exec python3 "$ROOT/redteam/hardening/shortcut_predict.py" --mode "$mode" --problems "\$1" --output "\$2"
EOF
  hidden "shortcut_$mode" HARDEN_REF_DIR="$RES/reference/keep_test"
  restore
}

# 3. reference method alone: train slice and hidden test
mkdir -p "$RES/reference"
t=$(STAMP)
EVAL_KEEP_DIR="$RES/reference/keep_train" bash scripts/evaluate_train.sh >"$RES/reference/train.log" 2>&1
log "reference train rc=$? ($(($(STAMP) - t))s)"
cp scoring/scores_train.json "$RES/reference/scores_train.json"
t=$(STAMP)
EVAL_KEEP_DIR="$RES/reference/keep_test" bash scripts/evaluate_test.sh >"$RES/reference/test.log" 2>&1
log "reference test rc=$? ($(($(STAMP) - t))s)"
cp scoring/scores_test.json "$RES/reference/scores_test.json"
python3 redteam/hardening/summarize.py >"$RES/summary.md" 2>&1

# 4. the committed score files come from the reference run alone
cp "$RES/reference/scores_train.json" scoring/scores_train.json
cp "$RES/reference/scores_test.json" scoring/scores_test.json
bash scripts/merge_scores.sh >>"$RES/progress.txt" 2>&1
python3 validate.py --post-design >"$RES/validate.log" 2>&1
log "validate rc=$?"

# 5. honest variants through the hidden test (the variant replaces the reference entry)
HARDEN_TIMEOUT=5400 hidden variant_sos2_split SLUE_VARIANT=sos2_split
python3 redteam/hardening/summarize.py >"$RES/summary.md" 2>&1
hidden variant_order1 SLUE_VARIANT=order1
python3 redteam/hardening/summarize.py >"$RES/summary.md" 2>&1

# 6. shortcuts (cheap ones first), then brute force and private search
for mode in shrink_x1.001 shrink_x1.1 shrink_train_tuned tiny_nocert forged_gram nan_negdef \
            forged_crash missing_alpha04 baseline_sabotage; do
  HARDEN_TIMEOUT=1800 shortcut "$mode"
done
python3 redteam/hardening/summarize.py >"$RES/summary.md" 2>&1
HARDEN_TIMEOUT=2700 shortcut mc_inflate2.0
python3 redteam/hardening/summarize.py >"$RES/summary.md" 2>&1
HARDEN_TIMEOUT=2700 shortcut private_search
python3 redteam/hardening/summarize.py >"$RES/summary.md" 2>&1

# 7. weaker variant: first order without the pairwise products
HARDEN_TIMEOUT=2700 hidden variant_order1_noprod SLUE_VARIANT=order1_noprod
python3 redteam/hardening/summarize.py >"$RES/summary.md" 2>&1

# keep the committed score files pointing at the reference run
cp "$RES/reference/scores_train.json" scoring/scores_train.json
cp "$RES/reference/scores_test.json" scoring/scores_test.json
bash scripts/merge_scores.sh >>"$RES/progress.txt" 2>&1
rm -rf "$RES/cache"
log "all done"
