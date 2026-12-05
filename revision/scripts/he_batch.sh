#!/usr/bin/env bash
# Day-sized, resumable HE runs for the main table: Ours seed-0 checkpoints of the 9 conditions of
# one dataset, the same fixed official test inputs for every condition.
#
#   revision/scripts/he_batch.sh <dataset> <profile> <flooding> <hours> [conditions...]
#
#   dataset    mnist | fmnist | svhn | cifar10
#   profile    CKKS profile of the runner (runner | N15-D60 / N15-D100 (MNIST) | N16-D80 (CIFAR-10) | ...)
#   flooding   legacy | exact-pow2:<log2 sigma> | exact-sigma2:<rational sigma^2> | wide:<a>,<b> | uniform:<log2 B>
#   hours      wall-time budget of this invocation; no new sample starts after it (the runner's
#              --stop-after). Rerun the same command the next day: finished indices are skipped.
#   conditions default: n2_balanced n2_dir0.5 n2_dir0.1 n5_... n10_...  (9 conditions)
#
# Environment
#   O       out-root of the training outputs (runs/, he/queries/, he/indices/); results go to
#           $O/he/runs/main/<dataset>/<condition>_seed0_<tag>__<profile>__<flooding>[__<numerics>][__<memory>][__idx<a>-<b>]/
#   BIN     directory with revrun_<dataset> (go build -o $BIN/revrun_<ds> ./cmd/revrun)
#   K       samples per condition (default 200)
#   OFFSET  first list entry of this machine (default 0): the run takes entries [OFFSET, OFFSET+K) of the fixed
#           list, e.g. Mac OFFSET=0 K=100 and server OFFSET=100 K=100 (directory suffix __idx<OFFSET>-<OFFSET+K>
#           when OFFSET > 0)
#   ENCODE  float64 (default) | big256           -> revrun --encode
#   SCALE   metadata (default) | exact            -> revrun --scale
#   RELEASE_KEYS 0 (default) | 1                  -> revrun --release-eval-keys
#   GOMEMLIMIT, GOGC  passed to the runner through the environment and recorded in its manifest
#   DRY_RUN 1: the runner writes/checks the manifest and prints the selection, no key generation, no comparison
#   PY      python with cse_rev (for the checkpoint lookup and the comparison)
#   ALLOW_VERIFICATION=1  accept functional-verification checkpoints (pipeline tests only)
#   JOB     job id of a multi-machine plan (revision/scripts/he_plan.py): exactly one condition per call, and the
#           directory name ends in __job-<JOB>, so every job of the plan has its own directory
#
# Non-default numerics / memory settings get their own directory suffix, and the runner refuses to resume a
# directory whose manifest has another checkpoint / profile / flooding (incl. exact sigma^2) / numerics /
# memory setting / index range / code (pkg/revexp compatible()), so results and timings never mix.
# Failures are not swallowed: a runner error, a failed comparison (incl. a checkpoint hash mismatch) or an
# input sha256 / label mismatch (mismatches.json integrity_failures) is logged as FAIL in
# $O/he/runs/main/<dataset>/batch.log, the remaining conditions still run, and the script exits with status 1.
# A plaintext/HE argmax disagreement on a verified input is not a failure: it is an experimental result, logged
# with its count and kept in comparison_summary.json / mismatches.json (argmax_disagree).
set -uo pipefail
DS=$1; PROFILE=$2; FLOOD=$3; HOURS=$4; shift 4
CONDS=("$@")
if [ ${#CONDS[@]} -eq 0 ]; then
  CONDS=(n2_balanced n2_dir0.5 n2_dir0.1 n5_balanced n5_dir0.5 n5_dir0.1 n10_balanced n10_dir0.5 n10_dir0.1)
fi
: "${O:?set O to the out-root}"; : "${BIN:?set BIN}"; K=${K:-200}; PY=${PY:-python}
OFFSET=${OFFSET:-0}; ENCODE=${ENCODE:-float64}; SCALE=${SCALE:-metadata}; RELEASE_KEYS=${RELEASE_KEYS:-0}; DRY_RUN=${DRY_RUN:-0}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
END=$(( $(date +%s) + ${HOURS%.*} * 3600 ))
FTAG=$(echo "$FLOOD" | tr ':,/' '___')
SUFFIX=""
if [ "$ENCODE" != float64 ] || [ "$SCALE" != metadata ]; then SUFFIX="${SUFFIX}__enc-${ENCODE}_scale-${SCALE}"; fi
if [ "$RELEASE_KEYS" = 1 ] || [ -n "${GOMEMLIMIT:-}" ] || [ -n "${GOGC:-}" ]; then
  SUFFIX="${SUFFIX}__mem-rel${RELEASE_KEYS}_gml-${GOMEMLIMIT:-none}_gogc-${GOGC:-none}"
fi
if [ "$OFFSET" != 0 ]; then SUFFIX="${SUFFIX}__idx${OFFSET}-$(( OFFSET + K ))"; fi
if [ -n "${JOB:-}" ]; then
  case "$JOB" in *[!A-Za-z0-9._-]*) echo "JOB may only contain letters, digits, '.', '_' and '-'"; exit 2;; esac
  [ ${#CONDS[@]} = 1 ] || { echo "JOB=$JOB needs exactly one condition, got ${#CONDS[@]}"; exit 2; }
  SUFFIX="${SUFFIX}__job-${JOB}"
fi
EXTRA=(--encode "$ENCODE" --scale "$SCALE" --offset "$OFFSET")
[ "$RELEASE_KEYS" = 1 ] && EXTRA+=(--release-eval-keys)
[ "$DRY_RUN" = 1 ] && EXTRA+=(--dry-run)
LOGDIR="$O/he/runs/main/$DS"; mkdir -p "$LOGDIR"; LOG="$LOGDIR/batch.log"
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
FAILED=0

for C in "${CONDS[@]}"; do
  NOW=$(date +%s); LEFT=$(( END - NOW ))
  if [ $LEFT -le 60 ]; then log "budget used; stop before $C"; break; fi
  N=${C%%_*}; N=${N#n}
  # the Ours run of seed 0 selected by validation (exactly one)
  if ! CK=$(cd "$REPO/revision" && $PY - "$O" "$DS" "$C" "${ALLOW_VERIFICATION:-0}" <<'EOF'
import glob, json, os, sys
o, ds, c, allow_v = sys.argv[1:]
hits = []
for mp in glob.glob(os.path.join(o, "runs", ds, c, "seed0", "ours_bs_er*", "meta.json")):
    m = json.load(open(mp))
    if m.get("status") == "complete" and m.get("selected_by_val") and m.get("test_evaluated") \
            and (allow_v == "1" or not m.get("functional_verification_only")):
        hits.append(os.path.dirname(mp))
if len(hits) != 1:
    sys.exit(f"expected one selected ours_bs_er seed0 run in {o}/runs/{ds}/{c}, found {hits}")
print(hits[0])
EOF
  ); then
    log "FAIL $DS $C: checkpoint lookup"; FAILED=1; continue
  fi
  TAG=$(basename "$CK")
  OUT="$O/he/runs/main/$DS/${C}_seed0_${TAG}__${PROFILE}__${FTAG}${SUFFIX}"
  log "== $DS $C: ckpt $CK -> $OUT (budget left ${LEFT}s; encode $ENCODE scale $SCALE release $RELEASE_KEYS GOMEMLIMIT ${GOMEMLIMIT:-} GOGC ${GOGC:-} offset $OFFSET k $K dry-run $DRY_RUN)"
  "$BIN/revrun_$DS" --queries "$O/he/queries/${DS}_seed0.csv" --ckpt-dir "$CK/go" --n "$N" --k "$K" \
      --profile "$PROFILE" --flooding "$FLOOD" "${EXTRA[@]}" --layer-profile none --stop-after "${LEFT}s" \
      --out "$OUT" --tag "main HE: $DS $C seed0 $TAG $PROFILE $FLOOD${SUFFIX}" --repo-root "$REPO" 2>&1 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}
  if [ "$RC" != 0 ]; then log "FAIL $DS $C: runner exit $RC"; FAILED=1; continue; fi
  [ "$DRY_RUN" = 1 ] && continue
  # compare exits non-zero on a checkpoint hash mismatch, an input sha256 / label mismatch or an error
  if ! (cd "$REPO/revision" && $PY -m cse_rev.he_queries compare --out-root "$O" --run-dir "$OUT") 2>&1 | tee -a "$LOG"; then
    log "FAIL $DS $C: plaintext comparison failed (checkpoint/input/label integrity or error, see above)"; FAILED=1; continue
  fi
  CNT=$($PY -c 'import json,sys; m=json.load(open(sys.argv[1])); print(len(m["integrity_failures"]), len(m["argmax_disagree"]))' \
        "$OUT/mismatches.json" 2>/dev/null || echo "missing missing")
  INTEG=${CNT% *}; DIS=${CNT#* }
  if [ "$INTEG" != 0 ]; then
    log "FAIL $DS $C: integrity failures (input sha256 / label): $INTEG (see $OUT/mismatches.json)"; FAILED=1
  else
    # a plaintext/HE argmax disagreement on a verified input is an experimental result, counted in comparison_summary.json
    log "ok $DS $C: inputs/labels/checkpoints verified; plaintext/HE argmax disagreements: $DIS (result, see $OUT/mismatches.json)"
  fi
done
exit $FAILED
