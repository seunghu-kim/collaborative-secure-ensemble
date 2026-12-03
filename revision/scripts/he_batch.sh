#!/usr/bin/env bash
# Day-sized, resumable HE runs for the main table: Ours seed-0 checkpoints of the 9 conditions of
# one dataset, the same fixed first-K official test inputs for every condition.
#
#   revision/scripts/he_batch.sh <dataset> <profile> <flooding> <hours> [conditions...]
#
#   dataset    mnist | fmnist | svhn | cifar10
#   profile    CKKS profile of the runner (runner | N15-D60 (MNIST) | ...), chosen by the authors
#   flooding   legacy | exact-pow2:<log2 sigma> | wide:<a>,<b> | uniform:<log2 B>
#   hours      wall-time budget of this invocation; no new sample starts after it (the runner's
#              --stop-after). Rerun the same command the next day: finished indices are skipped.
#   conditions default: n2_balanced n2_dir0.5 n2_dir0.1 n5_... n10_...  (9 conditions)
#
# Environment
#   O     out-root of the training outputs (runs/, he/queries/, he/indices/); results go to
#         $O/he/runs/main/<dataset>/<condition>_seed0_<tag>__<profile>__<flooding>/
#   BIN   directory with revrun_<dataset> (go build -o $BIN/revrun_<ds> ./cmd/revrun)
#   K     samples per condition (default 200)
#   PY    python with cse_rev (for the checkpoint lookup and the comparison)
#   ALLOW_VERIFICATION=1  accept functional-verification checkpoints (pipeline tests only)
#
# A condition whose directory already holds a manifest with another checkpoint / profile /
# flooding / code is refused by the runner (pkg/revexp compatible()), so results never mix.
set -euo pipefail
DS=$1; PROFILE=$2; FLOOD=$3; HOURS=$4; shift 4
CONDS=("$@")
if [ ${#CONDS[@]} -eq 0 ]; then
  CONDS=(n2_balanced n2_dir0.5 n2_dir0.1 n5_balanced n5_dir0.5 n5_dir0.1 n10_balanced n10_dir0.5 n10_dir0.1)
fi
: "${O:?set O to the out-root}"; : "${BIN:?set BIN}"; K=${K:-200}; PY=${PY:-python}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
END=$(( $(date +%s) + ${HOURS%.*} * 3600 ))
FTAG=$(echo "$FLOOD" | tr ':,' '__')

for C in "${CONDS[@]}"; do
  NOW=$(date +%s); LEFT=$(( END - NOW ))
  if [ $LEFT -le 60 ]; then echo "budget used; stop before $C"; break; fi
  N=${C%%_*}; N=${N#n}
  # the Ours run of seed 0 selected by validation (exactly one)
  CK=$(cd "$REPO/revision" && $PY - "$O" "$DS" "$C" "${ALLOW_VERIFICATION:-0}" <<'EOF'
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
)
  TAG=$(basename "$CK")
  OUT="$O/he/runs/main/$DS/${C}_seed0_${TAG}__${PROFILE}__${FTAG}"
  echo "== $DS $C: ckpt $CK -> $OUT (budget left ${LEFT}s)"
  "$BIN/revrun_$DS" --queries "$O/he/queries/${DS}_seed0.csv" --ckpt-dir "$CK/go" --n "$N" --k "$K" \
      --profile "$PROFILE" --flooding "$FLOOD" --layer-profile none --stop-after "${LEFT}s" \
      --out "$OUT" --tag "main HE: $DS $C seed0 $TAG $PROFILE $FLOOD" --repo-root "$REPO"
  (cd "$REPO/revision" && $PY -m cse_rev.he_queries compare --out-root "$O" --run-dir "$OUT") || true
done
