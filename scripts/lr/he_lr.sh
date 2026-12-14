#!/usr/bin/env bash
# LR HE pipeline of profile LR-N15-D90 (Tables 2, 5, 6 and the Table 3 encrypted accuracy check). Run from the
# repository root on the measurement machine (Mac); nothing here is meant for the training server.
#
#   scripts/lr/he_lr.sh build                       # go build cmd/infer_lr, cmd/diag_lr into $BIN
#   scripts/lr/he_lr.sh val   VALDIR OUT            # validation diagnostics (B_obs) on training-row batches
#   scripts/lr/he_lr.sh sigma OUT                   # b and sigma^2 from all diagnostics in OUT/diag
#   scripts/lr/he_lr.sh time  OUT SIGMA2            # Tables 5/6: 3 datasets x n {2,5,10,20} x {soft, logit}
#   scripts/lr/he_lr.sh check ENSDIR OUT SIGMA2 [SEEDS]   # Table 3 ensembles (cse_lr/export.py), one request each
#
# VALDIR: python -m logistic_regression.cse_lr.calib --dest VALDIR (training rows of the fixed split, never test).
# Env: BIN (default build/lr), WARMUP (2), REPEATS (50), TRIALS (2 key generations per diagnostic), MAXDEC (200).
set -euo pipefail
BIN=${BIN:-build/lr}; WARMUP=${WARMUP:-2}; REPEATS=${REPEATS:-50}; TRIALS=${TRIALS:-2}; MAXDEC=${MAXDEC:-200}
PROFILE=LR-N15-D90
DS="wdbc heart_disease pima"; NS="2 5 10 20"
cmd=${1:?usage}; shift
case $cmd in
build)
  mkdir -p "$BIN"
  (cd logistic_regression/go_inference && go build -o "../../$BIN/infer_lr" ./cmd/infer_lr && go build -o "../../$BIN/diag_lr" ./cmd/diag_lr)
  ls -l "$BIN" ;;
val)
  VAL=${1:?VALDIR}; OUT=${2:?OUT}; mkdir -p "$OUT/diag"
  for ds in $DS; do for n in $NS; do for k in 0 1; do
    "$BIN/diag_lr" --dataset "$ds" --n "$n" --inputs "$VAL/${ds}_val$k.csv" --voting both --trials "$TRIALS" \
      --out "$OUT/diag/${ds}_n${n}_val$k.json" | tee "$OUT/diag/${ds}_n${n}_val$k.log"
  done; done; done ;;
sigma)
  OUT=${1:?OUT}
  python3 - "$OUT" <<'PY'
import glob, json, math, sys
fs = sorted(glob.glob(sys.argv[1] + "/diag/*.json"))
rows = [(json.load(open(f))["max_log2_B_obs"], f) for f in fs]
for v, f in rows: print(f"{v:9.4f}  {f}")
ident = all(r["errors"]["e_out_eq_e_eval_plus_sum_eps"] for f in fs for r in json.load(open(f))["records"])
m = max(v for v, _ in rows); b = math.ceil(m) + 1; s2 = 200 * 2 ** (80 + 2 * b)
res = {"files": len(fs), "identity_e_out_all": ident, "max_log2_B_obs": m, "b_exp": b, "q": 200, "kappa": 40,
       "sigma2": str(s2), "flooding": f"exact-sigma2:{s2}"}
json.dump(res, open(sys.argv[1] + "/sigma.json", "w"), indent=1); print(json.dumps(res, indent=1))
PY
  ;;
time)
  OUT=${1:?OUT}; S2=${2:?SIGMA2}; mkdir -p "$OUT/time"
  for ds in $DS; do for n in $NS; do for v in soft logit; do
    "$BIN/infer_lr" --profile $PROFILE --flooding "exact-sigma2:$S2" --dataset "$ds" --n "$n" --voting "$v" \
      --warmup "$WARMUP" --repeats "$REPEATS" --max-decryptions "$MAXDEC" \
      --out "$OUT/time/${ds}_n${n}_$v.json" --csv "$OUT/time/${ds}_n${n}_$v.csv" | tail -3
  done; done; done ;;
check)
  ENS=${1:?ENSDIR}; OUT=${2:?OUT}; S2=${3:?SIGMA2}; SEEDS=${4:-"0 1 2"}; mkdir -p "$OUT/check"
  for s in $SEEDS; do
    find "$ENS" -name "n*_seed$s.json" | sort | while read -r f; do
      key=$(echo "${f#$ENS/}" | tr '/' '_' | sed 's/\.json$//')
      for v in soft logit; do
        [ -s "$OUT/check/${key}_$v.json" ] && continue
        "$BIN/infer_lr" --profile $PROFILE --flooding "exact-sigma2:$S2" --ensemble "$f" --voting "$v" \
          --warmup 0 --repeats 1 --max-decryptions "$MAXDEC" --out "$OUT/check/${key}_$v.json" | tail -1
      done
    done
  done ;;
*) echo "unknown command $cmd" >&2; exit 2 ;;
esac
