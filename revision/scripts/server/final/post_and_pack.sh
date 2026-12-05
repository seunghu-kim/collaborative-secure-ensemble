#!/usr/bin/env bash
# Official stages in the FINAL root after assemble_final_root.py --apply (RECONSTRUCTED from the commands run on
# 2026-12-04 22:51-22:56 KST, in the same order). Not executed in this form; every command below was.
#   source env.example.sh (edited)  ;  bash post_and_pack.sh
# Needs: REPO, CSE_DATA_ROOT, CSE_OLD_ROOT, CSE_STAB_ROOT; FINAL = $CSE_STAB_ROOT/cse_outputs unless CSE_FINAL_ROOT.
set -euo pipefail
: "${REPO:?}" "${CSE_DATA_ROOT:?}" "${CSE_OLD_ROOT:?}" "${CSE_STAB_ROOT:?}"
FINAL=${CSE_FINAL_ROOT:-$CSE_STAB_ROOT/cse_outputs}
HERE=$(cd "$(dirname "$0")/.." && pwd)            # revision/scripts/server
export CSE_OUT_ROOT=$FINAL OMP_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0 GPUS="${GPUS:-0 1}"
cd "$REPO/revision"
# 1. official stage passes: every run is reused (fingerprint + code hash); nothing is trained
for st in main ablation aux; do bash scripts/server_run.sh $st; done
# 2. post: evaluate --write (reload .pt / Go JSON, re-check stored accuracy), dropout, aggrules, aggregate
bash scripts/server_run.sh post
# 3. stability audit of the final root -> $FINAL/stability_audit/units.csv, then per-run / per-group summary
python "$HERE/audit/stability_audit.py"
python "$HERE/final/stability_summary.py" "$FINAL"
# 4. audit of the ORIGINAL root written into the final root (the original root's own audit files untouched)
D=$FINAL/stability_selection/superseded_audit; mkdir -p "$D"
sed "s#DST = os.path.join(OUT, \"stability_audit\")#DST = \"$D\"#" "$HERE/audit/stability_audit.py" > "$D/../audit_old.tmp.py"
CSE_OUT_ROOT=$CSE_OLD_ROOT python "$D/../audit_old.tmp.py"; rm "$D/../audit_old.tmp.py"
# 5. read-only verification (design-based completeness, evaluate log, HE inputs vs original root)
python "$HERE/final/verify_final_root.py" "$FINAL" --old "$CSE_OLD_ROOT" --repo "$REPO"
# 6. reports (SERVER_REPORT_FINAL.md etc.) were written by hand at this point, then the pack:
cd "$(dirname "$FINAL")"
OUT=$(basename "$FINAL")_$(TZ=Asia/Seoul date +%Y%m%d_%H%M).tar.gz
tar --exclude "$(basename "$FINAL")/_cuda_check" -I "pigz -p 16" -cf "$OUT.partial" "$(basename "$FINAL")"
mv "$OUT.partial" "$OUT"; pigz -t "$OUT"; ls -l "$OUT"; sha256sum "$OUT"; tar -tzf "$OUT" | wc -l
