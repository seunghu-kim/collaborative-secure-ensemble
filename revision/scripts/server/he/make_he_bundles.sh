#!/usr/bin/env bash
# HE input bundles (Ours BS+ER seed 0, 9 conditions per dataset: meta, metrics, go/ JSON, split seed0, selected.json)
# RECONSTRUCTED from the commands run on 2026-12-04 18:23-19:03 KST in the ORIGINAL root. The run list was the 36
# dirs that pass check E of final/verify_final_root.py. .pt and test_logits are left out.
#   bash make_he_bundles.sh <out_root> <dest_dir>
set -euo pipefail
O=$1; DEST=$2; TMP=$(mktemp -d)
cd "$O"
for ds in mnist fmnist svhn cifar10; do
  DIRS=$(for c in n{2,5,10}_{balanced,dir0.5,dir0.1}; do echo runs/$ds/$c/seed0/ours_bs_er_b*; done)
  [ "$(echo "$DIRS" | wc -l)" = 9 ] || { echo "expected 9 dirs for $ds"; exit 1; }
  FILES=$(for d in $DIRS; do echo $d/meta.json $d/metrics.json $d/go; done)
  { echo "HE-only bundle: $ds Ours BS+ER seed-0, 9 conditions (go JSON + meta). .pt/test_logits omitted. $(TZ=Asia/Seoul date '+%F %T KST')"; echo
    for d in $DIRS; do sha256sum $d/go/model_params*.json; done
    sha256sum tuning/$ds/selected.json splits/$ds/seed0/*.json; } > "$TMP/HE_MANIFEST_$ds.txt"
  T=$DEST/he_${ds}_seed0_9cond.tar.xz
  tar -cf - -C "$O" $FILES splits/$ds/seed0 tuning/$ds/selected.json -C "$TMP" HE_MANIFEST_$ds.txt | xz -9 -T16 > "$T"
  printf "%s %s %s\n" "$(stat -c %s "$T")" "$(sha256sum "$T" | cut -c1-64)" "$T"
done
rm -rf "$TMP"
