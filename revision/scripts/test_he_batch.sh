#!/usr/bin/env bash
# Light test of revision/scripts/he_batch.sh (no HE inference): a fixture out-root with a 10-entry index list,
# two copied MNIST checkpoints and a fake query CSV.
#
#   [PYN=<python with cse_rev deps>] revision/scripts/test_he_batch.sh <MNIST go ckpt dir with model_params1.json, model_params2.json>
#
# Checks
#  1. options reach the runner and its manifest (dry run): encode, scale, exact sigma^2, release-eval-keys,
#     GOMEMLIMIT, GOGC, offset; the output directory name carries the non-default settings
#  2. Mac / server split: OFFSET=0 K=5 and OFFSET=5 K=5 select disjoint ranges whose union is the fixed list
#  3. a directory is not resumed with another memory setting (GOMEMLIMIT) or another sigma^2
#  4. an input sha256 / label / checkpoint mismatch and a runner failure make the batch exit 1 and log FAIL; a
#     plaintext/HE argmax disagreement on a verified input is counted as a result (exit 0); the real compare
#     classifies a synthetic run correctly; the default call (no new options) still uses the old directory name
set -uo pipefail
CK_SRC=${1:?MNIST go checkpoint dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/he_batch_test.XXXXXX")
trap 'rm -rf "$T"' EXIT
O=$T/out; BIN=$T/bin; mkdir -p "$BIN"
PASS=0; FAIL=0
PYN=${PYN:-python}   # python with numpy/pandas (cse_rev) for the real-compare check
ok() { echo "PASS $*"; PASS=$((PASS+1)); }
bad() { echo "FAIL $*"; FAIL=$((FAIL+1)); }

(cd "$REPO/cnn/mnist/go_inference" && go build -o "$BIN/revrun_mnist" ./cmd/revrun) || { echo "build failed"; exit 1; }
python3 - "$O" "$CK_SRC" <<'EOF'
import hashlib, json, os, shutil, struct, sys
o, ck = sys.argv[1:]
run = os.path.join(o, "runs/mnist/n2_balanced/seed0/ours_bs_er_b0.5")
os.makedirs(os.path.join(run, "go"))
for i in (1, 2):
    shutil.copy(os.path.join(ck, f"model_params{i}.json"), os.path.join(run, "go"))
json.dump({"status": "complete", "selected_by_val": True, "test_evaluated": True}, open(os.path.join(run, "meta.json"), "w"))
order = [7, 3, 11, 0, 5, 9, 2, 8, 4, 6]          # fixed list (fixture of the 200-entry list)
sha = hashlib.sha256(b"".join(struct.pack("<q", v) for v in order)).hexdigest()
os.makedirs(os.path.join(o, "he/indices")); os.makedirs(os.path.join(o, "he/queries"))
json.dump({"dataset": "mnist", "sha256": sha, "order": order}, open(os.path.join(o, "he/indices/mnist_test.json"), "w"))
json.dump({"dataset": "mnist", "dim": 784, "preprocessing_id": "fixture", "mean": [0.1307], "std": [0.3081],
           "index_list": "he/indices/mnist_test.json", "index_list_sha256": sha, "shape_chw": [1, 28, 28]},
          open(os.path.join(o, "he/queries/mnist_seed0.json"), "w"))
with open(os.path.join(o, "he/queries/mnist_seed0.csv"), "w") as f:
    f.write(",".join(["index", "label"] + [f"raw{j}" for j in range(784)] + [f"x{j}" for j in range(784)]) + "\n")
    for v in sorted(order):
        f.write(",".join([str(v), "0"] + ["0"] * 784 + ["0.0"] * 784) + "\n")
EOF
S2=$(python3 -c 'print(200*2**126)')
man() { python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print(json.dumps(eval(sys.argv[2])))" "$1" "$2"; }
B="$REPO/revision/scripts/he_batch.sh"

# 1. options -> command and manifest
out=$(O=$O BIN=$BIN PY=python3 K=5 OFFSET=0 ENCODE=big256 SCALE=exact RELEASE_KEYS=1 GOMEMLIMIT=40GiB GOGC=100 DRY_RUN=1 \
      bash "$B" mnist N15-D100 "exact-sigma2:$S2" 1 n2_balanced 2>&1); rc=$?
D=$(ls -d "$O"/he/runs/main/mnist/n2_balanced_* | head -1)
[ $rc = 0 ] && ok "dry run exit 0" || { bad "dry run exit $rc"; echo "$out"; }
case "$D" in *__enc-big256_scale-exact__mem-rel1_gml-40GiB_gogc-100) ok "directory carries numerics + memory: $(basename "$D")";; *) bad "directory name $D";; esac
[ "$(man "$D/manifest.json" "m['numerics']['encoding'], m['numerics']['scale_mode']")" = '["big256", "exact"]' ] && ok "manifest numerics" || bad "manifest numerics"
[ "$(man "$D/manifest.json" "m['memory']")" = '{"release_eval_keys": true, "gomemlimit_env": "40GiB", "gogc_env": "100"}' ] && ok "manifest memory" || bad "manifest memory $(man "$D/manifest.json" "m['memory']")"
[ "$(man "$D/manifest.json" "m['flooding']['sigma2']")" = "\"$S2\"" ] && ok "manifest exact sigma^2" || bad "manifest sigma2"
[ "$(man "$D/manifest.json" "m['ckks']['profile']")" = '"N15-D100"' ] && ok "manifest profile" || bad "manifest profile"
grep -q -- "--encode big256 --scale exact --offset 0 --release-eval-keys --dry-run" <<<"$(man "$D/manifest.json" "m['runner_cmd']")" && ok "runner command carries the options" || bad "runner command"

# 2. Mac 0..5 / server 5..10 split
for off in 0 5; do O=$O BIN=$BIN PY=python3 K=5 OFFSET=$off DRY_RUN=1 bash "$B" mnist runner legacy 1 n2_balanced >/dev/null 2>&1 || bad "split dry run offset $off"; done
A=$(man "$O/he/runs/main/mnist/n2_balanced_seed0_ours_bs_er_b0.5__runner__legacy/manifest.json" "m['index_order_prefix']")
Bv=$(man "$O/he/runs/main/mnist/n2_balanced_seed0_ours_bs_er_b0.5__runner__legacy__idx5-10/manifest.json" "m['index_order_prefix']")
python3 - "$A" "$Bv" <<'EOF' && ok "split disjoint and complete: Mac $A server $Bv" || bad "split $A / $Bv"
import json, sys
a, b = json.loads(sys.argv[1]), json.loads(sys.argv[2])
order = [7, 3, 11, 0, 5, 9, 2, 8, 4, 6]
sys.exit(0 if a == order[:5] and b == order[5:] and not set(a) & set(b) else 1)
EOF

# 3. resume with another memory setting / sigma^2 is refused
# another sigma^2 would get another directory name in the batch script; run the runner on the same directory
"$BIN/revrun_mnist" --queries "$O/he/queries/mnist_seed0.csv" --ckpt-dir "$O/runs/mnist/n2_balanced/seed0/ours_bs_er_b0.5/go" --n 2 --k 5 \
   --profile N15-D100 --flooding "exact-sigma2:$S2" --encode big256 --scale exact --release-eval-keys --dry-run --out "$D" >/dev/null 2>&1 \
   && bad "resume with GOMEMLIMIT unset was accepted" || ok "resume with another memory setting refused"
GOMEMLIMIT=40GiB GOGC=100 "$BIN/revrun_mnist" --queries "$O/he/queries/mnist_seed0.csv" --ckpt-dir "$O/runs/mnist/n2_balanced/seed0/ours_bs_er_b0.5/go" --n 2 --k 5 \
   --profile N15-D100 --flooding "exact-sigma2:$((S2+1))" --encode big256 --scale exact --release-eval-keys --dry-run --out "$D" >/dev/null 2>&1 \
   && bad "resume with another sigma^2 was accepted" || ok "resume with another sigma^2 refused"

# 4. failures vs results: stub runner + stub comparison; a failing runner; the real compare on a fixture run
mkdir -p "$T/stub"
cat > "$T/stub/revrun_mnist" <<'EOF'
#!/usr/bin/env bash
out=""; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done
mkdir -p "$out"; echo "stub runner"; exit ${STUB_RC:-0}
EOF
chmod +x "$T/stub/revrun_mnist"
# stub comparison: STUB_CMP=disagree -> one argmax disagreement on verified inputs (exit 0, as compare);
# integrity -> input/label failure (exit 1, as compare); integrity0 -> integrity entry but exit 0 (defensive)
cat > "$T/py" <<'EOF'
#!/usr/bin/env bash
if [ "${1:-}" = -m ]; then
  rd=""; while [ $# -gt 0 ]; do [ "$1" = --run-dir ] && rd=$2; shift; done
  case "${STUB_CMP:-disagree}" in
    disagree)   echo '{"indices": [3], "rerun": "x", "argmax_disagree": [3], "integrity_failures": []}' > "$rd/mismatches.json"; exit 0;;
    integrity)  echo '{"indices": [3], "rerun": "x", "argmax_disagree": [], "integrity_failures": [3]}' > "$rd/mismatches.json"; echo "integrity failure"; exit 1;;
    integrity0) echo '{"indices": [3], "rerun": "x", "argmax_disagree": [], "integrity_failures": [3]}' > "$rd/mismatches.json"; exit 0;;
  esac
fi
exec python3 "$@"
EOF
chmod +x "$T/py"
STUB_CMP=disagree O=$O BIN=$T/stub PY=$T/py K=5 bash "$B" mnist runner legacy 1 n2_balanced >/dev/null 2>&1; rc=$?
[ $rc = 0 ] && grep -q "ok mnist n2_balanced: inputs/labels/checkpoints verified; plaintext/HE argmax disagreements: 1" "$O/he/runs/main/mnist/batch.log" \
  && ok "argmax disagreement on verified input -> exit 0, counted as a result" || bad "argmax disagreement rc $rc"
STUB_CMP=integrity O=$O BIN=$T/stub PY=$T/py K=5 bash "$B" mnist runner legacy 1 n2_balanced >/dev/null 2>&1; rc=$?
[ $rc = 1 ] && grep -q "FAIL mnist n2_balanced: plaintext comparison failed" "$O/he/runs/main/mnist/batch.log" && ok "input/label integrity failure (compare exit) -> exit 1 + FAIL" || bad "integrity rc $rc"
STUB_CMP=integrity0 O=$O BIN=$T/stub PY=$T/py K=5 bash "$B" mnist runner legacy 1 n2_balanced >/dev/null 2>&1; rc=$?
[ $rc = 1 ] && grep -q "FAIL mnist n2_balanced: integrity failures (input sha256 / label): 1" "$O/he/runs/main/mnist/batch.log" && ok "integrity entry in mismatches.json -> exit 1 + FAIL" || bad "integrity0 rc $rc"
STUB_RC=3 O=$O BIN=$T/stub PY=$T/py K=5 bash "$B" mnist runner legacy 1 n2_balanced >/dev/null 2>&1; rc=$?
[ $rc = 1 ] && grep -q "FAIL mnist n2_balanced: runner exit 3" "$O/he/runs/main/mnist/batch.log" && ok "runner failure -> exit 1 + FAIL" || bad "runner failure rc $rc"
[ -d "$O/he/runs/main/mnist/n2_balanced_seed0_ours_bs_er_b0.5__runner__legacy" ] && ok "default call keeps the old directory name" || bad "default directory name"

# real cse_rev.he_queries compare on a synthetic run: index 7 flipped HE argmax (correct input), index 3 wrong
# input sha256, index 11 wrong label, checkpoint hash tampered in a second run
"$PYN" - "$T" "$CK_SRC" "$REPO/revision" <<'EOF' && ok "compare: argmax disagreement counted, sha/label/checkpoint failures exit non-zero" || bad "compare classification"
import hashlib, json, os, shutil, sys
import numpy as np
t, ck, rev = sys.argv[1:]
sys.path.insert(0, rev)
from cse_rev import he_queries as H, common as C
from cse_rev.data import normalize_np
from cse_rev.models import numpy_forward_fn
rng = np.random.default_rng(0)
X = rng.integers(0, 256, (12, 1, 28, 28), dtype=np.uint8); Y = np.arange(12) % 10
H.load_raw = lambda ds, split, root, download=False: (X, Y)
def mk(name, tamper_ck=False):
    rd = os.path.join(t, name); os.makedirs(rd)
    cks = []
    for i in (1, 2):
        p = os.path.join(rd, f"m{i}.json"); shutil.copy(os.path.join(ck, f"model_params{i}.json"), p)
        cks.append({"path": p, "sha256": C.sha256_file(p) if not (tamper_ck and i == 2) else "0" * 64})
    order = [7, 3, 11, 0]
    json.dump({"dataset": "mnist", "index_order_prefix": order, "checkpoints": cks, "repo_root": rd, "owners": 2, "k": 4},
              open(os.path.join(rd, "manifest.json"), "w"))
    fns = [numpy_forward_fn("mnist", c["path"]) for c in cks]
    with open(os.path.join(rd, "samples.jsonl"), "w") as f:
        for i in order:
            xn = normalize_np("mnist", X[[i]]).astype(np.float64)
            z = sum(fn(xn) for fn in fns)[0]
            he = z.copy()
            if i == 7:
                he[np.argsort(z)[-2]] = z.max() + 1.0          # flip the argmax: a result, not a failure
            sha = C.sha256_bytes(xn.reshape(-1).astype("<f8").tobytes())
            if i == 3: sha = "f" * 64
            lab = int(Y[i]) if i != 11 else int(Y[i]) + 1
            f.write(json.dumps({"index": i, "label": lab, "input_sha256": sha, "logits_he": he.tolist()}) + "\n")
    return rd
class A: pass
a = A(); a.out_root = t; a.data_root = t; a.download = False
a.run_dir = mk("cmp_ok")
try:
    H.cmd_compare(a); sys.exit("compare accepted integrity failures")
except SystemExit as e:
    assert "integrity failure" in str(e), e
m = json.load(open(os.path.join(a.run_dir, "mismatches.json")))
assert m["argmax_disagree"] == [7] and sorted(m["integrity_failures"]) == [3, 11], m
s = json.load(open(os.path.join(a.run_dir, "comparison_summary.json")))
assert s["argmax_disagree_indices"] == [7] and s["argmax_agree"] == 3, s
a.run_dir = mk("cmp_ck", tamper_ck=True)
try:
    H.cmd_compare(a); sys.exit("compare accepted a checkpoint hash mismatch")
except SystemExit as e:
    assert "checkpoint hash mismatch" in str(e), e
# only the argmax disagreement: compare returns normally
rd = mk("cmp_clean")
lines = [json.loads(l) for l in open(os.path.join(rd, "samples.jsonl"))]
man = json.load(open(os.path.join(rd, "manifest.json"))); man["index_order_prefix"] = [7, 0]; json.dump(man, open(os.path.join(rd, "manifest.json"), "w"))
a.run_dir = rd; H.cmd_compare(a)
m = json.load(open(os.path.join(rd, "mismatches.json")))
assert m["argmax_disagree"] == [7] and m["integrity_failures"] == [], m
print("compare fixture ok")
EOF

echo "passed $PASS, failed $FAIL"
[ $FAIL = 0 ]
