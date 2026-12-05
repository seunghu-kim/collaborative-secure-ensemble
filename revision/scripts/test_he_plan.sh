#!/usr/bin/env bash
# Light test of the multi-machine path (revision/scripts/he_plan.py + he_batch.sh JOB=...), no HE inference:
# a fixture out-root with a 10-entry index list and one MNIST n=2 checkpoint set used for three conditions.
#
#   revision/scripts/test_he_plan.sh <MNIST go ckpt dir with model_params1.json, model_params2.json>
#
# Checks
#  1. plan: every condition covers [0, 10) exactly once; balanced -> Mac [0, 3), servers the rest; other conditions
#     servers only; unique job ids; expected checkpoint sha256 / index list recorded; an undecided sigma^2 gives
#     NOT READY jobs without a command
#  2. dry run through the real runner: every ready job of every machine writes its own __job-<id> directory whose
#     manifest selects exactly its planned range, with the planned profile and sigma^2
#  3. aggregate on synthetic compare outputs built from those manifests: complete conditions and an argmax
#     disagreement kept as a result; then each fault alone is detected: a sample stopped by the time budget, a sample
#     failed after retries, a stale comparison, an input/label integrity failure, a wrong sigma^2, a wrong checkpoint,
#     a wrong range (duplicate indices), a dirty tree / other Go source hash, a job directory on two machines, an
#     unplanned job directory; the Mac timing table holds only the Mac jobs
set -uo pipefail
CK_SRC=${1:?MNIST go checkpoint dir}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/he_plan_test.XXXXXX")
trap 'rm -rf "$T"' EXIT
BIN=$T/bin; mkdir -p "$BIN"
PASS=0; FAIL=0
ok() { echo "PASS $*"; PASS=$((PASS+1)); }
bad() { echo "FAIL $*"; FAIL=$((FAIL+1)); }
P="python3 $REPO/revision/scripts/he_plan.py"

(cd "$REPO/cnn/mnist/go_inference" && go build -o "$BIN/revrun_mnist" ./cmd/revrun) || { echo "build failed"; exit 1; }
S2=$(python3 -c 'print(200*2**126)')
python3 - "$T" "$CK_SRC" "$S2" <<'EOF'
import hashlib, json, os, shutil, struct, sys
t, ck, s2 = sys.argv[1:]
order = [7, 3, 11, 0, 5, 9, 2, 8, 4, 6]
sha = hashlib.sha256(b"".join(struct.pack("<q", v) for v in order)).hexdigest()
for m in ("ref", "mac", "s1", "s2"):            # one out-root per machine (same bundle), ref = for the plan
    o = os.path.join(t, "O_" + m)
    for cond in ("n2_balanced", "n2_dir0.5", "n2_dir0.1"):
        run = os.path.join(o, f"runs/mnist/{cond}/seed0/ours_bs_er_b0.5")
        os.makedirs(os.path.join(run, "go"))
        for i in (1, 2):
            shutil.copy(os.path.join(ck, f"model_params{i}.json"), os.path.join(run, "go"))
        json.dump({"status": "complete", "selected_by_val": True, "test_evaluated": True}, open(os.path.join(run, "meta.json"), "w"))
    os.makedirs(os.path.join(o, "he/indices")); os.makedirs(os.path.join(o, "he/queries"))
    json.dump({"dataset": "mnist", "sha256": sha, "order": order}, open(os.path.join(o, "he/indices/mnist_seed0.json"), "w"))
    json.dump({"dataset": "mnist", "dim": 784, "k": 10, "preprocessing_id": "fixture", "mean": [0.1307], "std": [0.3081],
               "index_list": "he/indices/mnist_seed0.json", "index_list_sha256": sha, "shape_chw": [1, 28, 28]},
              open(os.path.join(o, "he/queries/mnist_seed0.json"), "w"))
    with open(os.path.join(o, "he/queries/mnist_seed0.csv"), "w") as f:
        f.write(",".join(["index", "label"] + [f"raw{j}" for j in range(784)] + [f"x{j}" for j in range(784)]) + "\n")
        for v in sorted(order):
            f.write(",".join([str(v), str(v % 10)] + ["0"] * 784 + ["0.0"] * 784) + "\n")
json.dump({"k_total": 10, "mac_machine": "mac", "mac_range": [0, 3], "encode": "big256", "scale": "exact",
           "release_keys": 1, "gomemlimit": "8GiB",
           "conditions": [
               {"dataset": "mnist", "condition": "n2_balanced", "profile": "N15-D100", "sigma2": s2, "est_query_s": 23},
               {"dataset": "mnist", "condition": "n2_dir0.5", "profile": "N15-D100", "sigma2": s2, "est_query_s": 23},
               {"dataset": "mnist", "condition": "n2_dir0.1", "profile": None, "sigma2": None}]},
          open(os.path.join(t, "conditions.json"), "w"))
EOF

# 1. plan
$P plan --conditions "$T/conditions.json" --servers s1,s2 --chunk 4 --out-root "$T/O_ref" --allow-subset --out "$T/plan.json" >/dev/null \
  && ok "plan written" || bad "plan"
$P plan --conditions "$T/conditions.json" --servers s1,s2 --out "$T/x.json" >/dev/null 2>&1 \
  && bad "plan accepted a conditions file without all 36 conditions" || ok "plan refuses an incomplete conditions file"
python3 - "$T/plan.json" <<'EOF' && ok "plan: coverage, Mac range, servers only elsewhere, expected values, NOT READY" || bad "plan content"
import json, sys
p = json.load(open(sys.argv[1]))
J = p["jobs"]
assert len({j["id"] for j in J}) == len(J)
for cond in ("n2_balanced", "n2_dir0.5", "n2_dir0.1"):
    js = [j for j in J if j["condition"] == cond]
    assert sorted(x for j in js for x in range(j["offset"], j["offset"] + j["k"])) == list(range(10)), cond
mac = [j for j in J if j["machine"] == "mac"]
assert [(j["condition"], j["range"]) for j in mac] == [("n2_balanced", [0, 3])], mac
assert {j["machine"] for j in J if j["condition"] != "n2_balanced"} <= {"s1", "s2"}
assert all(not j["ready"] for j in J if j["condition"] == "n2_dir0.1")
assert all(j["ready"] and j["flooding"].startswith("exact-sigma2:") for j in J if j["condition"] != "n2_dir0.1")
assert p["expected_datasets"]["mnist"]["order"] == [7, 3, 11, 0, 5, 9, 2, 8, 4, 6]
assert len(p["expected_checkpoints"]["mnist/n2_balanced"]["checkpoint_sha256"]) == 2
EOF
for m in mac s1 s2; do $P commands --plan "$T/plan.json" --machine $m --hours 1 --dry-run > "$T/cmd_$m.sh" || bad "commands $m"; done
grep -q "NOT READY" "$T/cmd_s1.sh" "$T/cmd_s2.sh" && ! grep -v '^#' "$T"/cmd_*.sh | grep -q n2_dir0.1 \
  && ok "undecided condition: NOT READY lines, no command" || bad "NOT READY handling"

# 2. dry run on each machine (its own out-root), the real runner writes the manifests
for m in mac s1 s2; do
  (cd "$REPO" && O=$T/O_$m BIN=$BIN PY=python3 bash "$T/cmd_$m.sh") > "$T/dry_$m.log" 2>&1 || { bad "dry run $m"; tail -5 "$T/dry_$m.log"; }
done
python3 - "$T" <<'EOF' && ok "dry run: one __job-<id> directory per ready job, planned range / profile / sigma^2 in its manifest" || bad "dry-run manifests"
import glob, json, os, sys
t = sys.argv[1]
p = json.load(open(os.path.join(t, "plan.json")))
order = p["expected_datasets"]["mnist"]["order"]
for j in p["jobs"]:
    ds = glob.glob(os.path.join(t, "O_*", "he/runs/main/mnist", f"*__job-{j['id']}"))
    if not j["ready"]:
        assert not ds, j; continue
    assert len(ds) == 1 and f"/O_{j['machine']}/" in ds[0], (j, ds)
    m = json.load(open(os.path.join(ds[0], "manifest.json")))
    assert m["index_order_prefix"] == order[j["offset"]:j["offset"] + j["k"]], (j, m["index_order_prefix"])
    assert m["index_offset"] == j["offset"] and m["k"] == j["k"]
    assert m["ckks"]["profile"] == j["profile"] and m["flooding"]["sigma2"] == j["sigma2"]
    assert [m["numerics"]["encoding"], m["numerics"]["scale_mode"]] == ["big256", "exact"] and m["memory"]["release_eval_keys"]
EOF
O=$T/O_mac BIN=$BIN PY=python3 JOB=x K=3 DRY_RUN=1 bash "$REPO/revision/scripts/he_batch.sh" mnist N15-D100 legacy 1 n2_balanced n2_dir0.5 >/dev/null 2>&1 \
  && bad "JOB with two conditions accepted" || ok "he_batch: JOB needs exactly one condition"

# 3. aggregate: synthetic runner + compare outputs on copies of the dry-run directories
python3 - "$T" <<'EOF'
import glob, json, os, shutil, sys
t = sys.argv[1]
base = os.path.join(t, "collect_base")
for m in ("mac", "s1", "s2"):
    for d in glob.glob(os.path.join(t, f"O_{m}", "he/runs/main/mnist", "*__job-*")):
        dst = os.path.join(base, m, "mnist", os.path.basename(d))
        shutil.copytree(d, dst)
        man = json.load(open(os.path.join(dst, "manifest.json")))
        man["code_version"].update(git_commit="c" * 40, git_dirty=False, source_sha256="s" * 64)   # one fixed code state
        json.dump(man, open(os.path.join(dst, "manifest.json"), "w"))
        with open(os.path.join(dst, "segments.jsonl"), "w") as f:
            f.write(json.dumps({"segment": 0, "setup": {"wall_ms": 30000.0}, "hardware": {"cpu_model": "fixture"}}) + "\n")
        hdr = ["index", "label", "label_go", "input_sha_match", "pred_plain", "pred_he", "correct_plain", "correct_he",
               "argmax_agree", "max_abs_err", "plain_margin"] + [f"plain_{c}" for c in range(10)] + [f"he_{c}" for c in range(10)]
        with open(os.path.join(dst, "samples.jsonl"), "w") as fs, open(os.path.join(dst, "comparison.csv"), "w") as fc:
            fc.write(",".join(hdr) + "\n")
            for i in man["index_order_prefix"]:
                lab = i % 10
                pl = [0.0] * 10; pl[lab] = 5.0
                he = [x + 0.01 for x in pl]
                if i == 9 and "n2_dir0.5" in dst:
                    he[(lab + 1) % 10] = 6.0                 # argmax disagreement on a verified input: a result
                ph = max(range(10), key=lambda c: he[c])
                fs.write(json.dumps({"index": i, "label": lab, "runner_wall_ms": 21000.0,
                                     "csp": {"inference_total_ms": 18000.0}, "client": {"total_ms": 20000.0}}) + "\n")
                fc.write(",".join(map(str, [i, lab, lab, True, lab, ph, 1, int(ph == lab), int(ph == lab),
                                            max(abs(a - b) for a, b in zip(pl, he)), 5.0] + pl + he)) + "\n")
EOF
agg() {  # agg <name> <python mutation of directory c>  -> aggregate output in $T/agg_<name>, exit code in $RC
  rm -rf "$T/c_$1"; cp -R "$T/collect_base" "$T/c_$1"
  python3 - "$T/c_$1" "$2" <<'EOF'
import csv, glob, json, os, shutil, sys
c, code = sys.argv[1:]
def job(jid):
    d = glob.glob(os.path.join(c, "*", "mnist", f"*__job-{jid}"))
    assert len(d) == 1, (jid, d); return d[0]
def man(jid, f):
    p = os.path.join(job(jid), "manifest.json"); m = json.load(open(p)); f(m); json.dump(m, open(p, "w"))
def drop(jid, idx, keep_compare=False):
    d = job(jid)
    s = [l for l in open(os.path.join(d, "samples.jsonl")) if json.loads(l)["index"] != idx]
    open(os.path.join(d, "samples.jsonl"), "w").writelines(s)
    if not keep_compare:
        r = open(os.path.join(d, "comparison.csv")).readlines()
        open(os.path.join(d, "comparison.csv"), "w").writelines([r[0]] + [x for x in r[1:] if int(x.split(",")[0]) != idx])
def cmpset(jid, idx, col, val):
    p = os.path.join(job(jid), "comparison.csv"); rows = list(csv.DictReader(open(p)))
    for r in rows:
        if int(r["index"]) == idx: r[col] = val
    w = csv.DictWriter(open(p, "w", newline=""), fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
exec(code)
EOF
  $P aggregate --plan "$T/plan.json" --collect "$T/c_$1" --out "$T/agg_$1" > "$T/agg_$1.log" 2>&1; RC=$?
}
probs() { python3 -c "import json,sys; print(' '.join(sorted({p['kind'] for p in json.load(open(sys.argv[1]))})))" "$T/agg_$1/problems.json"; }
cstat() { python3 -c "import csv,sys; print(' '.join(r['condition']+':'+r['status'] for r in csv.DictReader(open(sys.argv[1]))))" "$T/agg_$1/conditions.csv"; }
J() { python3 -c "import json,sys; p=json.load(open(sys.argv[1])); print([j['id'] for j in p['jobs'] if j['condition']==sys.argv[2] and j['offset']==int(sys.argv[3])][0])" "$T/plan.json" "$1" "$2"; }
JB0=$(J n2_balanced 0); JB3=$(J n2_balanced 3); JD0=$(J n2_dir0.5 0); JD4=$(J n2_dir0.5 4)

agg clean "pass"
[ "$(probs clean)" = "" ] && [ "$(cstat clean)" = "n2_balanced:complete n2_dir0.5:complete n2_dir0.1:not ready" ] && [ $RC = 1 ] \
  && python3 - "$T/agg_clean" <<'EOF' && ok "clean: 2 complete (200-style coverage), undecided = not ready, argmax disagreement kept as a result" || bad "clean: $(probs clean) / $(cstat clean) rc $RC"
import csv, sys
r = {x["condition"]: x for x in csv.DictReader(open(sys.argv[1] + "/conditions.csv"))}
assert r["n2_dir0.5"]["argmax_disagree_indices"] == "9" and r["n2_dir0.5"]["valid_unique"] == "10", r
assert r["n2_balanced"]["argmax_agree"] == "10" and r["n2_balanced"]["missing"] == "0"
t = list(csv.DictReader(open(sys.argv[1] + "/mac_timing.csv")))
assert len(t) == 1 and t[0]["condition"] == "n2_balanced" and t[0]["timed"] == "3" and t[0]["range"] == "0-3", t
assert float(t[0]["csp_inference_s_mean"]) == 18.0 and float(t[0]["end_to_end_s_mean"]) == 20.0 and t[0]["setup_s_per_segment"] == "30.0"
EOF
check() {  # check <name> <mutation> <expected problem kinds (space separated, sorted) or ""> <expected condition status string>
  agg "$1" "$2"
  if [ "$(probs "$1")" = "$3" ] && [ "$(cstat "$1")" = "$4" ] && [ $RC = 1 ]; then ok "$1 -> [$3] $4"; else bad "$1: got [$(probs "$1")] $(cstat "$1") rc $RC"; fi
}
INC="n2_balanced:incomplete n2_dir0.5:complete n2_dir0.1:not ready"
INC2="n2_balanced:complete n2_dir0.5:incomplete n2_dir0.1:not ready"
check budget_stop "drop('$JB3', 5)" "" "$INC"
check failed_retries "drop('$JB3', 5); open(os.path.join(job('$JB3'), 'failures.jsonl'), 'w').write(json.dumps({'index': 5, 'attempt': 3})+'\n')" "" "$INC"
check stale_compare "drop('$JB3', 5, keep_compare=True)" "COMPARE_STALE" "$INC"
check integrity "cmpset('$JD0', 3, 'input_sha_match', 'False')" "INTEGRITY_FAILURE" "$INC2"
check label "cmpset('$JD0', 3, 'label_go', '4')" "INTEGRITY_FAILURE" "$INC2"
check sigma2 "man('$JD4', lambda m: m['flooding'].update(sigma2='1'))" "MANIFEST_MISMATCH" "$INC2"
check checkpoint "man('$JB0', lambda m: m['checkpoints'][0].update(sha256='0'*64))" "CHECKPOINT_DIFFERS_ACROSS_JOBS MANIFEST_MISMATCH" "$INC"
check dirty "man('$JD4', lambda m: m['code_version'].update(git_dirty=True))" "CODE_DIRTY_OR_UNKNOWN" "$INC2"
check source_hash "man('$JD4', lambda m: m['code_version'].update(source_sha256='t'*64))" "GO_SOURCE_HASH_DIFFERS" "n2_balanced:incomplete n2_dir0.5:incomplete n2_dir0.1:not ready"
check two_machines "shutil.copytree(job('$JD4'), os.path.join(c, 'mac', 'other', os.path.basename(job('$JD4'))))" "DUPLICATE_RUN_DIR WRONG_MACHINE" "$INC2"
check unplanned "shutil.copytree(job('$JD4'), job('$JD4').replace('__job-$JD4', '__job-j999-s1'))" "UNPLANNED_JOB_DIR" "$INC2"
# a wrong range: the job of [4, 8) ran entries [0, 4) -> its manifest and the duplicated indices are reported
check wrong_range "import shutil as S; d=job('$JD4'); S.rmtree(d); S.copytree(job('$JD0'), d.replace('__job-$JD4', '__job-$JD4'))" \
  "DUPLICATE_INDEX MANIFEST_MISMATCH" "$INC2"

echo "passed $PASS, failed $FAIL"
[ $FAIL = 0 ]
