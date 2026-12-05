"""Read-only verification of a final output root (RECONSTRUCTED from the inline checks run on the server on
2026-12-04 22:51-22:56 KST, gathered into one script). Never trains, never writes.

  python verify_final_root.py <final_root> [--old <original_root>] [--repo <repo>]

Checks
  A. expected run directories (built from the design, not from completeness.csv): 4 datasets x
     [9 conditions x (Ours BS+ER, FedAvg, FedProx, SCAFFOLD) + Ideal + ablation CE / BS / CE+ER] x seeds 0,1,2
     + SVHN aux FedAvg/FedProx (1 epoch); all meta status complete; no unexpected run dirs.
  B. results/completeness.csv covers exactly the expected 160 condition x method groups; every group ok,
     seeds {0,1,2}, no duplicates, one hparam_source, one code version.
  C. main_raw.csv: one git commit, one code_sha256 (and, with --repo, equal to that checkout's cse_rev code hash).
  D. logs/post_evaluate.log: one OK line per run (evaluate --write reloaded checkpoints / Go JSON and reproduced
     the stored test accuracy).
  E. Ours BS+ER seed 0, all 36 conditions (HE inputs): exactly one validation-selected main run per condition,
     beta = selected BS+ER beta, hparam_source carries the original selected.json sha, Go JSON and owner .pt
     sha256 equal meta, torch-vs-JSON reload error < 1e-4, test_logits present. With --old: meta, Go JSON,
     owner .pt and test_logits byte-identical to the original root.
  F. stability: stability_audit/final_stability_summary.csv totals (FL main / aux / Ours / Ideal).
  G. BS vs BS+ER: main table rows are the tag ours_bs_er_b* only; ablation rows (ours_bs, ours_ce, ours_ce_er_b*)
     are listed separately for n=10 alpha=0.1.
Exit status 0 only if A-E pass.
"""
import argparse, glob, hashlib, json, os, sys
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--old")
ap.add_argument("--repo")
a = ap.parse_args()
F = a.root
DSS = ["mnist", "fmnist", "svhn", "cifar10"]
NS, PS = (2, 5, 10), ("balanced", "dir0.5", "dir0.1")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
g = lambda b: f"{b:g}"
fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)


def orig_sel(ds):
    p = f"{F}/tuning/{ds}/selected.original.json"
    return p if os.path.exists(p) else f"{F}/tuning/{ds}/selected.json"


beta = {ds: json.load(open(f"{F}/tuning/{ds}/selected.json"))["beta"] for ds in DSS}

# A
exp = []
for ds in DSS:
    b, c = g(beta[ds]["bs_er"]), g(beta[ds]["ce_er"])
    for s in range(3):
        exp.append(f"{ds}/ideal/seed{s}/ideal")
        for n in NS:
            for p in PS:
                d = f"{ds}/n{n}_{p}/seed{s}"
                exp += [f"{d}/ours_bs_er_b{b}", f"{d}/fedavg", f"{d}/fedprox", f"{d}/scaffold"]
        d = f"{ds}/n10_dir0.1/seed{s}"
        exp += [f"{d}/ours_ce", f"{d}/ours_bs", f"{d}/ours_ce_er_b{c}"]
        if ds == "svhn":
            exp += [f"{d}/fedavg__epoch", f"{d}/fedprox__epoch"]
R = f"{F}/runs"
have = {os.path.relpath(r, R) for r, _, f in os.walk(R) if "meta.json" in f}
missing = [e for e in exp if e not in have]
status = pd.Series([json.load(open(f"{R}/{e}/meta.json")).get("status") for e in exp if e in have]).value_counts()
check("A. expected run dirs", not missing and set(have) == set(exp) and dict(status) == {"complete": len(exp)},
      f"expected {len(exp)}, present {len(have)}, status {dict(status)}, missing {missing[:5]}, "
      f"unexpected {sorted(have - set(exp))[:5]}")

# B
c = pd.read_csv(f"{F}/results/completeness.csv")
eg = set()
for ds in DSS:
    eg.add((ds, "ideal"))
    for n in NS:
        for p in PS:
            for m in ("ours", "fedavg", "fedprox", "scaffold"):
                eg.add((ds, n, p, m))
    for l in ("ce", "ce_er", "bs"):
        eg.add((ds, 10, "dir0.1", "ours", l))
got = []
for x in c.itertuples():
    if x.method == "ideal":
        got.append((x.dataset, "ideal"))
    elif x.method == "ours" and x.loss != "bs_er":
        got.append((x.dataset, int(x.n), x.partition, "ours", x.loss))
    else:
        got.append((x.dataset, int(x.n), x.partition, x.method))
check("B. completeness groups", set(got) == eg and len(got) == len(eg) == 160,
      f"expected {len(eg)}, rows {len(got)}, missing {eg - set(got)}, extra {set(got) - eg}")
check("B. every group ok / seeds 0 1 2 / 1 source / 1 code version",
      bool(c.ok.all()) and set(c.seeds.astype(str)) == {"0 1 2"} and c.duplicate_seed_rows.max() == 0
      and c.hparam_sources.max() == 1 and c.code_versions.max() == 1)

# C
r = pd.read_csv(f"{F}/results/main_raw.csv")
commits, codes = r.git_commit.unique(), r.code_sha256.unique()
det = f"rows {len(r)}, commits {list(commits)}, code_sha256 {list(codes)}"
ok = len(r) == len(exp) and len(commits) == 1 and len(codes) == 1
if a.repo:
    sys.path.insert(0, os.path.join(a.repo, "revision"))
    from cse_rev.run import code_sha
    here = code_sha()
    ok &= here == codes[0]
    det += f", checkout code hash {here}"
check("C. single commit / code hash", ok, det)

# D
ev = [l for l in open(f"{F}/logs/post_evaluate.log") if l.startswith("OK ")]
evd = {l.split()[1].rstrip(":") for l in ev}
check("D. evaluate reproduced stored accuracy", len(ev) == len(exp) and evd == {f"runs/{e}" for e in exp},
      f"OK lines {len(ev)} / runs {len(exp)}")

# E
rows, bad = [], []
for ds in DSS:
    ssha = sha(orig_sel(ds))[:16]
    for n in NS:
        for p in PS:
            h = glob.glob(f"{R}/{ds}/n{n}_{p}/seed0/ours_bs_er_b*/meta.json")
            if len(h) != 1:
                bad.append((ds, n, p, "count", len(h)))
                continue
            d = os.path.dirname(h[0])
            m = json.load(open(h[0]))
            ok = (m["status"] == "complete" and m["selected_by_val"] and m["test_evaluated"]
                  and not m.get("functional_verification_only") and m["phase"] == "main"
                  and m["loss"]["beta"] == beta[ds]["bs_er"] and ssha in m["hparam_source"]
                  and len(m["owners"]) == n and os.path.exists(d + "/test_logits.npy"))
            for k, o in enumerate(m["owners"]):
                ok &= (sha(f"{d}/go/model_params{k + 1}.json") == o["checkpoint_sha256"]["go_json"]
                       and sha(f"{d}/owner{k}.pt") == o["checkpoint_sha256"]["pt"]
                       and o["reload_check"]["max_abs_torch_vs_json_f64"] < 1e-4)
            if a.old:
                rel = os.path.relpath(d, F)
                files = ["meta.json", "test_logits.npy"] + [f"go/model_params{k + 1}.json" for k in range(n)] \
                    + [f"owner{k}.pt" for k in range(n)]
                for f in files:
                    ok &= sha(f"{d}/{f}") == sha(f"{a.old}/{rel}/{f}")
            rows.append(d)
            if not ok:
                bad.append(os.path.relpath(d, F))
check("E. Ours BS+ER seed-0 36 conditions (HE inputs)", len(rows) == 36 and not bad,
      f"{len(rows)} conditions, problems {bad}" + (" (byte-identical to --old checked)" if a.old else ""))

# F
s = pd.read_csv(f"{F}/stability_audit/final_stability_summary.csv")
fam = s.method.map(lambda m: "ours" if m.startswith("ours") else "ideal" if m == "ideal" else "fl")
s["part"] = s.stage + "/" + fam
t = s.groupby("part")[["runs", "ok_full_budget", "mid_nonfinite", "fail_start", "short"]].sum()
print("F. stability (runs / full budget finite / mid-training non-finite / failed at start / short):")
print(t.to_string())
print("   FL main mid-training non-finite by group:",
      {f"{x.ds} {x.method}": int(x.mid_nonfinite) for x in s[(s.stage == "main") & (s.mid_nonfinite > 0)].itertuples()})

# G
m = pd.read_csv(f"{F}/results/main_summary.csv")
main_ours = m[(m.method == "ours") & m.tag.str.startswith("ours_bs_er_b") & m.selected_by_val & ~m.verification_only]
print(f"G. main-table Ours rows (tag ours_bs_er_b*): {len(main_ours)} (expected 36)")
for ds in DSS:
    x = m[(m.dataset == ds) & (m.n == 10) & (m.partition == "dir0.1") & (m.method == "ours")]
    print(f"   {ds:8s} n10 a0.1: " + "; ".join(f"{t}={v}" for t, v in zip(x.tag, x.acc_test_fmt)))
if len(main_ours) != 36:
    fails.append("G")

print("RESULT:", "OK" if not fails else f"FAILED {fails}")
sys.exit(1 if fails else 0)
