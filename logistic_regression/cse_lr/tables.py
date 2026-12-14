"""LR tables from the plaintext runs (run.py) and the dropout evaluation (dropout.py).

  python -m logistic_regression.cse_lr.tables --out-root O

Writes O/tables/:
  lr_table3_raw.csv        one row per (condition, seed, method): Local Avg, FedAvg, FedProx, SCAFFOLD and Ours under
                           each ensemble vote (ours_soft, ours_logit, ours_hard), full-test-set accuracy (%)
  lr_table3.csv            per condition: mean and SD (ddof = 1) over seeds 0-2 of the unrounded accuracies,
                           "mean (SD)" with two decimals
  lr_wtl.csv               Ours vs Local Avg and Ours vs the best FL mean (unrounded means), all 63 and the 27
                           vertical conditions, for each Ours vote
  lr_table4_seed.csv       per cell and seed: mean over the 10 dropout trials
  lr_table4.csv            per cell: mean and SD over the three seed means; the same-vote Table 3 Ours and the
                           absolute difference
  lr_fl_clipping.csv       clipped / total local steps per FL method (horizontal, vertical, all)
  lr_checks.json           expected / present / duplicate / failed counts
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from cse_common.stats import fmt, mean_sd, wtl
from . import splits as S

FL = ["fedavg", "fedprox", "scaffold"]
VOTES = ["soft", "logit", "hard"]
KEY = ["dataset", "split", "partition", "n"]


def load_raw(out_root, seeds):
    rows, failed, clip = [], [], []
    for (ds, split, part, n) in S.conditions():
        for s in seeds:
            d = os.path.join(out_root, "runs", ds, split, part, f"n{n}", f"seed{s}")
            base = dict(dataset=ds, split=split, partition=part, n=n, seed=s)
            o = json.load(open(os.path.join(d, "ours.json")))
            rows.append(base | {"method": "local_avg", "acc": o["local_avg"]})
            for v in VOTES:
                rows.append(base | {"method": f"ours_{v}", "acc": o["acc"][v]})
            for m in FL:
                r = json.load(open(os.path.join(d, f"{m}.json")))
                if r["status"] != "complete":
                    failed.append(base | {"method": m, **r.get("nonfinite", {})})
                    continue
                rows.append(base | {"method": m, "acc": r["acc"]})
                clip.append(base | {"method": m, "clipped": r["clipped_steps_total"], "steps": r["local_steps_total"]})
    return pd.DataFrame(rows), failed, pd.DataFrame(clip)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    T = os.path.join(a.out_root, "tables")
    os.makedirs(T, exist_ok=True)
    raw, failed, clip = load_raw(a.out_root, a.seeds)
    raw.to_csv(os.path.join(T, "lr_table3_raw.csv"), index=False)
    checks = {"conditions": len(S.conditions()), "seeds": a.seeds, "failed_fl_runs": failed}
    for v in VOTES:
        sub = raw[raw.method.isin(["local_avg", *FL, f"ours_{v}"])]
        checks[f"table3_accuracies_with_ours_{v}"] = {
            "expected": len(S.conditions()) * len(a.seeds) * 5, "present": int(len(sub)),
            "duplicates": int(sub.duplicated(KEY + ["seed", "method"]).sum())}

    agg = raw.groupby(KEY + ["method"], sort=False)["acc"].agg(list).reset_index()
    agg["n_seeds"] = agg.acc.map(len)
    agg["mean"], agg["sd"] = zip(*agg.acc.map(mean_sd))
    wide = agg.pivot_table(index=KEY, columns="method", values=["mean", "sd"], sort=False)
    t3 = pd.DataFrame(index=wide.index)
    for m in ["local_avg", *FL] + [f"ours_{v}" for v in VOTES]:
        t3[f"{m}_mean"] = wide[("mean", m)]
        t3[f"{m}_sd"] = wide[("sd", m)]
        t3[m] = [fmt(x, y) for x, y in zip(wide[("mean", m)], wide[("sd", m)])]
    t3["best_fl"] = wide["mean"][FL].idxmax(axis=1)
    t3["best_fl_mean"] = wide["mean"][FL].max(axis=1)
    t3.reset_index().to_csv(os.path.join(T, "lr_table3.csv"), index=False)

    w = []
    for v in VOTES:
        for scope, mask in (("all63", np.ones(len(t3), bool)),
                            ("vertical27", t3.index.get_level_values("split") == "vertical")):
            x = t3[mask]
            for ref, col in (("local_avg", x["local_avg_mean"]), ("best_fl", x["best_fl_mean"])):
                W, Tt, L = wtl(x[f"ours_{v}_mean"], col)
                w.append({"ours_vote": v, "scope": scope, "vs": ref, "conditions": int(mask.sum()),
                          "win": W, "tie": Tt, "loss": L})
    pd.DataFrame(w).to_csv(os.path.join(T, "lr_wtl.csv"), index=False)

    d = pd.read_csv(os.path.join(T, "lr_dropout_raw.csv"))
    cell = KEY + ["offline_rate"]
    ps = d.groupby(cell + ["seed"], sort=False)[[f"acc_{v}" for v in VOTES]].mean().reset_index()
    ps.to_csv(os.path.join(T, "lr_table4_seed.csv"), index=False)
    checks["table4_seed_means"] = {"expected": 81 * len(a.seeds), "present": int(len(ps)),
                                   "duplicates": int(ps.duplicated(cell + ["seed"]).sum()),
                                   "trials_per_seed": sorted(d.groupby(cell + ["seed"]).size().unique().tolist())}
    t4 = []
    for k, g in ps.groupby(cell, sort=False):
        r = dict(zip(cell, k))
        r["n_seeds"] = len(g)
        for v in VOTES:
            m, sd = mean_sd(g[f"acc_{v}"])
            ref = t3.loc[tuple(k[:4]), f"ours_{v}_mean"]
            r |= {f"ours_{v}_mean": m, f"ours_{v}_sd": sd, f"ours_{v}": fmt(m, sd),
                  f"table3_ours_{v}_mean": ref, f"absdiff_{v}": abs(m - ref)}
        t4.append(r)
    t4 = pd.DataFrame(t4)
    t4.to_csv(os.path.join(T, "lr_table4.csv"), index=False)
    for v in VOTES:
        i = t4[f"absdiff_{v}"].idxmax()
        checks[f"table4_max_absdiff_vs_table3_{v}"] = {"pp": float(t4.loc[i, f"absdiff_{v}"]),
                                                       "cell": {c: (t4.loc[i, c].item() if hasattr(t4.loc[i, c], "item") else t4.loc[i, c]) for c in cell}}

    cs = []
    for m in FL:
        for scope in ("horizontal", "vertical", "all"):
            x = clip[(clip.method == m) & ((clip.split == scope) | (scope == "all"))]
            cs.append({"method": m, "scope": scope, "runs": len(x), "clipped_steps": int(x.clipped.sum()),
                       "total_steps": int(x.steps.sum()), "ratio": float(x.clipped.sum() / x.steps.sum())})
    pd.DataFrame(cs).to_csv(os.path.join(T, "lr_fl_clipping.csv"), index=False)
    json.dump(checks, open(os.path.join(T, "lr_checks.json"), "w"), indent=1)
    print(json.dumps(checks, indent=1))
    print(pd.DataFrame(w).to_string(index=False))
    print(pd.DataFrame(cs).to_string(index=False))


if __name__ == "__main__":
    main()
