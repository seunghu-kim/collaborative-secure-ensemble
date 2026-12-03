"""R2-2: three plaintext aggregation rules recomputed from the saved per-owner full-test logits.

  python -m cse_rev.aggrules [--datasets ...] [--ns 10] [--partitions dir0.1] [--include-verification]

Rules on the same per-owner raw logits z_i (test_logits.npy of a validation-selected Ours run):
  (1) logit sum        argmax_c sum_i z_i,c                 (the protocol's rule)
  (2) probability sum  argmax_c sum_i softmax(z_i)_c
  (3) Fed-ET weighted consensus rule: v_i = population variance over the 10 classes of softmax(z_i)
      (per sample), argmax_c sum_i v_i p_i,c; if every v_i = 0 for a sample, (2)'s scores are used.
Ties -> lowest class index (np.argmax) for all rules. Same definition as the earlier comparison
(claude_reports/eval_full_test.py) so new and legacy numbers are comparable.

Writes <out-root>/results/aggrules_per_seed.csv and aggrules_summary.csv (mean +- sample SD over seeds).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from . import common as C
from .data import load_raw


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def rules(L, y):
    L = [np.asarray(l, np.float64) for l in L]
    P = [softmax(l) for l in L]
    s1, s2 = sum(L), sum(P)
    V = [p.var(1, keepdims=True) for p in P]
    s3 = sum(v * p for v, p in zip(V, P))
    allzero = sum(V)[:, 0] == 0
    s3[allzero] = s2[allzero]
    acc = lambda s: float((s.argmax(1) == y).mean() * 100)
    a1, a2, a3 = acc(s1), acc(s2), acc(s3)
    return {"acc_logit_sum": a1, "acc_prob_sum": a2, "acc_fedet_weighted": a3,
            "diff_3_minus_2_pp": a3 - a2, "diff_3_minus_1_pp": a3 - a1, "n_samples_all_v_zero": int(allzero.sum())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    C.add_path_args(ap)
    ap.add_argument("--datasets", nargs="+", default=C.DATASETS)
    ap.add_argument("--ns", nargs="+", type=int, default=[10])
    ap.add_argument("--partitions", nargs="+", default=["dir0.1"])
    ap.add_argument("--include-verification", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for ds in a.datasets:
        _, y = load_raw(ds, "test", a.data_root, a.download)
        for n in a.ns:
            for part in a.partitions:
                for mp in sorted(glob.glob(os.path.join(a.out_root, "runs", ds, f"n{n}_{part}", "seed*", "ours_*", "meta.json"))):
                    m = C.read_json(mp)
                    d = os.path.dirname(mp)
                    lp = os.path.join(d, "test_logits.npy")
                    if m.get("selected_by_val") is False or not os.path.exists(lp):
                        continue
                    if m.get("functional_verification_only") and not a.include_verification:
                        continue
                    L = np.load(lp)
                    r = rules(list(L), y)
                    rows.append({"dataset": ds, "n": n, "partition": part, "seed": m["seed"], "tag": m["tag"],
                                 "loss": m["loss"]["loss"], "beta": m["loss"]["beta"],
                                 "verification_only": bool(m.get("functional_verification_only")),
                                 "run_dir": C.rel(d, a.out_root), "test_logits_sha256": C.sha256_file(lp), **r})
                    print(f"{ds} n{n} {part} seed{m['seed']} {m['tag']}: logit {r['acc_logit_sum']:.2f} "
                          f"prob {r['acc_prob_sum']:.2f} Fed-ET {r['acc_fedet_weighted']:.2f}")
    if not rows:
        print("no runs with test_logits.npy found"); return
    res = os.path.join(a.out_root, "results")
    os.makedirs(res, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "aggrules_per_seed.csv"), index=False)
    cols = ["acc_logit_sum", "acc_prob_sum", "acc_fedet_weighted", "diff_3_minus_2_pp", "diff_3_minus_1_pp"]
    out = []
    for k, g in df.groupby(["dataset", "n", "partition", "tag", "verification_only"]):
        r = dict(zip(["dataset", "n", "partition", "tag", "verification_only"], k))
        r["n_seeds"] = int(g["seed"].nunique())
        for c in cols:
            r[f"{c}_mean"] = float(g[c].mean())
            r[f"{c}_sd"] = float(g[c].std(ddof=1)) if len(g) > 1 else np.nan
        out.append(r)
    pd.DataFrame(out).to_csv(os.path.join(res, "aggrules_summary.csv"), index=False)
    print("written to", res)


if __name__ == "__main__":
    main()
