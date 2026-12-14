"""Owner dropout re-evaluation: all C(10,7)=120 sets of 7 available owners (chosen
before inference starts), on cached per-owner full-test logits of n=10 runs.

  python -m cnn.cse_nn.dropout --datasets mnist ... --partitions balanced dir0.5 dir0.1 --tags ours_bs_er_b0.5 [--k 7]

Per seed (run dir): dropout_subsets.csv   (all-n accuracy + one row per k-subset)
                    dropout_summary.json  (all-n, mean/SD/min/max over the subsets)
Across seeds:       <out-root>/results/dropout_summary.csv with, per condition,
   * subset variation   : mean over seeds of the within-seed SD over the 120 subsets
   * seed variation     : sample SD over seeds of the within-seed subset mean, and of the all-10 accuracy
Logits are read from test_logits.npy (written by cnn.cse_nn.run / cnn.cse_nn.evaluate).
"""
import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd

from . import common as C
from .data import load_raw


def main(argv=None):
    ap = argparse.ArgumentParser()
    C.add_path_args(ap)
    ap.add_argument("--datasets", nargs="+", default=C.DATASETS)
    ap.add_argument("--partitions", nargs="+", default=C.PARTITIONS)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--tags", nargs="+", default=None, help="Ours tags (default: every ours_* run found)")
    a = ap.parse_args(argv)
    rows = []
    for ds in a.datasets:
        _, yte = load_raw(ds, "test", a.data_root, a.download)
        for part in a.partitions:
            for d in sorted(glob.glob(os.path.join(a.out_root, "runs", ds, f"n{a.n}_{part}", "seed*", "ours_*"))):
                tag = os.path.basename(d)
                if a.tags and tag not in a.tags:
                    continue
                lp = os.path.join(d, "test_logits.npy")
                if not os.path.exists(lp):
                    print("missing", lp); continue
                meta = C.read_json(os.path.join(d, "meta.json"))
                if meta.get("selected_by_val") is False:
                    continue
                L = np.load(lp).astype(np.float64)
                assert L.shape[0] == a.n and L.shape[1] == len(yte)
                acc_all = float((L.sum(0).argmax(1) == yte).mean() * 100)
                sub = []
                for comb in itertools.combinations(range(a.n), a.k):
                    acc = float((L[list(comb)].sum(0).argmax(1) == yte).mean() * 100)
                    sub.append({"owners_0based": " ".join(map(str, comb)), "acc_test": acc})
                sdf = pd.DataFrame(sub)
                sdf.insert(0, "all_n_acc_test", acc_all)
                sdf.to_csv(os.path.join(d, "dropout_subsets.csv"), index=False)
                v = sdf["acc_test"].to_numpy()
                summ = {"dataset": ds, "partition": part, "seed": meta["seed"], "tag": tag, "n": a.n, "k": a.k,
                        "n_subsets": int(len(v)), "all_n_acc": acc_all, "subset_mean": float(v.mean()),
                        "subset_sd": float(v.std(ddof=1)), "subset_min": float(v.min()), "subset_max": float(v.max()),
                        "verification_only": meta.get("functional_verification_only", False),
                        "selection": "k owners available before inference; every k-subset evaluated",
                        "run_dir": C.rel(d, a.out_root)}
                C.write_json(os.path.join(d, "dropout_summary.json"), summ)
                rows.append(summ)
                print(f"{ds} {part} seed{meta['seed']} {tag}: all{a.n}={acc_all:.2f} "
                      f"{a.k}-of-{a.n} {v.mean():.2f}±{v.std(ddof=1):.2f} [{v.min():.2f},{v.max():.2f}]")
    if not rows:
        print("no runs found"); return
    per_seed = pd.DataFrame(rows)
    res = os.path.join(a.out_root, "results")
    os.makedirs(res, exist_ok=True)
    per_seed.to_csv(os.path.join(res, "dropout_per_seed.csv"), index=False)
    agg = []
    for (ds, part, tag), g in per_seed.groupby(["dataset", "partition", "tag"]):
        s = len(g)
        agg.append({"dataset": ds, "partition": part, "tag": tag, "n_seeds": s,
                    "all_n_acc_mean": g["all_n_acc"].mean(), "all_n_acc_seed_sd": g["all_n_acc"].std(ddof=1) if s > 1 else np.nan,
                    "subset_mean_mean": g["subset_mean"].mean(),
                    "subset_mean_seed_sd": g["subset_mean"].std(ddof=1) if s > 1 else np.nan,
                    "subset_sd_mean_over_seeds": g["subset_sd"].mean(),
                    "subset_min_over_seeds": g["subset_min"].min(), "subset_max_over_seeds": g["subset_max"].max(),
                    "verification_only": bool(g["verification_only"].any())})
    pd.DataFrame(agg).to_csv(os.path.join(res, "dropout_summary.csv"), index=False)
    print("written to", res)


if __name__ == "__main__":
    main()
