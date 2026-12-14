"""Collect every finished run into per-seed raw tables and mean +- sample SD summaries.

  python -m cnn.cse_nn.aggregate [--out-root DIR] [--legacy-csv CSV]

Writes <out-root>/results/:
  main_raw.csv          one row per (dataset, n, partition, seed, method tag); Ours rows carry
                        both the ensemble accuracy and Local Avg
  main_summary.csv      grouped over seeds: mean, sample SD (ddof=1; empty for 1 seed), n_seeds;
                        selected_by_val=False marks beta-grid runs that validation did not select
  ablation_summary.csv  rows of n=10 dir0.1 Ours runs per loss (ensemble and Local Avg)
  budget.csv            training budget per run (optimizer, lr, batch, epochs/rounds, updates, ...)
  legacy_main.csv       existing checkpoint results (test-selected, single run), labelled
                        source=legacy and never mixed into the new summaries
  completeness.csv      (publication) per condition x method: distinct seeds found, missing seeds,
                        consistent hyper-parameter source across seeds, failed runs

Publication filter (default): only main-phase runs with a config fingerprint, status complete,
selected by validation and evaluated on test; verification/smoke runs and unselected
candidates are excluded (kept in main_raw.csv with the column `publishable`).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from . import common as C


def collect(out_root):
    rows, budget = [], []
    failed = []
    for mp in sorted(glob.glob(os.path.join(out_root, "runs", "*", "*", "seed*", "*", "meta.json"))):
        meta = C.read_json(mp)
        d = os.path.dirname(mp)
        if meta.get("status") != "complete":
            failed.append({"dataset": meta.get("dataset"), "n": meta.get("n"), "partition": meta.get("partition"),
                           "seed": meta.get("seed"), "tag": meta.get("tag"), "status": meta.get("status"),
                           "run_dir": C.rel(d, out_root)})
            continue
        met = C.read_json(os.path.join(d, "metrics.json"))
        if meta.get("test_evaluated") is False or ("test_acc" not in met and "test_acc_ensemble" not in met):
            continue  # unselected candidate: validation only, never evaluated on test
        r = {"dataset": meta["dataset"], "model": meta["model"], "n": meta["n"], "partition": meta["partition"],
             "seed": meta["seed"], "method": meta["method"], "tag": meta["tag"],
             "verification_only": meta.get("functional_verification_only", False),
             "source": "new (validation-selected)", "run_dir": C.rel(d, out_root),
             "git_commit": (meta.get("git") or {}).get("commit"),
             "has_fingerprint": "config_fingerprint" in meta, "hparam_source": meta.get("hparam_source"),
             "code_sha256": meta.get("code_sha256"), "aux_variant": meta.get("aux_variant")}
        if meta["method"] == "ours":
            sel = os.path.join(os.path.dirname(d), f"ours_{meta['loss']['loss']}_beta_selection.json")
            if meta.get("selected_by_val") is not None:
                r["selected_by_val"] = bool(meta["selected_by_val"])
            else:
                r["selected_by_val"] = (C.read_json(sel)["selected"] == meta["tag"]) if os.path.exists(sel) else True
            r |= {"loss": meta["loss"]["loss"], "beta": meta["loss"]["beta"],
                  "acc_test": met["test_acc_ensemble"], "local_avg_test": met["test_acc_local_avg"],
                  "local_sd_test": met["test_acc_local_sd"], "val_acc": met.get("val_acc_ensemble")}
            for k, o in enumerate(meta["owners"]):
                b = o["budget"]
                budget.append({**{x: r[x] for x in ("dataset", "n", "partition", "seed", "tag")}, "party": f"owner{k}",
                               "optimizer": b["optimizer"], "lr": b["lr"], "weight_decay": b["weight_decay"],
                               "batch_size": b["batch_size"], "epochs": b["epochs"], "rounds": None, "local_epochs": None,
                               "minibatch_updates": b["minibatch_updates"],
                               "examples_processed": b["samples_per_epoch"] * b["epochs"], "local_steps_K": None, "samples": meta["owner_sizes_used"][k],
                               "augment": b["augment"], "loss": o["loss"]["formula"], "best_epoch_or_round": o["best_epoch"],
                               "mu": None, "participating_per_round": None, "wall_s": b["wall_s"]})
        else:
            r["selected_by_val"] = True
            r |= {"loss": "CE", "beta": None, "acc_test": met["test_acc"], "local_avg_test": None, "local_sd_test": None,
                  "val_acc": met.get("best_val_acc")}
            if meta["method"] == "ideal":
                b = meta["budget"]
                budget.append({**{x: r[x] for x in ("dataset", "n", "partition", "seed", "tag")}, "party": "central",
                               "optimizer": b["optimizer"], "lr": b["lr"], "weight_decay": b["weight_decay"],
                               "batch_size": b["batch_size"], "epochs": b["epochs"], "rounds": None, "local_epochs": None,
                               "minibatch_updates": b["minibatch_updates"],
                               "examples_processed": b["samples_per_epoch"] * b["epochs"], "local_steps_K": None, "samples": meta["n_train"],
                               "augment": b["augment"], "loss": "CE", "best_epoch_or_round": meta["best_epoch"],
                               "mu": None, "participating_per_round": None, "wall_s": b["wall_s"]})
            else:
                b = meta["budget"]
                for k, u in enumerate(b["minibatch_updates_per_owner"]):
                    budget.append({**{x: r[x] for x in ("dataset", "n", "partition", "seed", "tag")}, "party": f"owner{k}",
                                   "optimizer": b["optimizer"], "lr": b["client_lr"], "weight_decay": b["weight_decay"],
                                   "batch_size": b["batch_size"],
                                   "epochs": b["rounds"] * b["local_epochs"] if b.get("local_epochs") else None,
                                   "rounds": b["rounds"], "local_epochs": b.get("local_epochs"),
                                   "local_steps_K": b.get("local_steps_K"),
                                   "examples_processed": (b.get("examples_processed_per_owner") or [None] * (k + 1))[k],
                                   "minibatch_updates": u,
                                   "samples": b["samples_per_owner"][k], "augment": b["augment"], "loss": b["client_loss"],
                                   "best_epoch_or_round": meta["best_round"], "mu": b["mu"],
                                   "participating_per_round": b["participating_owners_per_round"], "wall_s": b["wall_s"]})
        r["publishable"] = bool(r["has_fingerprint"] and r["selected_by_val"] and not r["verification_only"]
                                and not r["aux_variant"])
        rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(budget), pd.DataFrame(failed)


def completeness(df, failed, need_seeds):
    """Per (dataset, n, partition, method/tag): distinct seeds and consistent hyper-parameter source."""
    out = []
    pub = df[df["publishable"]]
    for k, g in pub.groupby(["dataset", "n", "partition", "method", "loss"], dropna=False):
        seeds = sorted(g["seed"].unique())
        out.append({"dataset": k[0], "n": k[1], "partition": k[2], "method": k[3], "loss": k[4],
                    "tags": " ".join(sorted(g["tag"].unique())), "distinct_seeds": len(seeds),
                    "seeds": " ".join(map(str, seeds)),
                    "missing_seeds": " ".join(str(s) for s in need_seeds if s not in seeds),
                    "duplicate_seed_rows": int(len(g) - len(seeds)),
                    "hparam_sources": len(set(g["hparam_source"].astype(str))),
                    "code_versions": len(set(g["code_sha256"].astype(str))),
                    "ok": len(seeds) >= len(need_seeds) and len(g) == len(seeds)
                          and len(set(g["hparam_source"].astype(str))) == 1})
    c = pd.DataFrame(out)
    if not failed.empty:
        c = pd.concat([c, failed.assign(ok=False, note="failed run")], ignore_index=True)
    return c


def summarize(df, keys, cols):
    out = []
    for k, g in df.groupby(keys, dropna=False):
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        r["n_seeds"] = int(g["seed"].nunique())
        r["seeds"] = " ".join(map(str, sorted(g["seed"].unique())))
        for c in cols:
            v = g[c].dropna().astype(float)
            r[f"{c}_mean"] = float(v.mean()) if len(v) else np.nan
            r[f"{c}_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            r[f"{c}_fmt"] = (f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else
                             (f"{v.mean():.2f} (1 seed)" if len(v) else ""))
        out.append(r)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    C.add_path_args(ap)
    ap.add_argument("--legacy-csv", default=None,
                    help="optional CSV of earlier single-run results; copied to legacy_main.csv, never mixed into the summaries")
    ap.add_argument("--include-verification", action="store_true",
                    help="keep functional-verification runs in the summaries (excluded by default)")
    ap.add_argument("--require-seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    res = os.path.join(a.out_root, "results")
    os.makedirs(res, exist_ok=True)
    df, budget, failed = collect(a.out_root)
    if df.empty:
        print("no finished runs under", a.out_root)
        return
    df.to_csv(os.path.join(res, "main_raw.csv"), index=False)
    budget.to_csv(os.path.join(res, "budget.csv"), index=False)
    aux = df[df["aux_variant"].notna()] if "aux_variant" in df else df.iloc[0:0]
    if not aux.empty:
        aux_use = aux if a.include_verification else aux[~aux["verification_only"]]
        if not aux_use.empty:
            summarize(aux_use, ["dataset", "model", "n", "partition", "method", "tag", "aux_variant", "verification_only"],
                      ["acc_test"]).to_csv(os.path.join(res, "aux_summary.csv"), index=False)
            print(f"auxiliary variants ({sorted(aux_use['aux_variant'].unique())}) -> results/aux_summary.csv")
    df = df[df["aux_variant"].isna()] if "aux_variant" in df else df
    if a.include_verification:
        use = df[df["selected_by_val"]]
    else:
        use = df[df["publishable"]]
    if use.empty:
        print("no publishable runs (only verification / pre-fingerprint / unselected); pass --include-verification")
        return
    comp = completeness(df if not a.include_verification else df.assign(publishable=df["selected_by_val"]),
                        failed, a.require_seeds)
    comp.to_csv(os.path.join(res, "completeness.csv"), index=False)
    bad = comp[~comp["ok"].astype(bool)]
    print(f"completeness: {len(comp) - len(bad)}/{len(comp)} condition x method groups OK "
          f"(need seeds {a.require_seeds}); see results/completeness.csv")
    keys = ["dataset", "model", "n", "partition", "method", "tag", "selected_by_val", "verification_only"]
    summ = summarize(use, keys, ["acc_test", "local_avg_test"])
    summ.to_csv(os.path.join(res, "main_summary.csv"), index=False)
    abl = use[(use["method"] == "ours") & (use["n"] == 10) & (use["partition"] == "dir0.1")]
    if not abl.empty:
        summarize(abl, ["dataset", "loss", "beta", "tag", "verification_only"],
                  ["acc_test", "local_avg_test"]).to_csv(os.path.join(res, "ablation_summary.csv"), index=False)
    if a.legacy_csv and os.path.exists(a.legacy_csv):
        leg = pd.read_csv(a.legacy_csv)
        leg.insert(0, "source", "legacy (existing checkpoints; checkpoint chosen on the test set; single run)")
        leg.to_csv(os.path.join(res, "legacy_main.csv"), index=False)
    print(summ.to_string(index=False, max_colwidth=40))
    print("written to", res)


if __name__ == "__main__":
    main()
