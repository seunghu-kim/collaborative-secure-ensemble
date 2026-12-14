"""Plaintext logistic-regression experiments: Ours / Local Avg / FedAvg / FedProx / SCAFFOLD on the full test set.

  python -m logistic_regression.cse_lr.run --out-root O [--seeds 0 1 2] [--datasets ...] [--jobs 16]

For each of the 63 conditions (splits.conditions()) and seed: the owner split (splits.get, random_state = seed),
then
  Ours / Local Avg  one sklearn LogisticRegression(max_iter=1000, random_state=seed) per owner, as
                    py_pretrain/src/experiment/runner.py (vertical: the owner's features, all training rows).
                    Votes of py_pretrain/src/models/ensemble.py on the full test set:
                      hard   sum_i pred_i >= n/2
                      soft   sum_i sigmoid(z_i) >= n/2            (= mean probability >= 0.5)
                      logit  sigmoid(sum_i z_i) >= 0.5            ("logit soft voting")
                    Local Avg = arithmetic mean of the owners' test accuracies.
  FedAvg / FedProx / SCAFFOLD   baseline/cse_fl/lr_fl.py (recipe of baseline/logistic, common clipping C = --clip).
Ideal is not retrained.

Output: O/runs/<ds>/<split>/<partition>/n<n>/seed<s>/{ours.json, ours_models.json (Go layout), fedavg.json, ...};
each <method>.json holds accuracy, per-sample predictions and (FL) the clipping counts. A finished file is reused;
non-finite FL runs are written with status "failed" and appended to O/alerts/nonfinite.jsonl.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from cse_common.common import git_info, host_info, now, read_json, write_json
from . import data as D
from . import splits as S

FL_METHODS = ["fedavg", "fedprox", "scaffold"]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def votes(Z):
    """Z: (n_owners, n_samples) owner logits -> predictions of the three ensemble rules (legacy ensemble.py)."""
    n = Z.shape[0]
    P = sigmoid(Z)
    return {"hard": ((Z > 0).astype(int).sum(0) >= n / 2).astype(int),
            "soft": (P.sum(0) >= n / 2).astype(int),
            "logit": (sigmoid(Z.sum(0)) >= 0.5).astype(int)}


def run_dir(out_root, ds, split, part, n, seed):
    return os.path.join(out_root, "runs", ds, split, part, f"n{n}", f"seed{seed}")


def train_ours(Xtr, ytr, Xte, owners, vertical, seed):
    import warnings
    from sklearn.linear_model import LogisticRegression
    D_ = Xtr.shape[1]
    models, Z = [], []
    for o in owners:
        m = LogisticRegression(max_iter=1000, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if vertical:
                m.fit(Xtr.iloc[:, o], ytr)
                w = np.zeros(D_); w[o] = m.coef_[0]
            else:
                m.fit(Xtr.iloc[o], ytr[o])
                w = m.coef_[0].astype(np.float64)
        b = float(m.intercept_[0])
        if not (np.isfinite(w).all() and np.isfinite(b)):
            raise FloatingPointError("non-finite Ours owner model")
        # decision_function of the owner's own model == X_full @ w_full + b (zeros elsewhere)
        z = m.decision_function(Xte.iloc[:, o] if vertical else Xte)
        models.append({"weights": w.tolist(), "intercept": [b], "n_iter": int(m.n_iter_[0])})
        Z.append(z)
    return models, np.asarray(Z)


def one(out_root, ds, split, part, n, seed, clip):
    import torch
    torch.set_num_threads(1)
    from baseline.cse_fl.clip import NonFiniteError
    from baseline.cse_fl.lr_fl import LRFLConfig, predict, run_lr_fl
    Xtr, ytr, Xte, yte, _, _ = D.load(ds)
    owners = S.get(out_root, ds, Xtr, ytr, split, part, n, seed)
    vertical = split == "vertical"
    d = run_dir(out_root, ds, split, part, n, seed)
    os.makedirs(d, exist_ok=True)
    base = {"dataset": ds, "split": split, "partition": part, "n": n, "seed": seed, "test_samples": int(len(yte)),
            "split_file": os.path.relpath(S.path(out_root, ds, split, part, n, seed), out_root)}
    done = []
    p = os.path.join(d, "ours.json")
    if not os.path.exists(p):
        t0 = time.time()
        models, Z = train_ours(Xtr, ytr, Xte, owners, vertical, seed)
        V = votes(Z)
        per = [float(np.mean((z > 0).astype(int) == yte) * 100) for z in Z]
        write_json(os.path.join(d, "ours_models.json"), [{"weights": m["weights"], "intercept": m["intercept"]}
                                                        for m in models])
        np.save(os.path.join(d, "ours_test_logits.npy"), Z)
        write_json(p, base | {"method": "ours", "status": "complete", "created": now(),
                              "acc": {k: float(np.mean(v == yte) * 100) for k, v in V.items()},
                              "local_avg": float(np.mean(per)), "acc_per_owner": per,
                              "pred": {k: v.tolist() for k, v in V.items()},
                              "owner_n_iter": [m["n_iter"] for m in models],
                              "model": "sklearn LogisticRegression(max_iter=1000, random_state=seed) per owner",
                              "votes": "hard: sum pred >= n/2; soft: sum sigmoid(z) >= n/2; logit: sigmoid(sum z) >= 0.5",
                              "wall_s": time.time() - t0})
        done.append("ours")
    cfg = LRFLConfig(clip=clip)
    for alg in FL_METHODS:
        p = os.path.join(d, f"{alg}.json")
        if os.path.exists(p):
            continue
        t0 = time.time()
        try:
            W, b, info = run_lr_fl(alg, Xtr.values, ytr, owners, vertical, cfg, seed)
            z, pred = predict(W, b, Xte.values)
        except NonFiniteError as e:
            rec = base | {"method": alg, **e.info, "time": now()}
            write_json(p, base | {"method": alg, "status": "failed", "nonfinite": e.info, "created": now()})
            os.makedirs(os.path.join(out_root, "alerts"), exist_ok=True)
            with open(os.path.join(out_root, "alerts", "nonfinite.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            done.append(f"{alg}:NONFINITE")
            continue
        write_json(p, base | {"method": alg, "status": "complete", "created": now(),
                              "acc": float(np.mean(pred == yte) * 100), "pred": pred.tolist(),
                              "weights": W.tolist(), "intercept": b.tolist(), **info, "wall_s": time.time() - t0})
        done.append(alg)
    return (ds, split, part, n, seed), done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=os.environ.get("CSE_LR_OUT_ROOT"), required=os.environ.get("CSE_LR_OUT_ROOT") is None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--datasets", nargs="+", default=D.DATASETS, choices=D.DATASETS)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    a.out_root = os.path.abspath(a.out_root)
    os.makedirs(os.path.join(a.out_root, "logs"), exist_ok=True)
    with open(os.path.join(a.out_root, "logs", "invocations.jsonl"), "a") as f:
        f.write(json.dumps({"time": now(), "argv": sys.argv, "git": git_info(), "host": host_info()}) + "\n")
    # create every split first (single process), so workers only read them
    for ds in a.datasets:
        Xtr, ytr, _, _, _, _ = D.load(ds)
        for (d_, split, part, n) in S.conditions([ds]):
            for s in a.seeds:
                S.get(a.out_root, ds, Xtr, ytr, split, part, n, s)
    units = [(ds, split, part, n, s) for (ds, split, part, n) in S.conditions(a.datasets) for s in a.seeds]
    print(f"{len(units)} (condition, seed) units, {a.jobs} workers", flush=True)
    bad = 0
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(one, a.out_root, *u, a.clip): u for u in units}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                key, done = f.result()
                flag = " NONFINITE" if any("NONFINITE" in x for x in done) else ""
                print(f"[{k}/{len(units)}] {key} {done}{flag}", flush=True)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"[{k}/{len(units)}] {futs[f]} FAILED {type(e).__name__}: {e}", flush=True)
    print("finished; failed units:", bad, flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
