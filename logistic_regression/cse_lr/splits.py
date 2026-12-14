"""Owner splits of the logistic-regression experiments: the split functions of logistic_regression/py_pretrain
(horizontal balanced / Dirichlet with the missing-class repair; vertical balanced / Dirichlet over features),
called unchanged with random_state = seed. With seed 42 they give the splits of the committed models.

Horizontal: index lists into the training rows (positions 0..n_train-1). Vertical: column index lists.
Every method (Ours, Local Avg, FedAvg, FedProx, SCAFFOLD) of a (dataset, split, partition, n, seed) uses the same file.
"""
import os

import numpy as np

from cse_common.common import read_json, sha256_ints, write_json, now

PARTITIONS = ["balanced", "dirichlet_0.5", "dirichlet_0.1"]
SHORT_PART = {"balanced": "balanced", "dirichlet_0.5": "dir0.5", "dirichlet_0.1": "dir0.1"}
N_HORIZONTAL = [2, 5, 10, 20]
N_VERTICAL = {"wdbc": [2, 5, 10, 20], "heart_disease": [2, 5, 10], "pima": [2, 5]}


def conditions(datasets=("wdbc", "heart_disease", "pima")):
    """The 63 conditions of Table 3: (dataset, split, partition, n)."""
    out = []
    for ds in datasets:
        for split in ("horizontal", "vertical"):
            ns = N_HORIZONTAL if split == "horizontal" else N_VERTICAL[ds]
            for part in PARTITIONS:
                for n in ns:
                    out.append((ds, split, part, n))
    return out


def compute(Xtr, ytr, split, part, n, seed):
    """Owner index lists (rows for horizontal, columns for vertical) from the legacy functions."""
    import pandas as pd
    if split == "horizontal":
        from logistic_regression.py_pretrain.src.splitting.horizontal_split import split_dataset_horizontally
        idx = np.arange(len(ytr)).reshape(-1, 1)          # the functions only permute / move rows
        xs, ys = split_dataset_horizontally(idx, np.asarray(ytr), n, part, random_state=seed)
        owners = [np.asarray(x).reshape(-1).astype(np.int64) for x in xs]
        for o, yy in zip(owners, ys):
            assert np.array_equal(np.asarray(ytr)[o], np.asarray(yy))
        allx = np.concatenate(owners)
        assert len(np.unique(allx)) == len(allx) == len(ytr)
        return owners
    from logistic_regression.py_pretrain.src.splitting.vertical_split import split_dataset_vertically
    cols = list(Xtr.columns)
    xs = split_dataset_vertically(Xtr, n, part, random_state=seed)
    owners = [np.asarray([cols.index(c) for c in x.columns], np.int64) for x in xs]
    allc = np.concatenate(owners)
    assert len(np.unique(allc)) == len(allc) == len(cols)
    return owners


def path(out_root, ds, split, part, n, seed):
    return os.path.join(out_root, "splits", ds, split, part, f"n{n}_seed{seed}.json")


def get(out_root, ds, Xtr, ytr, split, part, n, seed):
    """Persisted owner split (created on first use, hash-checked afterwards)."""
    p = path(out_root, ds, split, part, n, seed)
    if os.path.exists(p):
        s = read_json(p)
        owners = [np.asarray(o["indices"], np.int64) for o in s["owners"]]
        for o, rec in zip(owners, s["owners"]):
            assert sha256_ints(o) == rec["sha256"], f"{p}: hash mismatch"
        fresh = compute(Xtr, ytr, split, part, n, seed)
        assert all(np.array_equal(a, b) for a, b in zip(owners, fresh)), f"{p}: differs from the split functions"
        return owners
    owners = compute(Xtr, ytr, split, part, n, seed)
    y = np.asarray(ytr)
    write_json(p, {"dataset": ds, "split": split, "partition": part, "n": n, "seed": seed, "created": now(),
                   "unit": "training row positions" if split == "horizontal" else "feature column indices",
                   "rule": "logistic_regression/py_pretrain/src/splitting, random_state = seed",
                   "owners": [{"owner": k, "size": int(len(o)), "sha256": sha256_ints(o),
                               "class_counts": (np.bincount(y[o], minlength=2).tolist() if split == "horizontal"
                                                else None),
                               "indices": o.tolist()} for k, o in enumerate(owners)]})
    return owners
