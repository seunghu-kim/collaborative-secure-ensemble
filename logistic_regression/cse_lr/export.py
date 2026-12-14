"""Export the Table 3 Ours ensembles (63 conditions x seeds) for the encrypted accuracy check (cmd/check_lr).

  python -m logistic_regression.cse_lr.export --out-root O --dest DIR [--seeds 0]

One file per ensemble, DIR/<ds>/<split>/<partition>/n<n>_seed<s>.json:
  owners         per owner (in owner order): features (column indices into the test CSV; all columns for a
                 horizontal owner), weights over the full feature vector (0 on columns a vertical owner does not
                 hold), intercept, n_iter
  test           repository test CSV (path relative to the repository, sha256), rows (positions in the original
                 dataset), labels
  plaintext      per-owner logits z_i (float64, sklearn decision_function), and per vote (soft, logit, hard) the
                 score and prediction of logistic_regression/cse_lr/run.votes on the full test set, accuracy (%)
  preprocessing  / voting / threshold: the rules used for Table 3
Every file is rebuilt from ours_models.json and re-verified: logits recomputed as X w + b from the test CSV must equal
the stored ones (|diff| <= 1e-9) and the predictions / accuracies must equal ours.json. DIR/MANIFEST.tsv lists the
files with sha256; DIR/README.txt describes the layout.
"""
import argparse
import hashlib
import json
import os

import numpy as np

from cse_common.common import now
from . import data as D
from . import splits as S
from .run import run_dir, sigmoid, votes


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args(argv)
    man = []
    test = {}
    for (ds, split, part, n) in S.conditions():
        if ds not in test:
            arr = np.loadtxt(D.go_test_csv(ds), delimiter=",")
            _, _, Xte, yte, _, rte = D.load(ds)
            assert np.array_equal(arr[:, -1].astype(int), yte) and np.array_equal(arr[:, :-1], Xte.values)
            test[ds] = (arr[:, :-1], yte, rte, os.path.relpath(D.go_test_csv(ds), D.REPO), sha(D.go_test_csv(ds)))
        X, y, rows, rel, h = test[ds]
        for s in a.seeds:
            d = run_dir(a.out_root, ds, split, part, n, s)
            models = json.load(open(os.path.join(d, "ours_models.json")))
            ours = json.load(open(os.path.join(d, "ours.json")))
            Zs = np.load(os.path.join(d, "ours_test_logits.npy"))
            sp = json.load(open(S.path(a.out_root, ds, split, part, n, s)))
            assert len(models) == n == len(sp["owners"])
            owners, Z = [], []
            for i, m in enumerate(models):
                w = np.asarray(m["weights"], float)
                b = float(m["intercept"][0])
                feats = sorted(sp["owners"][i]["indices"]) if split == "vertical" else list(range(X.shape[1]))
                if split == "vertical":
                    assert np.all(w[np.setdiff1d(np.arange(len(w)), feats)] == 0)
                z = X @ w + b
                if np.abs(z - Zs[i]).max() > 1e-9:
                    raise SystemExit(f"{d}: owner {i} logits differ from the stored ones ({np.abs(z - Zs[i]).max()})")
                Z.append(z)
                owners.append({"owner": i, "features": feats, "weights": w.tolist(), "intercept": b,
                               "n_iter": ours["owner_n_iter"][i]})
            Z = np.asarray(Z)
            V = votes(Z)
            P = {"soft": sigmoid(Z).mean(0), "logit": sigmoid(Z.sum(0)), "hard": (Z > 0).mean(0)}
            plain = {}
            for v in V:
                accv = float(np.mean(V[v] == y) * 100)
                if V[v].tolist() != ours["pred"][v] or accv != ours["acc"][v]:
                    raise SystemExit(f"{d}: {v} vote differs from ours.json")
                plain[v] = {"score": P[v].tolist(), "pred": V[v].tolist(), "acc": accv}
            rec = {"dataset": ds, "split": split, "partition": part, "n": n, "seed": s, "created": now(),
                   "source": os.path.relpath(d, a.out_root), "feature_dim": int(X.shape[1]),
                   "owners": owners,
                   "test": {"csv": rel, "sha256": h, "rows": rows.tolist(), "labels": y.tolist(), "samples": len(y)},
                   "plaintext": {"logits": Z.tolist(), **plain},
                   "preprocessing": "StandardScaler on the whole dataset, train_test_split(test_size=0.2, random_state=42)"
                                    " (logistic_regression/py_pretrain/src/utils/data_utils.py); the test CSV holds the"
                                    " scaled features in dataset column order and the label last",
                   "voting": {"soft": "sum_i sigmoid(z_i) >= n/2", "logit": "sigmoid(sum_i z_i) >= 0.5",
                              "hard": "sum_i [z_i > 0] >= n/2"},
                   "model": "sklearn LogisticRegression(max_iter=1000, random_state=seed) per owner"}
            out = os.path.join(a.dest, ds, split, part, f"n{n}_seed{s}.json")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            json.dump(rec, open(out, "w"))
            man.append((os.path.relpath(out, a.dest), sha(out), n, len(y)))
    with open(os.path.join(a.dest, "MANIFEST.tsv"), "w") as f:
        f.write("file\tsha256\towners\ttest_samples\n")
        for r in man:
            f.write("\t".join(map(str, r)) + "\n")
    with open(os.path.join(a.dest, "README.txt"), "w") as f:
        f.write(__doc__)
    print(len(man), "ensembles,", sum(r[3] for r in man), "test predictions per vote ->", a.dest)


if __name__ == "__main__":
    main()
