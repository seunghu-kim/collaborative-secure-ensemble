"""Table 4 (plaintext): Ours under owner dropout, from the Table 3 Ours models of seeds 0, 1, 2 (no retraining).

  python -m logistic_regression.cse_lr.dropout --out-root O [--trials 10]

81 cells: n in {10, 20} x offline rate {0.1, 0.2, 0.3} x {balanced, dirichlet_0.5, dirichlet_0.1}, horizontal for all
three datasets, vertical WDBC n = 10, 20 and HD n = 10. As experiments/dropout_test.go: online = int(n (1 - rate))
owners drawn uniformly without replacement, 10 trials; the votes of run.votes on the online owners only
(soft: sum sigmoid(z) >= m/2, logit: sigmoid(sum z) >= 0.5, hard: sum pred >= m/2; m = online owners).
The legacy test drew owners with an unseeded generator; here trial t of (cell, seed) uses
numpy default_rng([seed, n, round(100 rate), t, crc32(cell)]) so every draw is reproducible and recorded.
Per cell and seed: mean over the 10 trials; output O/tables/lr_dropout_raw.csv (one row per cell, seed, trial).
"""
import argparse
import os
import zlib

import numpy as np
import pandas as pd

from . import data as D
from . import splits as S
from .run import run_dir, votes

RATES = [0.1, 0.2, 0.3]


def cells():
    out = []
    for ds in D.DATASETS:
        for part in S.PARTITIONS:
            for n in (10, 20):
                out.append((ds, "horizontal", part, n))
    for ds, ns in (("wdbc", (10, 20)), ("heart_disease", (10,))):
        for part in S.PARTITIONS:
            for n in ns:
                out.append((ds, "vertical", part, n))
    return [(c, r) for c in out for r in RATES]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--trials", type=int, default=10)
    a = ap.parse_args(argv)
    cs = cells()
    assert len(cs) == 81, len(cs)
    rows = []
    for (ds, split, part, n), rate in cs:
        yte = D.load(ds)[3]
        for s in a.seeds:
            Z = np.load(os.path.join(run_dir(a.out_root, ds, split, part, n, s), "ours_test_logits.npy"))
            assert Z.shape == (n, len(yte))
            m = int(n * (1 - rate))
            key = zlib.crc32(f"{ds}/{split}/{part}".encode())
            for t in range(a.trials):
                rng = np.random.default_rng([s, n, round(rate * 100), t, key])
                on = np.sort(rng.choice(n, size=m, replace=False))
                V = votes(Z[on])
                rows.append({"dataset": ds, "split": split, "partition": part, "n": n, "offline_rate": rate,
                             "seed": s, "trial": t, "online": m, "online_owners": " ".join(map(str, on)),
                             **{f"acc_{k}": float(np.mean(v == yte) * 100) for k, v in V.items()}})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(a.out_root, "tables"), exist_ok=True)
    p = os.path.join(a.out_root, "tables", "lr_dropout_raw.csv")
    df.to_csv(p, index=False)
    print(p, len(df), "rows")


if __name__ == "__main__":
    main()
