"""Validation input batches for the LR HE diagnostics (cmd/diag_lr): rows of the TRAINING part of the fixed 80/20
split, never the test set, in the test-batch shape and CSV format of go_inference/data/<ds>/<ds>_test.csv.

  python -m logistic_regression.cse_lr.calib --dest DIR [--batches 2]

Batch k of dataset ds = training rows [k*S, (k+1)*S) in split order (S = test batch size 114 / 61 / 154), written as
DIR/<ds>_val<k>.csv (scaled features in column order, label last) with DIR/SHA256SUMS.
"""
import argparse
import hashlib
import os

import numpy as np

from . import data as D


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--batches", type=int, default=2)
    a = ap.parse_args(argv)
    os.makedirs(a.dest, exist_ok=True)
    sums = []
    for ds in D.DATASETS:
        Xtr, ytr, _, _, _, _ = D.load(ds)
        S = D.TEST_N[ds]
        for k in range(a.batches):
            X, y = Xtr.values[k * S:(k + 1) * S], ytr[k * S:(k + 1) * S]
            assert len(y) == S
            p = os.path.join(a.dest, f"{ds}_val{k}.csv")
            with open(p, "w") as f:
                for row, lab in zip(X, y):
                    f.write(",".join(repr(float(v)) for v in row) + f",{int(lab)}\n")
            sums.append(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {os.path.basename(p)}")
    open(os.path.join(a.dest, "SHA256SUMS"), "w").write("\n".join(sums) + "\n")
    print("\n".join(sums))


if __name__ == "__main__":
    main()
