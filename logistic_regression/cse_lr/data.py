"""The fixed logistic-regression data: preprocessing and 80/20 split of logistic_regression/py_pretrain.

  X <- StandardScaler fitted on the whole dataset; train/test = train_test_split(test_size=0.2, random_state=42)

(DatasetLoader / preprocess_data of py_pretrain/src/utils/data_utils.py, unchanged). The test part must equal the
committed Go input logistic_regression/go_inference/data/<ds>/<ds>_test.csv bit for bit (`load` checks it), so the
test sets are 114 (WDBC), 61 (HD), 154 (PID) rows. Owner seeds never touch this split.
"""
import os

import numpy as np

from cse_common.common import REPO

DATASETS = ["wdbc", "heart_disease", "pima"]
SHORT = {"wdbc": "WDBC", "heart_disease": "HD", "pima": "PID"}
PRE = os.path.join(REPO, "logistic_regression", "py_pretrain")
RAW = {"wdbc": "data/wdbc/wdbc.data", "heart_disease": "data/heart_disease/Heart_disease_cleveland.csv",
       "pima": "data/pima/diabetes.csv"}
TEST_N = {"wdbc": 114, "heart_disease": 61, "pima": 154}
GO_DATA = os.path.join(REPO, "logistic_regression", "go_inference", "data")


def go_test_csv(ds):
    return os.path.join(GO_DATA, ds, f"{ds}_test.csv")


def load(ds):
    """(X_train DataFrame, y_train ndarray, X_test DataFrame, y_test ndarray, train_rows, test_rows):
    *_rows = row numbers of the raw file (after the loader), in split order."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from logistic_regression.py_pretrain.src.utils.data_utils import DatasetLoader, preprocess_data
    loader = {"wdbc": DatasetLoader.load_wdbc, "heart_disease": DatasetLoader.load_heart_disease,
              "pima": DatasetLoader.load_diabetes}[ds]
    X, y = loader(os.path.join(PRE, RAW[ds]))
    X, y = preprocess_data(X, y)
    y = np.asarray(y).astype(np.int64)
    rows = np.arange(len(y))
    Xtr, Xte, ytr, yte, rtr, rte = train_test_split(X, y, rows, test_size=0.2, random_state=42)
    Xtr, Xte = Xtr.reset_index(drop=True), Xte.reset_index(drop=True)
    ref = np.loadtxt(go_test_csv(ds), delimiter=",")
    mine = np.column_stack([Xte.values, yte])
    if ref.shape != mine.shape or not np.array_equal(ref, mine):
        raise RuntimeError(f"{ds}: the fixed 80/20 split does not reproduce {go_test_csv(ds)}")
    assert len(yte) == TEST_N[ds]
    return Xtr, np.asarray(ytr), Xte, np.asarray(yte), np.asarray(rtr), np.asarray(rte)
