"""Fixed official-test-index lists, query export for the Go runner, and the
plaintext-vs-encrypted comparison.

Subcommands
  indices       python -m cnn.cse_nn.he_queries indices --datasets mnist fmnist svhn cifar10 --seed 0
                -> <out>/he/indices/<ds>_seed<s>.json : a seeded permutation of ALL official test
                   indices (no duplicates). Running k samples = using the first k entries, so
                   every k shares the same prefix and every condition of a dataset uses the
                   same ordered list.
  export        python -m cnn.cse_nn.he_queries export --dataset mnist --seed 0 --k 1000
                -> <out>/he/queries/<ds>_seed<s>.csv (+ .json): first k entries of the list with
                   official index, label, raw uint8 pixels (CHW) and the normalised float input
                   (float32 value written exactly as %.17g of its float64 cast).
                   Before writing, the torchvision path is checked against an independent reader of
                   the raw official files (identical uint8 pixels and labels at every index).
  export-val    python -m cnn.cse_nn.he_queries export-val --dataset mnist --seed 0 --k 8
                -> <out>/he/queries/<ds>_val_seed<s>.csv (+ .json): k VALIDATION inputs (official TRAIN
                   indices from splits/<ds>/seed<s>/val.json, seeded order) in the same CSV format,
                   for parameter pilots that must not look at test inputs.
  check-legacy  python -m cnn.cse_nn.he_queries check-legacy --datasets mnist ...
                maps every row of the legacy 100-sample file cnn/<ds>/go_inference/data/<ds>_test.csv
                to its official test index by exact feature matching (row number != index).
  compare       python -m cnn.cse_nn.he_queries compare --run-dir <go run dir>
                recomputes float64 plaintext logits with the SAME checkpoint files (sha256-checked),
                owner set and inputs, and writes comparison.csv / comparison_summary.json /
                mismatches.json (with a command to rerun the mismatched indices).
"""
import argparse
import gzip
import json
import os
import pickle
import sys

import numpy as np

from . import common as C
from .data import load_raw, normalize_np
from .models import numpy_forward_fn

PREPROC_ID_VERSION = 1


def preproc_id(ds):
    mean, std = C.NORM[ds]
    return f"v{PREPROC_ID_VERSION}:{ds}:CHW:uint8/255:mean={list(mean)}:std={list(std)}:float32"


def indices_path(out_root, ds, seed):
    return os.path.join(out_root, "he", "indices", f"{ds}_seed{seed}.json")


def cmd_indices(a):
    for ds in a.datasets:
        p = indices_path(a.out_root, ds, a.seed)
        _, y = load_raw(ds, "test", a.data_root, a.download)
        order = np.random.default_rng([20261127, a.seed, C.DATASETS.index(ds)]).permutation(len(y))
        if os.path.exists(p):
            old = C.read_json(p)
            if old["sha256"] != C.sha256_ints(order):
                sys.exit(f"{p} exists with a different order; refusing to overwrite")
            print(f"{ds}: {p} already exists (identical)"); continue
        assert len(np.unique(order)) == len(order)
        C.write_json(p, {"dataset": ds, "seed": a.seed, "n_test": int(len(y)), "sha256": C.sha256_ints(order),
                         "rule": "numpy default_rng([20261127, seed, dataset_id]).permutation(n_test); use the first k",
                         "created": C.now(), "order": order.tolist(),
                         "labels_of_first_20": y[order[:20]].tolist()})
        print(f"{ds}: wrote {p} (first 10: {order[:10].tolist()})")


# ------------------------------------------------------------------ independent raw readers
def _idx_gz(path):
    with gzip.open(path, "rb") as f:
        b = f.read()
    nd = b[3]
    dims = [int.from_bytes(b[4 + 4 * i: 8 + 4 * i], "big") for i in range(nd)]
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(dims)


def independent_test(ds, root):
    """Official test split read directly from the downloaded files (no torchvision)."""
    if ds in ("mnist", "fmnist"):
        base = os.path.join(root, "MNIST" if ds == "mnist" else "FashionMNIST", "raw")
        x = _idx_gz(os.path.join(base, "t10k-images-idx3-ubyte.gz"))[:, None]
        y = _idx_gz(os.path.join(base, "t10k-labels-idx1-ubyte.gz")).astype(np.int64)
    elif ds == "cifar10":
        with open(os.path.join(root, "cifar-10-batches-py", "test_batch"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        x = np.asarray(d[b"data"], np.uint8).reshape(-1, 3, 32, 32)  # rows are R(1024) G(1024) B(1024)
        y = np.asarray(d[b"labels"], np.int64)
    else:
        from scipy.io import loadmat
        m = loadmat(os.path.join(root, "svhn", "test_32x32.mat"))
        x = np.transpose(m["X"], (3, 2, 0, 1))  # (H, W, C, N) -> (N, C, H, W)
        y = m["y"].astype(np.int64).squeeze()
        y[y == 10] = 0
    return np.ascontiguousarray(x), y


def cmd_export(a):
    ds = a.dataset
    li = C.read_json(indices_path(a.out_root, ds, a.seed))
    order = np.asarray(li["order"], np.int64)
    k = min(a.k, len(order))
    idx = order[:k]
    x_u8, y = load_raw(ds, "test", a.data_root, a.download)
    xi, yi = independent_test(ds, a.data_root)
    same_px = bool(np.array_equal(x_u8[idx], xi[idx]))
    same_y = bool(np.array_equal(y[idx], yi[idx]))
    same_all = bool(np.array_equal(x_u8, xi) and np.array_equal(y, yi))
    if not (same_px and same_y):
        sys.exit(f"{ds}: torchvision and independent reader disagree (pixels {same_px}, labels {same_y})")
    xn = normalize_np(ds, x_u8[idx]).reshape(k, -1)
    raw = x_u8[idx].reshape(k, -1)
    os.makedirs(os.path.join(a.out_root, "he", "queries"), exist_ok=True)
    stem = os.path.join(a.out_root, "he", "queries", f"{ds}_seed{a.seed}")
    D = raw.shape[1]
    with open(stem + ".csv", "w") as f:
        f.write(",".join(["index", "label"] + [f"raw{j}" for j in range(D)] + [f"x{j}" for j in range(D)]) + "\n")
        for r in range(k):
            f.write(f"{idx[r]},{y[idx[r]]}," + ",".join(map(str, raw[r].tolist())) + ","
                    + ",".join("%.17g" % v for v in xn[r].astype(np.float64)) + "\n")
    mean, std = C.NORM[ds]
    side = {"dataset": ds, "seed": a.seed, "k": k, "dim": D, "shape_chw": list(C.SHAPE[ds]), "layout": "CHW, row-major",
            "preprocessing_id": preproc_id(ds), "mean": list(mean), "std": list(std),
            "index_list": C.rel(indices_path(a.out_root, ds, a.seed), a.out_root), "index_list_sha256": li["sha256"],
            "torchvision_vs_independent_reader": {"pixels_equal_on_exported": same_px, "labels_equal_on_exported": same_y,
                                                  "whole_test_set_equal": same_all},
            "input_sha256_rule": "sha256 of the float64 little-endian bytes of the x columns",
            "input_sha256": [C.sha256_bytes(xn[r].astype("<f8").tobytes()) for r in range(k)],
            "csv_sha256": C.sha256_file(stem + ".csv"), "created": C.now()}
    C.write_json(stem + ".json", side)
    print(f"{ds}: exported {k} queries to {stem}.csv (reader check: pixels {same_px}, labels {same_y}, whole set {same_all})")


def cmd_export_val(a):
    from .splits import get_val
    ds = a.dataset
    x_u8, y = load_raw(ds, "train", a.data_root, a.download)
    val = get_val(a.out_root, ds, a.seed, y)
    order = np.random.default_rng([20261202, a.seed, C.DATASETS.index(ds)]).permutation(val)
    idx = order[:a.k]
    xn = normalize_np(ds, x_u8[idx]).reshape(len(idx), -1)
    raw = x_u8[idx].reshape(len(idx), -1)
    stem = os.path.join(a.out_root, "he", "queries", f"{ds}_val_seed{a.seed}")
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    D = raw.shape[1]
    with open(stem + ".csv", "w") as f:
        f.write(",".join(["index", "label"] + [f"raw{j}" for j in range(D)] + [f"x{j}" for j in range(D)]) + "\n")
        for r in range(len(idx)):
            f.write(f"{idx[r]},{y[idx[r]]}," + ",".join(map(str, raw[r].tolist())) + ","
                    + ",".join("%.17g" % v for v in xn[r].astype(np.float64)) + "\n")
    mean, std = C.NORM[ds]
    C.write_json(stem + ".json", {
        "dataset": ds, "split": "official TRAIN set, validation part", "seed": a.seed, "k": int(len(idx)), "dim": D,
        "shape_chw": list(C.SHAPE[ds]), "preprocessing_id": preproc_id(ds), "mean": list(mean), "std": list(std),
        "val_file": C.rel(os.path.join(a.out_root, "splits", ds, f"seed{a.seed}", "val.json"), a.out_root),
        "rule": "numpy default_rng([20261202, seed, dataset_id]).permutation(val_indices)[:k]",
        "indices": idx.tolist(), "input_sha256_rule": "sha256 of the float64 little-endian bytes of the x columns",
        "input_sha256": [C.sha256_bytes(xn[r].astype("<f8").tobytes()) for r in range(len(idx))],
        "csv_sha256": C.sha256_file(stem + ".csv"), "created": C.now()})
    print(f"{ds}: exported {len(idx)} validation inputs (train indices {idx.tolist()}) to {stem}.csv")


def cmd_check_legacy(a):
    out = {}
    for ds in a.datasets:
        p = os.path.join(C.REPO, "cnn", ds, "go_inference", "data", f"{ds}_test.csv")
        if not os.path.exists(p):
            print(f"{ds}: no legacy file"); continue
        rows = [l.strip().split(",") for l in open(p) if l.strip()]
        try:
            float(rows[0][0]); float(rows[0][-1])
        except ValueError:
            rows = rows[1:]
        arr = np.asarray(rows, np.float64)
        cx, cy = arr[:, :-1], arr[:, -1].astype(np.int64)
        x_u8, y = load_raw(ds, "test", a.data_root, a.download)
        xf = normalize_np(ds, x_u8).reshape(len(y), -1).astype(np.float64)
        idx, maxerr = [], 0.0
        for r in range(len(cx)):
            d = np.abs(xf - cx[r][None]).max(1)
            j = int(d.argmin())
            second = np.partition(d, 1)[1]
            if d[j] > 1e-4 or second <= 1e-4 or y[j] != cy[r]:
                sys.exit(f"{ds}: legacy row {r} has no unique exact match")
            maxerr = max(maxerr, float(d[j])); idx.append(j)
        ident = sum(int(i == r) for r, i in enumerate(idx))
        out[ds] = {"legacy_csv": C.rel(p, C.REPO), "rows": len(idx), "official_index_of_row": idx,
                   "max_abs_feature_diff": maxerr, "rows_where_index_equals_row_number": ident}
        print(f"{ds}: {len(idx)} legacy rows matched uniquely (max|diff| {maxerr:.1e}); "
              f"row number == official index for {ident}/{len(idx)} rows; first rows -> {idx[:5]}")
    C.write_json(os.path.join(a.out_root, "he", "legacy_fixed100_index_map.json"), out)


def cmd_compare(a):
    rd = a.run_dir
    man = C.read_json(os.path.join(rd, "manifest.json"))
    ds = man["dataset"]
    recs = {}
    with open(os.path.join(rd, "samples.jsonl")) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["index"] in recs:
                continue  # first record wins; the runner never writes duplicates
            recs[r["index"]] = r
    order = [i for i in man["index_order_prefix"] if i in recs]
    if not order:
        sys.exit("no completed samples")
    # checkpoints: verify hashes, then float64 plaintext logits on the inputs Go used
    fns = []
    for ck in man["checkpoints"]:
        path = ck["path"] if os.path.isabs(ck["path"]) else os.path.join(man["repo_root"], ck["path"])
        if not os.path.exists(path):
            alt = os.path.join(C.REPO, ck["path"]) if not os.path.isabs(ck["path"]) else None
            path = alt if alt and os.path.exists(alt) else path
        h = C.sha256_file(path)
        if h != ck["sha256"]:
            sys.exit(f"checkpoint hash mismatch for {path}")
        fns.append(numpy_forward_fn(ds, path))
    x_u8, y = load_raw(ds, "test", a.data_root, a.download)
    idx = np.asarray(order, np.int64)
    xn = normalize_np(ds, x_u8[idx]).astype(np.float64)
    shas = [C.sha256_bytes(v.astype("<f8").tobytes()) for v in xn.reshape(len(idx), -1)]
    plain = sum(f(xn) for f in fns)
    rows, errs = [], []
    for r, i in enumerate(order):
        g = recs[i]
        he = np.asarray(g["logits_he"], np.float64)
        pl = plain[r]
        e = np.abs(he - pl)
        errs.append(e)
        rows.append({"index": i, "label": int(y[i]), "label_go": g["label"],
                     "input_sha_match": g["input_sha256"] == shas[r],
                     "pred_plain": int(pl.argmax()), "pred_he": int(he.argmax()),
                     "correct_plain": int(pl.argmax() == y[i]), "correct_he": int(he.argmax() == y[i]),
                     "argmax_agree": int(pl.argmax() == he.argmax()),
                     "max_abs_err": float(e.max()), "plain_margin": float(np.sort(pl)[-1] - np.sort(pl)[-2]),
                     **{f"plain_{c}": float(pl[c]) for c in range(10)}, **{f"he_{c}": float(he[c]) for c in range(10)}})
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(rd, "comparison.csv"), index=False)
    E = np.stack(errs)
    # integrity failures (wrong input bytes or label) invalidate a sample; a plaintext/HE argmax disagreement on a
    # correct input is an experimental result and is counted, not treated as a failure
    integ = df[(~df.input_sha_match) | (df.label != df.label_go)]
    disagree = df[df.argmax_agree == 0]
    mism = df[(df.argmax_agree == 0) | (~df.input_sha_match) | (df.label != df.label_go)]
    summ = {"run_dir": rd, "dataset": ds, "owners": man["owners"], "k_completed": len(order),
            "k_requested": man["k"], "acc_plain": float(df.correct_plain.mean() * 100),
            "acc_he": float(df.correct_he.mean() * 100), "argmax_agree": int(df.argmax_agree.sum()),
            "argmax_total": int(len(df)), "logit_mae": float(E.mean()), "logit_rmse": float(np.sqrt((E ** 2).mean())),
            "logit_max_abs_err": float(E.max()), "input_sha_all_match": bool(df.input_sha_match.all()),
            "labels_all_match": bool((df.label == df.label_go).all()),
            "argmax_disagree_indices": disagree["index"].tolist(), "integrity_failure_indices": integ["index"].tolist(),
            "plaintext_reference": "float64 numpy forward of the same Go JSON checkpoints, logits summed over the owner set",
            "ckks": man.get("ckks"), "flooding": man.get("flooding"), "code_version": man.get("code_version"),
            "numerics": man.get("numerics"), "memory": man.get("memory"), "index_offset": man.get("index_offset", 0),
            "source": "new encrypted-share protocol subset measurement", "created": C.now()}
    C.write_json(os.path.join(rd, "comparison_summary.json"), summ)
    rerun = None
    if len(mism):
        rerun = (f"{man.get('runner_cmd', '<runner>')} --indices {','.join(map(str, mism['index'].tolist()))} "
                 f"--out <new dir>")
    C.write_json(os.path.join(rd, "mismatches.json"), {"indices": mism["index"].tolist(), "rerun": rerun,
                                                       "argmax_disagree": disagree["index"].tolist(),
                                                       "integrity_failures": integ["index"].tolist()})
    print(json.dumps({k: summ[k] for k in ("dataset", "k_completed", "acc_plain", "acc_he", "argmax_agree", "argmax_total",
                                           "logit_mae", "logit_rmse", "logit_max_abs_err", "input_sha_all_match",
                                           "labels_all_match")}, indent=1))
    if len(integ):
        sys.exit(f"integrity failure (input sha256 or label differs from the official data): {integ['index'].tolist()}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("indices", "export", "export-val", "check-legacy", "compare"):
        p = sub.add_parser(name)
        C.add_path_args(p)
        if name in ("indices", "check-legacy"):
            p.add_argument("--datasets", nargs="+", default=C.DATASETS)
        if name in ("indices", "export", "export-val"):
            p.add_argument("--seed", type=int, default=0)
        if name in ("export", "export-val"):
            p.add_argument("--dataset", required=True, choices=C.DATASETS)
            p.add_argument("--k", type=int, default=1000 if name == "export" else 8)
        if name == "compare":
            p.add_argument("--run-dir", required=True)
    a = ap.parse_args(argv)
    {"indices": cmd_indices, "export": cmd_export, "export-val": cmd_export_val, "check-legacy": cmd_check_legacy, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
