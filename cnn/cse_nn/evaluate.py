"""Re-evaluate saved checkpoints (e.g. on a different machine) on the full official test set.

  python -m cnn.cse_nn.evaluate [--out-root DIR] [--datasets ...] [--from go-json|pt] [--write]

For every finished run it reloads the checkpoints (PyTorch state_dict or the Go
JSON), recomputes the full-test metrics, compares them with metrics.json and,
with --write, refreshes test_logits.npy (needed by cnn.cse_nn.dropout).
Checkpoint file hashes are printed so that a copy can be checked against the
training server.
"""
import argparse
import glob
import os

import numpy as np
import torch

from . import common as C
from .data import load_raw, normalize_np
from .models import from_go_json, make_model, numpy_logits
from .train import accuracy, predict_logits


def load(ds, d, k, src):
    if src == "pt":
        m = make_model(ds)
        name = f"owner{k}.pt" if k is not None else "model.pt"
        m.load_state_dict(torch.load(os.path.join(d, name), map_location="cpu", weights_only=True))
        return m
    name = f"model_params{k + 1}.json" if k is not None else "model_params.json"
    return from_go_json(ds, os.path.join(d, "go", name))


def main(argv=None):
    ap = argparse.ArgumentParser()
    C.add_path_args(ap)
    ap.add_argument("--datasets", nargs="+", default=C.DATASETS)
    ap.add_argument("--from", dest="src", choices=["pt", "go-json", "numpy"], default="pt",
                    help="numpy = float64 reference forward of the Go JSON")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--tol", type=float, default=0.02, help="max allowed |acc diff| in percentage points")
    a = ap.parse_args(argv)
    device = C.resolve_device(a.device)
    bad = 0
    for ds in a.datasets:
        x_u8, y = load_raw(ds, "test", a.data_root, a.download)
        x = torch.from_numpy(normalize_np(ds, x_u8))
        for mp in sorted(glob.glob(os.path.join(a.out_root, "runs", ds, "*", "seed*", "*", "meta.json"))):
            meta = C.read_json(mp)
            if meta.get("status") != "complete" or meta.get("test_evaluated") is False:
                continue  # failed, or an unselected candidate (validation only; never evaluated on test)
            d = os.path.dirname(mp)
            met = C.read_json(os.path.join(d, "metrics.json"))
            if meta["method"] == "ours":
                L = []
                for k in range(meta["n"]):
                    if a.src == "numpy":
                        L.append(numpy_logits(ds, os.path.join(d, "go", f"model_params{k + 1}.json"), x.numpy()))
                    else:
                        L.append(predict_logits(load(ds, d, k, a.src).to(device), x, device))
                L = np.stack(L)
                got, ref = accuracy(L.sum(0), y), met["test_acc_ensemble"]
                la = float(np.mean([accuracy(l, y) for l in L]))
                diff = max(abs(got - ref), abs(la - met["test_acc_local_avg"]))
                if a.write:
                    np.save(os.path.join(d, "test_logits.npy"), L.astype(np.float32))
                msg = f"ensemble {got:.2f} (stored {ref:.2f}) local-avg {la:.2f} (stored {met['test_acc_local_avg']:.2f})"
                files = [os.path.join(d, "go", f"model_params{k + 1}.json") for k in range(meta["n"])]
            else:
                if a.src == "numpy":
                    lg = numpy_logits(ds, os.path.join(d, "go", "model_params.json"), x.numpy())
                else:
                    lg = predict_logits(load(ds, d, None, a.src).to(device), x, device)
                got, ref = accuracy(lg, y), met["test_acc"]
                diff = abs(got - ref)
                msg = f"test {got:.2f} (stored {ref:.2f})"
                files = [os.path.join(d, "go", "model_params.json")]
            ok = diff <= a.tol
            bad += not ok
            h = ",".join(C.sha256_file(f)[:12] for f in files)
            print(f"{'OK ' if ok else 'BAD'} {C.rel(d, a.out_root)}: {msg} [go-json sha256 {h}]")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
