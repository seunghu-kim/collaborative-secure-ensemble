"""Train NN3Res (NN3 + one residual block, cnn.cse_nn.models.NN3Res) for CIFAR-10 with the NN3 "Ours" recipe.

  python scripts/nn/train_nn3res.py --out-root OUT --nn3-run OUT/runs/cifar10/n2_balanced/seed0/ours_bs_er_b0.05 \
      [--data-root DATA] [--device cuda] [--out DIR]

Reuses the NN3 run's split files (<out-root>/splits/cifar10/seed<seed>/), local configuration, loss (BS+ER, its beta),
per-owner seed formula (seed*100003 + n*101 + k, as cnn.cse_nn.run) and best-validation epoch selection; the official
test set is evaluated once, after selection. The NN3 run's checkpoints are re-evaluated as the baseline
(baseline_nn3.json next to the output). Outputs, never overwritten (default --out: the NN3 run's sibling
nn3res_<loss>_b<beta>): owner<k>.pt, go/model_params<k>.json (Go runner layout with res_params), history_owner<k>.csv,
metrics.json, meta.json, test_logits.npy.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repository root
from cnn.cse_nn import common as C  # noqa: E402
from cnn.cse_nn.data import load_raw, normalize_np  # noqa: E402
from cnn.cse_nn.losses import TrainLoss  # noqa: E402
from cnn.cse_nn.models import NN3, NN3Res, from_go_json, numpy_logits, save_go_json  # noqa: E402
from cnn.cse_nn.splits import get_partition, get_val  # noqa: E402
from cnn.cse_nn.train import LocalConfig, accuracy, predict_logits, train_local  # noqa: E402

DS = "cifar10"


def log(m):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), m, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", required=True, help="out-root holding splits/cifar10/seed<seed>/ of the NN3 run")
    ap.add_argument("--nn3-run", required=True, help="NN3 run directory (meta.json, owner<k>.pt, test_logits.npy)")
    ap.add_argument("--data-root", default=os.environ.get("CSE_DATA_ROOT", C.DEFAULT_DATA_ROOT))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="output run directory (default: sibling of --nn3-run)")
    a = ap.parse_args()

    src_meta = json.load(open(os.path.join(a.nn3_run, "meta.json")))
    assert src_meta["dataset"] == DS and src_meta["model"] == "NN3", "--nn3-run must be a CIFAR-10 NN3 run"
    seed, n, part = src_meta["seed"], src_meta["n"], src_meta["partition"]
    loss_name, beta = src_meta["loss"]["loss"], src_meta["loss"]["beta"]
    out = a.out or os.path.join(os.path.dirname(os.path.normpath(a.nn3_run)), f"nn3res_{loss_name}_b{beta:g}")
    if os.path.exists(os.path.join(out, "meta.json")):
        sys.exit(f"{out} already complete; not overwriting")
    os.makedirs(os.path.join(out, "go"), exist_ok=True)
    lcfg = LocalConfig(**src_meta["local_config"])
    device = torch.device(a.device)

    xtr, ytr = load_raw(DS, "train", a.data_root)
    val_idx = get_val(a.out_root, DS, seed, ytr, 0.1)
    owners, sinfo = get_partition(a.out_root, DS, seed, n, part, ytr, val_idx, 10)
    assert [o["sha256"] for o in sinfo["owners"]] == src_meta["split_owner_sha256"], "split differs from the NN3 run"
    xva = torch.from_numpy(normalize_np(DS, xtr[val_idx])); yva = ytr[val_idx]
    xte_u8, yte = load_raw(DS, "test", a.data_root)
    xte = torch.from_numpy(normalize_np(DS, xte_u8))
    counts = [np.bincount(ytr[o], minlength=C.NUM_CLASSES).tolist() for o in owners]
    assert counts == src_meta["owner_class_counts_used"]
    log(f"config {lcfg}; owners {[len(o) for o in owners]}")

    # baseline: the NN3 run's checkpoints re-evaluated on the full test set (must reproduce its stored test logits)
    base_L = []
    for k in range(n):
        m = NN3()
        m.load_state_dict(torch.load(os.path.join(a.nn3_run, f"owner{k}.pt"), map_location="cpu", weights_only=True))
        base_L.append(predict_logits(m.to(device), xte, device))
    base_L = np.stack(base_L)
    base = {"source": a.nn3_run, "test_acc_ensemble": accuracy(base_L.sum(0), yte),
            "test_acc_per_owner": [accuracy(l, yte) for l in base_L],
            "max_abs_diff_vs_stored_test_logits": float(np.abs(base_L - np.load(os.path.join(a.nn3_run, "test_logits.npy"))).max()),
            "params": sum(p.numel() for p in NN3().parameters())}
    C.write_json(os.path.join(os.path.dirname(os.path.normpath(out)), "baseline_nn3.json"), base)
    log(f"baseline NN3: {base}")

    infos, val_logits, t0 = [], [], time.time()
    for k, o in enumerate(owners):
        s = seed * 100003 + n * 101 + k
        C.seed_everything(s)
        lf = TrainLoss(loss_name, counts[k], beta)
        m, info = train_local(NN3Res(), DS, xtr[o], ytr[o], lf, lcfg, (xva, yva), device, s,
                              log=lambda msg: log(f"owner{k}{msg}"))
        torch.save(m.state_dict(), os.path.join(out, f"owner{k}.pt"))
        gp = os.path.join(out, "go", f"model_params{k + 1}.json")
        save_go_json(m, DS, gp)
        x64 = xva[:64]
        t_logits = predict_logits(m, x64, device).astype(np.float64)
        info["reload_check"] = {
            "torch_vs_numpy64_max_abs": float(np.abs(t_logits - numpy_logits(DS, gp, x64.numpy())).max()),
            "torch_vs_reloaded_max_abs": float(np.abs(t_logits - predict_logits(from_go_json(DS, gp).to(device), x64, device)).max())}
        info["checkpoint_sha256"] = {"pt": C.sha256_file(os.path.join(out, f"owner{k}.pt")), "go_json": C.sha256_file(gp)}
        hist = info.pop("history")
        with open(os.path.join(out, f"history_owner{k}.csv"), "w") as f:
            f.write("epoch,train_loss,val_acc,updates\n")
            for h in hist:
                f.write(f"{h['epoch']},{h['train_loss']},{h['val_acc']},{h['updates']}\n")
        infos.append(info)
        val_logits.append(predict_logits(m, xva, device))
        log(f"owner{k}: best val {info['best_val_acc']:.2f} @ep {info['best_epoch']} reload {info['reload_check']}")
    test_logits = []
    for k in range(n):  # the single full-test evaluation, after selection
        m = NN3Res()
        m.load_state_dict(torch.load(os.path.join(out, f"owner{k}.pt"), map_location="cpu", weights_only=True))
        test_logits.append(predict_logits(m.to(device), xte, device))
    TL = np.stack(test_logits).astype(np.float32)
    np.save(os.path.join(out, "test_logits.npy"), TL)
    vl = np.stack(val_logits)
    met = {"val_acc_ensemble": accuracy(vl.sum(0), yva), "val_acc_local_avg": float(np.mean([accuracy(v, yva) for v in vl])),
           "test_acc_ensemble": accuracy(TL.sum(0), yte), "test_acc_per_owner": [accuracy(l, yte) for l in TL],
           "test_samples": int(len(yte)), "ensemble_rule": "argmax_c sum_i z_i,c (raw logits)",
           "params": sum(p.numel() for p in NN3Res().parameters()), "max_abs_test_logit": float(np.abs(TL).max())}
    C.write_json(os.path.join(out, "metrics.json"), met)
    C.write_json(os.path.join(out, "meta.json"), {
        "dataset": DS, "model": "NN3Res (NN3 + one 1x1-conv residual block, cnn.cse_nn.models.NN3Res)", "seed": seed, "n": n,
        "partition": part, "split_owner_sha256": src_meta["split_owner_sha256"],
        "loss": TrainLoss(loss_name, counts[0], beta).meta(), "local_config": src_meta["local_config"],
        "recipe_source": os.path.join(a.nn3_run, "meta.json"), "seed_formula": "seed*100003 + n*101 + k (as cnn.cse_nn.run)",
        "owners": infos, "wall_s": time.time() - t0,
        "selection": "each owner keeps its epoch with best validation accuracy; test evaluated once after selection",
        "git": C.git_info(), "host": C.host_info(), "created": C.now()})
    log(f"done: {met}")


if __name__ == "__main__":
    main()
