"""Train + evaluate Ours / Local Avg / FedAvg / FedProx / SCAFFOLD / Ideal on shared splits.

Two phases
  tune  (--phase tune): representative condition per dataset (default n=5, Dir 0.5, tuning
        seed 100). Every candidate is trained and scored on the VALIDATION split only; the
        official test set is never evaluated. Writes <out>/tuning/<ds>/selected.json:
        beta per ER loss (Ours), client lr per FL method, FedProx (lr, mu).
  main  (default): the 9 conditions of a dataset with hyper-parameters fixed from
        <out>/tuning/<ds>/selected.json (--hparams tuned, default) or the built-in defaults
        (--hparams defaults; verification only). If several candidates are given
        (--beta-grid / --fl-lr-grid / --fedprox-mu-grid) they are compared on validation
        first, and only the selected candidate is evaluated on the official test set.

Examples
  python -m cnn.cse_nn.run --phase tune --datasets mnist                      # n5 dir0.5, seed 100
  python -m cnn.cse_nn.run --datasets mnist --ns 2 5 10 --partitions balanced dir0.5 dir0.1 \
      --seeds 0 1 2 --methods ours fedavg fedprox scaffold ideal
  python -m cnn.cse_nn.run --datasets mnist --ns 10 --partitions dir0.1 --seeds 0 1 2 \
      --methods ours --losses ce ce_er bs bs_er                           # loss ablation

Output (main): <out-root>/runs/<ds>/n<n>_<partition>/seed<s>/<tag>/{meta.json,metrics.json,...}
               <out-root>/runs/<ds>/ideal/seed<s>/ideal/...
       (tune): <out-root>/tuning/runs/... (no test metrics) and <out-root>/tuning/<ds>/selected.json

Reuse: a finished run is skipped only if its config fingerprint (method, loss, beta, every
training hyper-parameter, split and validation hashes, subsampling) equals the requested one
AND its training-code hash is unchanged. Otherwise the run stops with an error; pass
--overwrite to retrain, or --allow-code-change to accept a run trained by other code.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

from . import common as C
from .data import load_raw, normalize_np, selftest_preprocessing
from .losses import LOSSES, TrainLoss
from .models import from_go_json, make_model, numpy_logits, save_go_json
from .splits import get_partition, get_val, split_dir
from .train import LOCAL_DEFAULTS, LocalConfig, accuracy, cfg_dict, predict_logits, train_local
from baseline.cse_fl.clip import NonFiniteError
from baseline.cse_fl.nn_fl import TABLE_A1, FLConfig, auto_local_steps, run_fl

METHODS = ["ours", "fedavg", "fedprox", "scaffold", "ideal"]
FL_METHODS = ("fedavg", "fedprox", "scaffold")

# ---- built-in defaults (used with --hparams defaults, i.e. verification) ----
DEFAULT_BETA = {"mnist": 0.1, "fmnist": 0.3, "svhn": 0.5, "cifar10": 0.5}  # middle of the legacy candidate sets
# Client SGD lr: legacy FedGen value 0.015 for NN1/NN2. With the correct dataset normalisation NN3's square
# activations diverge with plain SGD at lr >= 0.01 (CIFAR-10) / >= 0.002 (SVHN) within 1-3 rounds (n=2 probes),
# so NN3 starts at 0.001. These are starting points only; the paper runs use the tuned values.
FL_LR_DEFAULT = {"mnist": 0.015, "fmnist": 0.015, "svhn": 0.001, "cifar10": 0.001}

# ---- tuning grids (phase tune) ----
TUNE_BETA_GRID = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
TUNE_FL_LR_GRID = {"mnist": [0.003, 0.01, 0.03, 0.1], "fmnist": [0.003, 0.01, 0.03, 0.1],
                   "svhn": [0.0001, 0.0003, 0.001, 0.003], "cifar10": [0.0001, 0.0003, 0.001, 0.003]}
TUNE_MU_GRID = [0.001, 0.01, 0.1, 1.0]
TUNE_CONDITION = {"n": 5, "partition": "dir0.5", "seed": 100}
TIE_BREAK = "highest validation accuracy; exact ties -> first candidate in grid order (grids ascending)"

# sources whose change alters what a training run produces (paths relative to the repository root)
_TRAIN_SOURCES = ["cse_common/common.py"] + [f"cnn/cse_nn/{f}" for f in ("common.py", "data.py", "models.py", "losses.py",
                                                                         "splits.py", "train.py", "run.py")] \
    + ["baseline/cse_fl/nn_fl.py"]


class ReuseError(RuntimeError):
    pass


NONFINITE = []  # FL runs stopped by a non-finite value in this invocation (exit status 3)


def log(msg):
    print(msg, flush=True)


def code_sha():
    h = hashlib.sha256()
    for f in _TRAIN_SOURCES:
        with open(os.path.join(C.REPO, f), "rb") as fh:
            h.update(f.encode() + b"\0" + fh.read() + b"\0")
    return h.hexdigest()


CODE_SHA = code_sha()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=C._json_default).encode()).hexdigest()


def ours_tag(loss, beta):
    return f"ours_{loss}" + (f"_b{beta:g}" if loss.endswith("_er") else "")


def write_history(path, hist):
    if not hist:
        return
    keys = list(hist[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(hist)


def reusable(d, fp, a):
    """True if d holds a finished run with the same config fingerprint; raises on a stale run."""
    p = os.path.join(d, "meta.json")
    if a.overwrite or not os.path.exists(p):
        return False
    m = C.read_json(p)
    if m.get("status") not in ("complete", "failed"):
        return False
    if "config_fingerprint" not in m:
        raise ReuseError(f"{d}: finished run without a config fingerprint (created by older code). "
                         f"Use a new --out-root or --overwrite.")
    if m["config_fingerprint"] != fp:
        raise ReuseError(f"{d}: existing run was trained with a different configuration "
                         f"(fingerprint {m['config_fingerprint'][:12]} != {fp[:12]}). "
                         f"Use a new --out-root or --overwrite.")
    if m.get("code_sha256") != CODE_SHA and not a.allow_code_change:
        raise ReuseError(f"{d}: existing run was trained by different training code "
                         f"({str(m.get('code_sha256'))[:12]} != {CODE_SHA[:12]}). Pass --allow-code-change to reuse it, "
                         f"or --overwrite to retrain.")
    return True


def local_cfg(ds, a):
    cfg = LocalConfig(**cfg_dict(LOCAL_DEFAULTS[ds]))
    for k in ("optimizer", "lr", "momentum", "weight_decay", "epochs", "batch_size", "scheduler", "augment",
              "aug_copies", "num_workers"):
        v = getattr(a, f"local_{k}", None)
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def resolve_local_steps(spec, clients, batch_size, copies=1):
    if spec == "epoch":
        return 0
    if spec == "auto":
        return auto_local_steps(clients, batch_size, copies)
    return int(spec)


def fl_cfg(ds, a, local, alg, clients):
    cfg = FLConfig()
    cfg.lr = FL_LR_DEFAULT[ds]
    cfg.augment, cfg.aug_copies = local.augment, local.aug_copies
    # budget default: rounds = local epochs of an Ours owner
    cfg.rounds = local.epochs
    for k in ("rounds", "local_epochs", "batch_size", "lr", "optimizer", "clip", "momentum", "weight_decay",
              "lr_decay", "participation", "mu", "server_lr", "num_workers"):
        v = getattr(a, f"fl_{k}", None)
        if v is not None:
            setattr(cfg, k, v)
    if alg == "scaffold":  # SCAFFOLD option II: plain SGD only (clipping, if requested, applies as for the others)
        cfg.optimizer, cfg.momentum = "sgd", 0.0
    spec = a.fl_local_steps or a.fl_local_steps_default
    copies = 1 + (cfg.aug_copies if cfg.augment != "none" else 0)
    cfg.local_steps = resolve_local_steps(spec, clients, cfg.batch_size, copies)
    return cfg, spec


def base_meta(a, ds, seed, device):
    return {"dataset": ds, "model": C.MODEL_OF[ds], "seed": seed, "device": str(device), "git": C.git_info(),
            "code_sha256": CODE_SHA, "host": C.host_info(), "created": C.now(), "argv": sys.argv,
            "phase": a.phase, "functional_verification_only": bool(a.verification),
            "selection": "best validation accuracy (val split held out from the official train set); test unused",
            "preprocessing": "ToTensor -> Normalize" + str(C.NORM[ds])}


def eval_ours_test(d, ds, n, xte, yte, device):
    """Full-test evaluation of the saved owner checkpoints; caches per-owner test logits."""
    L, per = [], []
    for k in range(n):
        m = make_model(ds)
        m.load_state_dict(torch.load(os.path.join(d, f"owner{k}.pt"), map_location="cpu", weights_only=True))
        m.to(device)
        L.append(predict_logits(m, xte, device))
        per.append(accuracy(L[-1], yte))
    L = np.stack(L).astype(np.float32)
    np.save(os.path.join(d, "test_logits.npy"), L)
    return {"test_acc_ensemble": accuracy(L.sum(0), yte), "test_acc_local_avg": float(np.mean(per)),
            "test_acc_local_sd": float(np.std(per, ddof=1)) if n > 1 else 0.0, "test_acc_per_owner": per,
            "test_samples": int(len(yte)), "ensemble_rule": "argmax_c sum_i z_i,c (raw logits)"}


def reload_check(ds, model, go_path, x_sample, device):
    """Max |logit(torch) - logit(numpy float64 forward of the saved Go JSON)| on a few VALIDATION images."""
    a = predict_logits(model, x_sample, device).astype(np.float64)
    b = numpy_logits(ds, go_path, x_sample)
    m2 = from_go_json(ds, go_path).to(device)
    c = predict_logits(m2, x_sample, device).astype(np.float64)
    return {"max_abs_torch_vs_json_f64": float(np.abs(a - b).max()),
            "max_abs_torch_vs_reloaded_json": float(np.abs(a - c).max()), "n_images": int(len(x_sample)),
            "images": "first validation images"}


def select(cands, key):
    """Index of the best finite candidate (ties -> first); None if every candidate is non-finite."""
    best = None
    for i, c in enumerate(cands):
        v = c[key]
        if v is None or not np.isfinite(v):
            continue
        if best is None or v > cands[best][key]:
            best = i
    return best


def tuned_path(out_root, ds):
    return os.path.join(out_root, "tuning", ds, "selected.json")


def load_hparams(a, ds):
    """Ours beta per loss and FL (lr, mu) per method for the main phase."""
    if a.phase == "tune":
        return None
    if a.hparams == "table-a1":
        t = TABLE_A1[ds]
        if a.fl_rounds is not None and a.fl_rounds != t["rounds"]:
            raise SystemExit(f"--hparams table-a1: {ds} uses {t['rounds']} rounds, got --fl-rounds {a.fl_rounds}")
        if local_cfg(ds, a).epochs != t["rounds"]:
            raise SystemExit(f"--hparams table-a1: FL rounds default to the Ours epochs ({local_cfg(ds, a).epochs}), "
                             f"Table A.1 says {t['rounds']}")
        if any(m in a.methods for m in ("ours", "ideal")):
            raise SystemExit("--hparams table-a1 holds FL values only: use --methods fedavg fedprox scaffold")
        return {"source": "Table A.1 (fixed; baseline/cse_fl/nn_fl.py TABLE_A1)", "beta": {},
                "fl": {alg: {"lr": t[alg]["lr"], "mu": t[alg].get("mu", FLConfig().mu)} for alg in FL_METHODS}}
    if a.hparams == "defaults":
        b = a.beta if a.beta is not None else DEFAULT_BETA[ds]
        return {"source": "built-in defaults (not tuned)", "beta": {l: b for l in LOSSES if l.endswith("_er")},
                "fl": {alg: {"lr": FL_LR_DEFAULT[ds], "mu": FLConfig().mu} for alg in FL_METHODS}}
    p = tuned_path(a.tuning_root or a.out_root, ds)
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found: run `--phase tune --datasets {ds}` first, or pass --hparams defaults "
                         f"(verification only)")
    s = C.read_json(p)
    root = a.tuning_root or a.out_root
    return {"source": f"tuned: <{'tuning-root' if a.tuning_root else 'out-root'}>/{C.rel(p, root)} "
                      f"(sha256 {C.sha256_file(p)[:16]})", "beta": s["beta"], "fl": s["fl"],
            "tuning_file_sha256": C.sha256_file(p)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_path_args(ap)
    ap.add_argument("--phase", choices=["main", "tune"], default="main")
    ap.add_argument("--hparams", choices=["tuned", "defaults", "table-a1"], default="tuned",
                    help="main phase: hyper-parameters from <tuning-root>/tuning/<ds>/selected.json, built-in defaults, "
                         "or (FL only) the fixed Table A.1 values")
    ap.add_argument("--tuning-root", default=None, help="out-root holding tuning/<ds>/selected.json (default --out-root)")
    ap.add_argument("--datasets", nargs="+", default=C.DATASETS, choices=C.DATASETS)
    ap.add_argument("--ns", nargs="+", type=int, default=None)
    ap.add_argument("--partitions", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--methods", nargs="+", default=None, choices=METHODS)
    ap.add_argument("--losses", nargs="+", default=["bs_er"], choices=LOSSES, help="loss(es) for Ours owners")
    ap.add_argument("--beta", type=float, default=None, help="(--hparams defaults) ER coefficient")
    ap.add_argument("--beta-grid", type=float, nargs="*", default=None,
                    help="candidates compared on validation (tune default: %s)" % TUNE_BETA_GRID)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--min-owner-samples", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--allow-code-change", action="store_true",
                    help="reuse finished runs whose training-code hash differs (recorded)")
    ap.add_argument("--splits-only", action="store_true",
                    help="only create/verify the validation and owner splits (no hyper-parameters, no test set)")
    ap.add_argument("--no-tuning-split", action="store_true",
                    help="with --splits-only in the main phase: do not also create the tuning split (n5 dir0.5 seed 100)")
    ap.add_argument("--verification", action="store_true", help="mark outputs as functional verification only")
    ap.add_argument("--max-train-per-owner", type=int, default=None,
                    help="(verification) subsample each owner's split to at most this many samples")
    for k, t in [("optimizer", str), ("lr", float), ("momentum", float), ("weight_decay", float), ("epochs", int),
                 ("batch_size", int), ("scheduler", str), ("augment", str), ("aug_copies", int), ("num_workers", int)]:
        ap.add_argument(f"--local-{k.replace('_', '-')}", dest=f"local_{k}", type=t, default=None)
    for k, t in [("rounds", int), ("local_epochs", int), ("batch_size", int), ("lr", float), ("optimizer", str),
                 ("clip", float), ("momentum", float), ("weight_decay", float), ("lr_decay", float),
                 ("participation", float), ("mu", float), ("server_lr", float), ("num_workers", int)]:
        ap.add_argument(f"--fl-{k.replace('_', '-')}", dest=f"fl_{k}", type=t, default=None)
    ap.add_argument("--fl-local-steps", default=None,
                    help="local work per round for ALL FL methods: 'auto' (common K = mean_k ceil(n_k/B)), an int K, "
                         "or 'epoch' (one pass per owner; SCAFFOLD then uses each owner's own K_i). "
                         "Default: --fl-local-steps-default")
    ap.add_argument("--fl-local-steps-default", default="auto", help="default local work (auto|epoch|int)")
    ap.add_argument("--fl-lr-grid", type=float, nargs="*", default=None, help="client lr candidates (validation)")
    ap.add_argument("--fedprox-mu-grid", type=float, nargs="*", default=None, help="FedProx mu candidates")
    ap.add_argument("--aux-variant", default=None,
                    help="auxiliary (non-main) FL comparison: run tags become <method>__<name>, recorded as aux_variant "
                         "and reported separately (results/aux_summary.csv); main-phase FL methods only")
    ap.add_argument("--fedprox-lr-from-fedavg", action="store_true",
                    help="tune: FedProx uses the FedAvg-selected lr and tunes mu only")
    a = ap.parse_args(argv)
    tune = a.phase == "tune"
    a.ns = a.ns or ([TUNE_CONDITION["n"]] if tune else C.NS)
    a.partitions = a.partitions or ([TUNE_CONDITION["partition"]] if tune else C.PARTITIONS)
    a.seeds = a.seeds or ([TUNE_CONDITION["seed"]] if tune else [0, 1, 2])
    a.methods = a.methods or (["ours", "fedavg", "fedprox", "scaffold"] if tune else METHODS)
    if a.aux_variant:
        if tune or any(m not in FL_METHODS for m in a.methods):
            raise SystemExit("--aux-variant is for main-phase FedAvg/FedProx/SCAFFOLD runs only")
    if tune and "ideal" in a.methods:
        raise SystemExit("Ideal uses the fixed local configuration and is not tuned")
    runs_root = os.path.join(a.out_root, "tuning", "runs") if tune else os.path.join(a.out_root, "runs")
    device = C.resolve_device(a.device)
    inv = {"time": C.now(), "argv": sys.argv, "phase": a.phase, "git": C.git_info(), "code_sha256": CODE_SHA,
           "host": C.host_info(), "device": str(device), "data_root_is_env": "CSE_DATA_ROOT" in os.environ}
    os.makedirs(os.path.join(a.out_root, "logs"), exist_ok=True)
    with open(os.path.join(a.out_root, "logs", "invocations.jsonl"), "a") as f:
        f.write(json.dumps(inv, default=C._json_default) + "\n")
    log(f"device={device} phase={a.phase} data_root={a.data_root} out_root={a.out_root} code_sha={CODE_SHA[:12]}")

    if a.splits_only:
        # splits depend only on the official TRAIN labels: no hyper-parameters, no test set.
        # The main phase also creates the tuning split (n=5, Dir 0.5, seed 100) unless --no-tuning-split.
        jobs = [(s, a.ns, a.partitions) for s in a.seeds]
        if not tune and not a.no_tuning_split:
            jobs.append((TUNE_CONDITION["seed"], [TUNE_CONDITION["n"]], [TUNE_CONDITION["partition"]]))
        for ds in a.datasets:
            _, ytr = load_raw(ds, "train", a.data_root, a.download)
            for seed, ns, parts in jobs:
                val_idx = get_val(a.out_root, ds, seed, ytr, a.val_frac)
                for n in ns:
                    for part in parts:
                        _, si = get_partition(a.out_root, ds, seed, n, part, ytr, val_idx, a.min_owner_samples)
                        log(f"  split {ds} seed{seed} n{n} {part}: sizes {[o['size'] for o in si['owners']]} "
                            f"unused {si['unused']} (attempts {si['attempts']})")
        log("splits written under " + os.path.join(a.out_root, "splits"))
        return

    for ds in a.datasets:
        t_ds = time.time()
        xtr, ytr = load_raw(ds, "train", a.data_root, a.download)
        lcfg = local_cfg(ds, a)
        hp = load_hparams(a, ds)
        if not tune:
            xte_u8, yte = load_raw(ds, "test", a.data_root, a.download)
            e_np, e_t = selftest_preprocessing(ds, xte_u8)
            assert e_np < 1e-6 and e_t < 1e-6
            xte = torch.from_numpy(normalize_np(ds, xte_u8))
        log(f"== {ds}: train {len(ytr)}; hparams: {hp['source'] if hp else 'tuning'}")
        tuning_sel = {"beta": {}, "fl": {}, "records": []}
        for seed in a.seeds:
            val_idx = get_val(a.out_root, ds, seed, ytr, a.val_frac)
            xva = torch.from_numpy(normalize_np(ds, xtr[val_idx]))
            yva = ytr[val_idx]
            val = (xva, yva)
            sdir = split_dir(a.out_root, ds, seed)
            val_sha = C.read_json(os.path.join(sdir, "val.json"))["sha256"]

            # ---------------- Ideal: once per (dataset, seed), on all non-validation training data
            if "ideal" in a.methods:
                d = os.path.join(runs_root, ds, "ideal", f"seed{seed}", "ideal")
                pool = np.setdiff1d(np.arange(len(ytr)), val_idx)
                if a.max_train_per_owner:
                    pool = np.sort(np.random.default_rng(seed).choice(pool, min(len(pool), a.max_train_per_owner * 2),
                                                                      replace=False))
                fp = fingerprint({"method": "ideal", "local": cfg_dict(lcfg), "pool_sha256": C.sha256_ints(pool),
                                  "val_sha256": val_sha, "seed": seed})
                if reusable(d, fp, a):
                    log(f"  [ideal] seed {seed}: done, skipped")
                else:
                    os.makedirs(os.path.join(d, "go"), exist_ok=True)
                    log(f"  [ideal] seed {seed}: {len(pool)} samples")
                    C.seed_everything(seed * 7919 + 1)
                    m, info = train_local(make_model(ds), ds, xtr[pool], ytr[pool], TrainLoss("ce"), lcfg, val, device,
                                          seed * 7919 + 1)
                    torch.save(m.state_dict(), os.path.join(d, "model.pt"))
                    save_go_json(m, ds, os.path.join(d, "go", "model_params.json"))
                    rc = reload_check(ds, m, os.path.join(d, "go", "model_params.json"), xva[:16], device)
                    info["checkpoint_sha256"] = {"pt": C.sha256_file(os.path.join(d, "model.pt")),
                                                 "go_json": C.sha256_file(os.path.join(d, "go", "model_params.json"))}
                    te = accuracy(predict_logits(m, xte, device), yte)
                    write_history(os.path.join(d, "history.csv"), info.pop("history"))
                    meta = base_meta(a, ds, seed, device) | {
                        "method": "ideal", "tag": "ideal", "n": 1, "partition": "centralized",
                        "train_data": "official train minus validation (= union of owner data of every Dirichlet "
                                      "partition; a balanced partition leaves |pool| mod n < n samples unused)",
                        "n_train": int(len(pool)), "val_file": C.rel(os.path.join(sdir, "val.json"), a.out_root),
                        "loss": TrainLoss("ce").meta(), "local_config": cfg_dict(lcfg), **info, "reload_check": rc,
                        "hparam_source": "fixed local configuration (LOCAL_DEFAULTS, not tuned)",
                        "config_fingerprint": fp, "selected_by_val": True, "test_evaluated": True,
                        "status": "complete"}
                    C.write_json(os.path.join(d, "metrics.json"), {"test_acc": te, "test_samples": int(len(yte)),
                                                                   "best_val_acc": info["best_val_acc"]})
                    C.write_json(os.path.join(d, "meta.json"), meta)
                    log(f"  [ideal] seed {seed}: val {info['best_val_acc']:.2f} (epoch {info['best_epoch']}) test {te:.2f}")

            for n in a.ns:
                for part in a.partitions:
                    owners, sinfo = get_partition(a.out_root, ds, seed, n, part, ytr, val_idx, a.min_owner_samples)
                    if a.max_train_per_owner:
                        rs = np.random.default_rng(seed + 17)
                        owners = [np.sort(rs.choice(o, min(len(o), a.max_train_per_owner), replace=False)) for o in owners]
                    split_file = C.rel(os.path.join(sdir, f"n{n}_{part}.json"), a.out_root)
                    cond = os.path.join(runs_root, ds, f"n{n}_{part}", f"seed{seed}")
                    counts = [np.bincount(ytr[o], minlength=C.NUM_CLASSES).tolist() for o in owners]
                    data_fp = {"split_owner_sha256": [C.sha256_ints(o) for o in owners], "val_sha256": val_sha,
                               "seed": seed, "n": n, "partition": part, "subsample": a.max_train_per_owner}
                    common_meta = base_meta(a, ds, seed, device) | {
                        "n": n, "partition": part, "alpha": C.partition_alpha(part), "split_file": split_file,
                        "split_owner_sha256": [o["sha256"] for o in sinfo["owners"]],
                        "split_unused_samples": sinfo.get("unused"),
                        "val_file": C.rel(os.path.join(sdir, "val.json"), a.out_root),
                        "owner_sizes_used": [int(len(o)) for o in owners], "owner_class_counts_used": counts,
                        "subsampled_for_verification": a.max_train_per_owner}
                    log(f"  -- {ds} n={n} {part} seed={seed}: owner sizes {[len(o) for o in owners]}")

                    # ------------------------------------------------ Ours
                    if "ours" in a.methods:
                        for loss in a.losses:
                            if not loss.endswith("_er"):
                                betas = [0.0]
                            elif a.beta_grid:
                                betas = list(a.beta_grid)
                            elif tune:
                                betas = list(TUNE_BETA_GRID)
                            else:
                                betas = [float(hp["beta"][loss])]
                            cands = []
                            for b in betas:
                                tag = ours_tag(loss, b)
                                d = os.path.join(cond, tag)
                                fp = fingerprint({"method": "ours", "loss": loss, "beta": b, "local": cfg_dict(lcfg),
                                                  **data_fp})
                                if reusable(d, fp, a):
                                    log(f"    [{tag}] done, skipped")
                                    cands.append({"tag": tag, "dir": d, "beta": b,
                                                  **C.read_json(os.path.join(d, "metrics.json"))})
                                    continue
                                os.makedirs(os.path.join(d, "go"), exist_ok=True)
                                for f in ("test_logits.npy",):
                                    if os.path.exists(os.path.join(d, f)):
                                        os.remove(os.path.join(d, f))
                                infos, val_logits, t0 = [], [], time.time()
                                for k, o in enumerate(owners):
                                    C.seed_everything(seed * 100003 + n * 101 + k)
                                    lf = TrainLoss(loss, counts[k], b)
                                    m, info = train_local(make_model(ds), ds, xtr[o], ytr[o], lf, lcfg, val, device,
                                                          seed * 100003 + n * 101 + k)
                                    torch.save(m.state_dict(), os.path.join(d, f"owner{k}.pt"))
                                    gp = os.path.join(d, "go", f"model_params{k + 1}.json")
                                    save_go_json(m, ds, gp)
                                    info["reload_check"] = reload_check(ds, m, gp, xva[:16], device)
                                    info["checkpoint_sha256"] = {
                                        "pt": C.sha256_file(os.path.join(d, f"owner{k}.pt")), "go_json": C.sha256_file(gp)}
                                    info["loss"] = lf.meta()
                                    info["class_counts"] = counts[k]
                                    write_history(os.path.join(d, f"history_owner{k}.csv"), info.pop("history"))
                                    infos.append(info)
                                    val_logits.append(predict_logits(m, xva, device))
                                    log(f"    [{tag}] owner {k + 1}/{n}: {len(o)} samples, best val "
                                        f"{info['best_val_acc']:.2f} @ep {info['best_epoch']}")
                                vl = np.stack(val_logits)
                                fin = bool(np.isfinite(vl).all())
                                met = {"val_acc_ensemble": accuracy(vl.sum(0), yva) if fin else float("nan"),
                                       "val_acc_local_avg": float(np.mean([accuracy(v, yva) for v in vl])) if fin
                                       else float("nan")}
                                C.write_json(os.path.join(d, "metrics.json"), met)
                                C.write_json(os.path.join(d, "meta.json"), common_meta | {
                                    "method": "ours", "tag": tag, "loss": TrainLoss(loss, counts[0], b).meta(),
                                    "local_config": cfg_dict(lcfg), "owners": infos,
                                    "hparam_source": "tuning grid" if tune else
                                    (hp["source"] if len(betas) == 1 else "per-condition validation grid"),
                                    "selection_per_owner": "each owner keeps its epoch with best validation accuracy",
                                    "local_avg_definition": "arithmetic mean of per-owner full-test accuracies",
                                    "go_checkpoints": "go/model_params<k>.json (k = owner index + 1)",
                                    "config_fingerprint": fp, "wall_s": time.time() - t0,
                                    "selected_by_val": None, "test_evaluated": False,
                                    "status": "complete" if fin else "failed"})
                                log(f"    [{tag}] val ensemble {met['val_acc_ensemble']:.2f} "
                                    f"local-avg {met['val_acc_local_avg']:.2f}")
                                cands.append({"tag": tag, "dir": d, "beta": b, **met})
                            bi = select(cands, "val_acc_ensemble")
                            for i, c in enumerate(cands):  # mark selection
                                mp = os.path.join(c["dir"], "meta.json")
                                m = C.read_json(mp)
                                m["selected_by_val"] = (i == bi)
                                C.write_json(mp, m)
                            selrec = {"criterion": "validation ensemble accuracy (sum of owner logits)",
                                      "tie_break": TIE_BREAK, "selected": cands[bi]["tag"] if bi is not None else None,
                                      "status": "ok" if bi is not None else "failed: every candidate non-finite",
                                      "grid": [{"tag": c["tag"], "beta": c["beta"],
                                                "val_acc_ensemble": c["val_acc_ensemble"]} for c in cands]}
                            if len(cands) > 1 or tune:
                                C.write_json(os.path.join(cond, f"ours_{loss}_beta_selection.json"), selrec)
                            if tune:
                                tuning_sel["records"].append({"method": "ours", "loss": loss, **selrec})
                                if bi is not None and loss.endswith("_er"):
                                    tuning_sel["beta"][loss] = cands[bi]["beta"]
                                continue
                            if bi is None:
                                log(f"    [ours_{loss}] FAILED: every candidate diverged")
                                continue
                            c = cands[bi]
                            m = C.read_json(os.path.join(c["dir"], "meta.json"))
                            if not m.get("test_evaluated") or not os.path.exists(os.path.join(c["dir"], "test_logits.npy")):
                                met = C.read_json(os.path.join(c["dir"], "metrics.json"))
                                met |= eval_ours_test(c["dir"], ds, n, xte, yte, device)
                                C.write_json(os.path.join(c["dir"], "metrics.json"), met)
                                m["test_evaluated"] = True
                                m["test_eval"] = "official test set, all samples; evaluated after validation selection"
                                C.write_json(os.path.join(c["dir"], "meta.json"), m)
                                log(f"    [{c['tag']}] selected; test ensemble {met['test_acc_ensemble']:.2f} "
                                    f"local-avg {met['test_acc_local_avg']:.2f}")

                    # ------------------------------------------------ FL baselines
                    clients = [(xtr[o], ytr[o]) for o in owners]
                    fedavg_lr = None
                    for alg in FL_METHODS:
                        if alg not in a.methods:
                            continue
                        base, steps_spec = fl_cfg(ds, a, lcfg, alg, clients)
                        if tune:
                            lrs = a.fl_lr_grid or TUNE_FL_LR_GRID[ds]
                            if alg == "fedprox" and a.fedprox_lr_from_fedavg:
                                if fedavg_lr is None:
                                    raise SystemExit("--fedprox-lr-from-fedavg needs fedavg in --methods (run first)")
                                lrs = [fedavg_lr]
                            mus = (a.fedprox_mu_grid or TUNE_MU_GRID) if alg == "fedprox" else [base.mu]
                        else:
                            lrs = a.fl_lr_grid or [hp["fl"][alg]["lr"]]
                            mus = (a.fedprox_mu_grid or [hp["fl"][alg]["mu"]]) if alg == "fedprox" else [base.mu]
                        grid = []
                        for lr in lrs:
                            for mu in mus:
                                c = FLConfig(**cfg_dict(base)); c.lr, c.mu = float(lr), float(mu)
                                grid.append(c)
                        tag = alg + (f"__{a.aux_variant}" if a.aux_variant else "")
                        d = os.path.join(cond, tag)
                        fp = fingerprint({"method": alg, "aux_variant": a.aux_variant, "grid": [cfg_dict(c) for c in grid], "local_steps_spec": steps_spec,
                                          **data_fp})
                        if reusable(d, fp, a):
                            log(f"    [{alg}] done, skipped")
                            if tune:
                                m = C.read_json(os.path.join(d, "meta.json"))
                                if m["status"] == "complete":
                                    tuning_sel["fl"][alg] = {"lr": m["fl_config"]["lr"], "mu": m["fl_config"]["mu"]}
                                    if alg == "fedavg":
                                        fedavg_lr = m["fl_config"]["lr"]
                                tuning_sel["records"].append({"method": alg, **m["tuning"]})
                            continue
                        os.makedirs(os.path.join(d, "go"), exist_ok=True)
                        tuning, results = [], []
                        nonfinite = None
                        for gi, c in enumerate(grid):
                            log(f"    [{alg}] config {gi + 1}/{len(grid)}: lr={c.lr} mu={c.mu if alg == 'fedprox' else '-'} "
                                f"rounds={c.rounds} K={c.local_steps or 'epoch'} bs={c.batch_size} opt={c.optimizer} "
                                f"clip={c.clip:g}")
                            try:
                                m, info = run_fl(alg, lambda: make_model(ds), ds, clients, c, val, device, seed * 31 + 5)
                            except NonFiniteError as e:
                                nonfinite = {**e.info, "lr": c.lr, "mu": c.mu if alg == "fedprox" else None}
                                break
                            tuning.append({"lr": c.lr, "mu": c.mu if alg == "fedprox" else None,
                                           "best_val_acc": info["best_val_acc"], "best_round": info["best_round"],
                                           "diverged": info["diverged"]})
                            results.append((m, info, c))
                        if nonfinite is not None:
                            rec = {"dataset": ds, "n": n, "partition": part, "seed": seed, "method": tag, **nonfinite,
                                   "time": C.now()}
                            C.write_json(os.path.join(d, "meta.json"), common_meta | {
                                "method": alg, "tag": tag, "aux_variant": a.aux_variant, "fl_config": cfg_dict(c),
                                "local_steps_spec": steps_spec, "config_fingerprint": fp, "status": "failed",
                                "failure": "non-finite value (no fallback checkpoint; comparison on hold)",
                                "nonfinite": nonfinite, "selected_by_val": False, "test_evaluated": False})
                            os.makedirs(os.path.join(a.out_root, "alerts"), exist_ok=True)
                            with open(os.path.join(a.out_root, "alerts", "nonfinite.jsonl"), "a") as f:
                                f.write(json.dumps(rec) + "\n")
                            log(f"    [{alg}] NONFINITE {json.dumps(rec)}")
                            NONFINITE.append(rec)
                            continue
                        bi = select(tuning, "best_val_acc")
                        tun = {"criterion": "best-round validation accuracy of the global model",
                               "tie_break": TIE_BREAK, "grid": tuning,
                               "selected": None if bi is None else {"lr": tuning[bi]["lr"], "mu": tuning[bi]["mu"]}}
                        if bi is None:
                            C.write_json(os.path.join(d, "meta.json"), common_meta | {
                                "method": alg, "tag": tag, "aux_variant": a.aux_variant, "config_fingerprint": fp, "tuning": tun,
                                "status": "failed", "failure": "every candidate diverged (non-finite validation)"})
                            log(f"    [{alg}] FAILED: every candidate diverged")
                            if tune:
                                tuning_sel["records"].append({"method": alg, **tun})
                            continue
                        m, info, c = results[bi]
                        torch.save(m.state_dict(), os.path.join(d, "model.pt"))
                        save_go_json(m, ds, os.path.join(d, "go", "model_params.json"))
                        rc = reload_check(ds, m, os.path.join(d, "go", "model_params.json"), xva[:16], device)
                        info["checkpoint_sha256"] = {"pt": C.sha256_file(os.path.join(d, "model.pt")),
                                                     "go_json": C.sha256_file(os.path.join(d, "go", "model_params.json"))}
                        write_history(os.path.join(d, "history.csv"), info.pop("history"))
                        met = {"best_val_acc": info["best_val_acc"]}
                        if not tune:
                            met |= {"test_acc": accuracy(predict_logits(m, xte, device), yte),
                                    "test_samples": int(len(yte))}
                        C.write_json(os.path.join(d, "metrics.json"), met)
                        C.write_json(os.path.join(d, "meta.json"), common_meta | {
                            "method": alg, "tag": tag, "aux_variant": a.aux_variant, "fl_config": cfg_dict(c),
                            "local_steps_spec": steps_spec, **info,
                            "reload_check": rc, "tuning": tun, "config_fingerprint": fp,
                            "hparam_source": "tuning grid" if tune else
                            (hp["source"] if len(grid) == 1 else "per-condition validation grid"),
                            "selected_by_val": True, "test_evaluated": not tune, "status": "complete"})
                        if tune:
                            tuning_sel["fl"][alg] = {"lr": c.lr, "mu": c.mu if alg == "fedprox" else None}
                            tuning_sel["records"].append({"method": alg, **tun})
                            if alg == "fedavg":
                                fedavg_lr = c.lr
                        log(f"    [{alg}] selected lr={c.lr} mu={c.mu if alg == 'fedprox' else '-'}: val "
                            f"{info['best_val_acc']:.2f} (round {info['best_round']})"
                            + ("" if tune else f" test {met['test_acc']:.2f}"))
        if tune:
            p = tuned_path(a.out_root, ds)
            prev = C.read_json(p) if os.path.exists(p) else {"beta": {}, "fl": {}, "records": []}
            out = {"dataset": ds, "condition": {"n": a.ns, "partition": a.partitions, "seed": a.seeds},
                   "criterion": "validation accuracy only (official test never evaluated during tuning)",
                   "tie_break": TIE_BREAK, "code_sha256": CODE_SHA, "git": C.git_info(), "created": C.now(),
                   "local_config_ours_ideal": cfg_dict(lcfg),
                   "fl_shared": {k: v for k, v in cfg_dict(fl_cfg(ds, a, lcfg, "fedavg",
                                                                  [(None, np.zeros(1))])[0]).items()
                                 if k not in ("lr", "mu", "local_steps")},
                   "fl_local_steps_spec": {alg: (a.fl_local_steps or ("auto" if alg == "scaffold"
                                                                       else a.fl_local_steps_default))
                                           for alg in FL_METHODS},
                   "beta": prev["beta"] | tuning_sel["beta"], "fl": prev["fl"] | tuning_sel["fl"],
                   "records": [r for r in prev.get("records", [])
                               if (r["method"], r.get("loss")) not in {(x["method"], x.get("loss"))
                                                                       for x in tuning_sel["records"]}]
                              + tuning_sel["records"]}
            C.write_json(p, out)
            log(f"  tuning selection written: {p}\n    beta={out['beta']} fl={out['fl']}")
        log(f"== {ds} finished in {time.time() - t_ds:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except ReuseError as e:
        sys.exit(f"ERROR: {e}")
    if NONFINITE:
        print(f"NONFINITE: {len(NONFINITE)} FL run(s) stopped by a non-finite value: {NONFINITE}", flush=True)
        sys.exit(3)
