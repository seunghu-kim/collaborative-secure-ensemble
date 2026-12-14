"""FedAvg / FedProx / SCAFFOLD for logistic regression (horizontal and vertical owner splits).

Training recipe of baseline/logistic/main.py, unchanged: global weights and bias start at 0; every round every
owner loads the global model restricted to the features it holds, trains `local_epochs` = 32 epochs of plain SGD
(lr 0.001, batch 32, shuffled, BCE on sigmoid outputs), and the server averages the owners' full-length weight
vectors (zeros on features an owner does not hold) and biases with weights n_i / sum_j n_j; 100 rounds; the final
global model is evaluated (sigmoid(X w + b) > 0.5). FedProx adds mu/2 ||w - w_global||^2 over the weights (not
the bias), mu = 0.1.

SCAFFOLD (option II), same lr and budget as FedAvg: the owner's step uses g - c_i + c on the coordinates it holds
(its feature weights and the bias); c_i^+ = c_i - c + (x - y_i) / (K_i lr) on those coordinates, K_i = the
owner's actual number of local steps; the coordinates it does not hold are never updated, and their c_i stays 0.
Server: x <- x + (1/N) sum_i (y_i - x) with y_i the same zero-filled vector FedAvg averages, c <- c + (1/N)
sum_i dc_i. With a horizontal split every owner holds every coordinate.

Every method applies the common clipping rule (baseline/cse_fl/clip.py) to the update direction of each local
step, over the coordinates of the owner's local model only. Non-finite values raise NonFiniteError.
All computations in float32, as in baseline/logistic.
"""
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .clip import NonFiniteError, all_finite, clip_direction_


@dataclass
class LRFLConfig:
    rounds: int = 100
    local_epochs: int = 32
    batch_size: int = 32
    lr: float = 0.001
    mu: float = 0.1          # FedProx
    clip: float = 1.0


def _local_params(W, b, feats):
    w = W[feats].clone().requires_grad_(True)
    bb = b.clone().requires_grad_(True)
    return w, bb


def run_lr_fl(alg, Xtr, ytr, owners, vertical, cfg: LRFLConfig, seed):
    """owners: row index lists (horizontal) or feature index lists (vertical). Returns (W, b, info)."""
    assert alg in ("fedavg", "fedprox", "scaffold")
    X = torch.as_tensor(np.asarray(Xtr, np.float32))
    y = torch.as_tensor(np.asarray(ytr, np.float32))
    D = X.shape[1]
    N = len(owners)
    if vertical:
        data = [(X[:, f], y, torch.as_tensor(np.asarray(f, np.int64))) for f in owners]
    else:
        allf = torch.arange(D)
        data = [(X[o], y[o], allf) for o in owners]
    nk = np.array([len(d[1]) for d in data], np.float64)
    gens = [torch.Generator().manual_seed(seed * 1000 + k) for k in range(N)]
    W = torch.zeros(D)
    b = torch.zeros(1)
    if alg == "scaffold":
        cW, cb = torch.zeros(D), torch.zeros(1)
        ciW = [torch.zeros(D) for _ in range(N)]
        cib = [torch.zeros(1) for _ in range(N)]
    bce = torch.nn.BCELoss()
    clipped = np.zeros(N, np.int64)
    steps_tot = np.zeros(N, np.int64)
    norm_max = 0.0
    for r in range(1, cfg.rounds + 1):
        Ws, bs, dW, db = [], [], [], []
        for k, (Xk, yk, f) in enumerate(data):
            w, bb = _local_params(W, b, f)
            w0, b0 = w.detach().clone(), bb.detach().clone()
            steps = 0
            for _ in range(cfg.local_epochs):
                perm = torch.randperm(len(yk), generator=gens[k])
                for i in range(0, len(yk), cfg.batch_size):
                    j = perm[i:i + cfg.batch_size]
                    z = Xk[j] @ w + bb
                    if not bool(torch.isfinite(z).all()):   # BCELoss would raise on NaN probabilities
                        raise NonFiniteError("logits", r, k, steps + 1, "training logits")
                    loss = bce(torch.sigmoid(z), yk[j])
                    if not math.isfinite(float(loss)):
                        raise NonFiniteError("loss", r, k, steps + 1, f"{float(loss)}")
                    obj = loss
                    if alg == "fedprox":
                        obj = loss + cfg.mu / 2 * ((w - w0) ** 2).sum()   # weights only, as baseline/logistic
                    gw, gb = torch.autograd.grad(obj, [w, bb])
                    if alg == "scaffold":
                        gw = gw - ciW[k][f] + cW[f]
                        gb = gb - cib[k] + cb
                    norm, was = clip_direction_([gw, gb], cfg.clip)
                    if not math.isfinite(norm):
                        raise NonFiniteError("gradient", r, k, steps + 1, f"update-direction norm {norm}")
                    norm_max = max(norm_max, norm)
                    clipped[k] += was
                    with torch.no_grad():
                        w -= cfg.lr * gw
                        bb -= cfg.lr * gb
                    steps += 1
            if not all_finite([w, bb]):
                raise NonFiniteError("parameter", r, k, steps, "local model after the round's local steps")
            steps_tot[k] += steps
            wf = torch.zeros(D)
            wf[f] = w.detach()
            Ws.append(wf)
            bs.append(bb.detach().clone())
            if alg == "scaffold":
                new_w = ciW[k][f] - cW[f] + (w0 - w.detach()) / (steps * cfg.lr)
                new_b = cib[k] - cb + (b0 - bb.detach()) / (steps * cfg.lr)
                if not all_finite([new_w, new_b]):
                    raise NonFiniteError("control variate", r, k, steps, "c_i^+")
                d = torch.zeros(D)
                d[f] = new_w - ciW[k][f]
                dW.append(d)
                db.append(new_b - cib[k])
                ciW[k] = ciW[k].clone()
                ciW[k][f] = new_w
                cib[k] = new_b
        if alg == "scaffold":
            W = W + sum(wi - W for wi in Ws) / N
            b = b + sum(bi - b for bi in bs) / N
            cW = cW + sum(dW) / N
            cb = cb + sum(db) / N
            if not all_finite([cW, cb]):
                raise NonFiniteError("control variate", r, None, None, "global c")
        else:
            wts = nk / nk.sum()
            W = sum(float(a) * wi for a, wi in zip(wts, Ws))
            b = sum(float(a) * bi for a, bi in zip(wts, bs))
        if not all_finite([W, b]):
            raise NonFiniteError("parameter", r, None, None, "global model after aggregation")
    info = {"config": asdict(cfg), "clipped_steps_per_owner": clipped.tolist(),
            "clipped_steps_total": int(clipped.sum()), "local_steps_per_owner": steps_tot.tolist(),
            "local_steps_total": int(steps_tot.sum()), "update_direction_norm_max": norm_max,
            "samples_per_owner": nk.astype(int).tolist(),
            "aggregation": ("x += mean_i(y_i - x), c += mean_i dc_i (uniform)" if alg == "scaffold"
                            else "sum_i n_i/sum_j n_j * y_i"),
            "clip_rule": f"g <- g / max(1, ||g||_2 / {cfg.clip:g}) over the owner's local coordinates, every step"}
    return W.numpy().astype(np.float64), b.numpy().astype(np.float64), info


def predict(W, b, X):
    """Logit and the existing decision rule sigmoid(X w + b) > 0.5 (float32, as baseline/logistic)."""
    z = (torch.as_tensor(np.asarray(X, np.float32)) @ torch.as_tensor(W, dtype=torch.float32)
         + torch.as_tensor(b, dtype=torch.float32))
    if not bool(torch.isfinite(z).all()):
        raise NonFiniteError("logits", -1, None, None, "test logits of the final global model")
    return z.numpy(), (torch.sigmoid(z) > 0.5).numpy().astype(np.int64)
