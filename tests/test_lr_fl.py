"""Logistic-regression FL baselines on small examples.

  python -m pytest -q tests/test_lr_fl.py      (from the repository root)

1. FedAvg / FedProx / SCAFFOLD (horizontal and vertical) equal an independent float64 loop that uses the same
   shuffles: full direction (BCE gradient [+ FedProx weights-only proximal gradient | - c_i + c]) -> clip once ->
   step; FedAvg/FedProx n_i-weighted zero-filled average, SCAFFOLD option II with K_i.
2. Vertical masks: an owner never changes the weights of features it does not hold (also through SCAFFOLD's
   correction), and its control variate stays 0 there.
3. Non-finite inputs stop the run.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repository root
import baseline.cse_fl.lr_fl as L  # noqa: E402
from baseline.cse_fl.clip import NonFiniteError  # noqa: E402


def toy(seed=0, n=37, d=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32) * 3
    y = (X[:, 0] - X[:, 1] + rng.normal(size=n) > 0).astype(np.int64)
    return X, y


def reference(alg, X, y, owners, vertical, cfg, seed):
    X = X.astype(np.float64); y = y.astype(np.float64)
    D, N = X.shape[1], len(owners)
    data = [(X[:, f], y, np.asarray(f)) for f in owners] if vertical else [(X[o], y[o], np.arange(D)) for o in owners]
    nk = np.array([len(d[1]) for d in data], float)
    gens = [torch.Generator().manual_seed(seed * 1000 + k) for k in range(N)]
    W, b = np.zeros(D), 0.0
    cW, cb = np.zeros(D), 0.0
    ciW, cib = [np.zeros(D) for _ in range(N)], [0.0] * N
    n_clip = 0
    for _ in range(cfg.rounds):
        Ws, bs, dW, db = [], [], [], []
        for k, (Xk, yk, f) in enumerate(data):
            w, bb = W[f].copy(), b
            w0, b0 = w.copy(), bb
            steps = 0
            for _ in range(cfg.local_epochs):
                perm = torch.randperm(len(yk), generator=gens[k]).numpy()
                for i in range(0, len(yk), cfg.batch_size):
                    j = perm[i:i + cfg.batch_size]
                    p = 1 / (1 + np.exp(-(Xk[j] @ w + bb)))
                    gw = Xk[j].T @ (p - yk[j]) / len(j)
                    gb = float(np.mean(p - yk[j]))
                    if alg == "fedprox":
                        gw = gw + cfg.mu * (w - w0)
                    if alg == "scaffold":
                        gw = gw - ciW[k][f] + cW[f]
                        gb = gb - cib[k] + cb
                    nrm = np.sqrt((gw ** 2).sum() + gb ** 2)
                    fct = 1 / max(1, nrm / cfg.clip)
                    n_clip += nrm > cfg.clip
                    w, bb = w - cfg.lr * fct * gw, bb - cfg.lr * fct * gb
                    steps += 1
            wf = np.zeros(D); wf[f] = w
            Ws.append(wf); bs.append(bb)
            if alg == "scaffold":
                nw = ciW[k][f] - cW[f] + (w0 - w) / (steps * cfg.lr)
                nb = cib[k] - cb + (b0 - bb) / (steps * cfg.lr)
                d = np.zeros(D); d[f] = nw - ciW[k][f]
                dW.append(d); db.append(nb - cib[k])
                ciW[k] = ciW[k].copy(); ciW[k][f] = nw; cib[k] = nb
        if alg == "scaffold":
            W = W + sum(wi - W for wi in Ws) / N; b = b + sum(bi - b for bi in bs) / N
            cW = cW + sum(dW) / N; cb = cb + sum(db) / N
        else:
            a = nk / nk.sum()
            W = sum(x * wi for x, wi in zip(a, Ws)); b = sum(x * bi for x, bi in zip(a, bs))
    return W, b, n_clip, ciW


@pytest.mark.parametrize("alg", ["fedavg", "fedprox", "scaffold"])
@pytest.mark.parametrize("vertical", [False, True])
def test_matches_reference(alg, vertical):
    X, y = toy()
    owners = [np.array([0, 3]), np.array([1, 2, 4])] if vertical else [np.arange(0, 9), np.arange(9, 37)]
    cfg = L.LRFLConfig(rounds=3, local_epochs=2, batch_size=8, lr=0.2, mu=0.5, clip=1.0)
    W, b, info = L.run_lr_fl(alg, X, y, owners, vertical, cfg, seed=4)
    rW, rb, n_clip, _ = reference(alg, X, y, owners, vertical, cfg, seed=4)
    assert np.allclose(W, rW, atol=2e-5) and np.allclose(b, rb, atol=2e-5), (np.abs(W - rW).max(), b, rb)
    assert info["clipped_steps_total"] == n_clip and 0 < n_clip < info["local_steps_total"]


def test_vertical_mask_scaffold():
    X, y = toy(1)
    owners = [np.array([0, 3]), np.array([1, 2, 4])]
    cfg = L.LRFLConfig(rounds=1, local_epochs=1, batch_size=8, lr=0.2, clip=1.0)
    # one owner alone: the coordinates it does not hold stay exactly 0 after SCAFFOLD's correction
    W, b, _ = L.run_lr_fl("scaffold", X, y, owners[:1], True, cfg, seed=0)
    assert np.all(W[[1, 2, 4]] == 0) and np.any(W[[0, 3]] != 0)
    _, _, _, ciW = reference("scaffold", X, y, owners, True, L.LRFLConfig(rounds=3, local_epochs=1, batch_size=8,
                                                                         lr=0.2, clip=1.0), 0)
    assert np.all(ciW[0][[1, 2, 4]] == 0) and np.all(ciW[1][[0, 3]] == 0)


def test_nonfinite_stops():
    X, y = toy()
    X[3, 2] = np.nan
    with pytest.raises(NonFiniteError) as e:
        L.run_lr_fl("fedavg", X, y, [np.arange(0, 20), np.arange(20, 37)], False, L.LRFLConfig(rounds=2), seed=0)
    assert e.value.info["what"] in ("logits", "loss", "gradient") and e.value.info["round"] == 1
