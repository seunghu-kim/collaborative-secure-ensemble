"""SCAFFOLD (Karimireddy et al., ICML 2020, Algorithm 1, option II) checks.

  python -m pytest -q tests/test_scaffold.py      (from the repository root)

1. server step on hand-made numbers: owners with different sample counts, 3 of N=5 participate
   x <- x + eta_g * (1/|S|) sum_{i in S} (y_i - x)        (uniform, NOT sample-weighted)
   c <- c + (1/N) sum_{i in S} (c_i^+ - c_i)
2. run_fl('scaffold') equals an independent re-implementation of Algorithm 1 (unequal owner
   sizes, participation 0.6, common K, 3 rounds), and every owner takes exactly K steps.
3. FedAvg keeps the n_k-weighted average.
"""
import copy
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repository root
from baseline.cse_fl.nn_fl import FLConfig, _client_steps, run_fl, scaffold_server_update  # noqa: E402
from cnn.cse_nn.train import Batches  # noqa: E402


def tiny():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))


def test_server_step_numbers():
    m = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        m.weight.fill_(1.0)
    g = [p.detach().clone() for p in m.parameters()]
    # participants with sample counts 10, 1000, 90 (ignored by SCAFFOLD's server step)
    ys = [[torch.tensor([[2.0]])], [torch.tensor([[4.0]])], [torch.tensor([[0.0]])]]
    c = [torch.tensor([[0.5]])]
    dc = [[torch.tensor([[1.0]])], [torch.tensor([[2.0]])], [torch.tensor([[-0.5]])]]
    c = scaffold_server_update(m, g, ys, c, dc, n_total=5, server_lr=1.0)
    # deltas 1, 3, -1 -> mean 1 -> x = 2 ; sample-weighted would be 1 + (10*1+1000*3+90*-1)/1100 = 3.65
    assert abs(m.weight.item() - 2.0) < 1e-7
    assert abs(c[0].item() - (0.5 + 2.5 / 5)) < 1e-7
    with torch.no_grad():
        m.weight.fill_(1.0)
    scaffold_server_update(m, g, ys, [torch.tensor([[0.0]])], dc, n_total=5, server_lr=0.5)
    assert abs(m.weight.item() - 1.5) < 1e-7


def _data(sizes, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for s in sizes:
        x = rng.integers(0, 256, size=(s, 1, 28, 28), dtype=np.uint8)
        y = rng.integers(0, 10, size=s).astype(np.int64)
        out.append((x, y))
    return out


def reference_scaffold(clients, cfg, seed, ds="mnist"):
    """Independent loop following Algorithm 1 literally (no shared update code)."""
    torch.manual_seed(seed)
    x = tiny()
    N = len(clients)
    rng = np.random.default_rng(seed)
    loaders = [Batches(ds, xx, yy, cfg.batch_size, "cpu", seed=seed * 1000 + k) for k, (xx, yy) in enumerate(clients)]
    c = [torch.zeros_like(p) for p in x.parameters()]
    ci = [[torch.zeros_like(p) for p in x.parameters()] for _ in range(N)]
    m = max(1, int(round(cfg.participation * N)))
    steps_seen = []
    for _ in range(cfg.rounds):
        S = np.arange(N) if m == N else np.sort(rng.choice(N, m, replace=False))
        xs = [p.detach().clone() for p in x.parameters()]
        dy, dcs = [], []
        for i in S:
            y = copy.deepcopy(x)
            k = 0
            for xb, yb in _client_steps(loaders[i], 1, cfg.local_steps):
                y.zero_grad()
                F.cross_entropy(y(xb), yb).backward()
                with torch.no_grad():
                    for p, a, b in zip(y.parameters(), ci[i], c):
                        p -= cfg.lr * (p.grad - a + b)
                k += 1
            steps_seen.append(k)
            new = [a - b + (x0 - p.detach()) / (cfg.local_steps * cfg.lr)
                   for a, b, x0, p in zip(ci[i], c, xs, y.parameters())]
            dy.append([p.detach() - x0 for p, x0 in zip(y.parameters(), xs)])
            dcs.append([u - v for u, v in zip(new, ci[i])])
            ci[i] = new
        with torch.no_grad():
            for j, p in enumerate(x.parameters()):
                p.copy_(xs[j] + cfg.server_lr * sum(d[j] for d in dy) / len(S))
        c = [c[j] + sum(d[j] for d in dcs) / N for j in range(len(c))]
    return x, steps_seen


def _increasing_val(monkeypatch=None):
    """Make every round's validation accuracy higher than the last, so run_fl keeps the final round."""
    import baseline.cse_fl.nn_fl as T
    cnt = {"i": 0}

    def acc(_logits, _y):
        cnt["i"] += 1
        return float(cnt["i"])
    orig = T.accuracy
    T.accuracy = acc
    return lambda: setattr(T, "accuracy", orig)


def test_run_fl_matches_reference():
    clients = _data([7, 40, 13, 90, 25])
    cfg = FLConfig(rounds=3, batch_size=8, lr=0.05, local_steps=6, participation=0.6, momentum=0.0)
    val = (torch.zeros(4, 1, 28, 28), np.zeros(4, np.int64))
    ref, steps = reference_scaffold(clients, cfg, seed=11)
    restore = _increasing_val()
    try:
        got, info = run_fl("scaffold", tiny, "mnist", clients, cfg, val, "cpu", seed=11)
    finally:
        restore()
    assert info["best_round"] == 3
    for p, q in zip(got.parameters(), ref.parameters()):
        assert torch.allclose(p, q, atol=1e-6), (p - q).abs().max()
    assert set(steps) == {6} and len(steps) == 3 * 3
    assert all(mm == [6, 6] for mm in info["budget"]["steps_per_round_per_owner_minmax"] if mm)
    # a sample-weighted server step would give a different model
    assert info["budget"]["aggregation"].startswith("x += eta_g * mean")


def test_fedavg_sample_weighted():
    clients = _data([5, 50])
    cfg = FLConfig(rounds=1, batch_size=5, lr=0.1, local_steps=1)
    val = (torch.zeros(2, 1, 28, 28), np.zeros(2, np.int64))
    got, _ = run_fl("fedavg", tiny, "mnist", clients, cfg, val, "cpu", seed=3)
    # replicate: each owner one step from the same init, then 5/55 and 50/55 weights
    torch.manual_seed(3)
    x0 = tiny()
    outs = []
    for k, (xx, yy) in enumerate(clients):
        b = Batches("mnist", xx, yy, 5, "cpu", seed=3 * 1000 + k)
        y = copy.deepcopy(x0)
        opt = torch.optim.SGD(y.parameters(), lr=0.1)
        xb, yb = next(iter(b.epoch()))
        opt.zero_grad(); F.cross_entropy(y(xb), yb).backward(); opt.step()
        outs.append([p.detach() for p in y.parameters()])
    for j, p in enumerate(got.parameters()):
        assert torch.allclose(p, (5 * outs[0][j] + 50 * outs[1][j]) / 55, atol=1e-6)


if __name__ == "__main__":
    test_server_step_numbers()
    test_run_fl_matches_reference()
    test_fedavg_sample_weighted()
    print("all SCAFFOLD/FedAvg checks passed")
