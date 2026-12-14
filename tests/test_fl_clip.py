"""Common clipping rule, SCAFFOLD with per-owner K_i, and the non-finite stop of the NN FL baselines.

  python -m pytest -q tests/test_fl_clip.py      (from the repository root)

1. clip_direction_: g <- g / max(1, ||g||_2 / C) over all tensors together, once.
2. run_fl(FedAvg / FedProx / SCAFFOLD, clip=C) equals an independent loop that builds the full update direction
   (CE gradient + FedProx proximal gradient, or + SCAFFOLD's -c_i + c), clips it once and steps w -= lr * g;
   with a common K and with one local epoch per owner (SCAFFOLD then divides by the owner's own K_i).
   Clipped / total step counts match the reference.
3. A NaN loss / an Inf validation logit stops the run with NonFiniteError (round, owner, step recorded).
"""
import copy
import math
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # repository root
from baseline.cse_fl.clip import NonFiniteError, clip_direction_  # noqa: E402
from baseline.cse_fl.nn_fl import FLConfig, _client_steps, run_fl  # noqa: E402
from cnn.cse_nn.train import Batches  # noqa: E402

from test_scaffold import _data, _increasing_val, tiny  # noqa: E402


def test_clip_direction_numbers():
    a, b = torch.tensor([3.0, 0.0]), torch.tensor([[4.0]])
    n, c = clip_direction_([a, b], 1.0)
    assert n == 5.0 and c
    assert torch.allclose(a, torch.tensor([0.6, 0.0])) and torch.allclose(b, torch.tensor([[0.8]]))
    a = torch.tensor([0.3, 0.4])
    n, c = clip_direction_([a], 1.0)
    assert abs(n - 0.5) < 1e-6 and not c and torch.allclose(a, torch.tensor([0.3, 0.4]))
    a = torch.tensor([float("nan")])
    n, c = clip_direction_([a], 1.0)
    assert math.isnan(n) and not c


def reference(alg, clients, cfg, seed, ds="mnist"):
    """Independent loop: full direction -> clip once -> w -= lr * g; FedAvg/FedProx n_k-weighted, SCAFFOLD option II."""
    torch.manual_seed(seed)
    x = tiny()
    N = len(clients)
    nk = np.array([len(c[1]) for c in clients], float)
    loaders = [Batches(ds, xx, yy, cfg.batch_size, "cpu", seed=seed * 1000 + k) for k, (xx, yy) in enumerate(clients)]
    c = [torch.zeros_like(p) for p in x.parameters()]
    ci = [[torch.zeros_like(p) for p in x.parameters()] for _ in range(N)]
    steps_seen, n_clipped = [], 0
    for _ in range(cfg.rounds):
        xs = [p.detach().clone() for p in x.parameters()]
        ys, dcs = [], []
        for i in range(N):
            y = copy.deepcopy(x)
            k = 0
            for xb, yb in _client_steps(loaders[i], cfg.local_epochs, cfg.local_steps):
                y.zero_grad()
                loss = F.cross_entropy(y(xb), yb)
                if alg == "fedprox":
                    loss = loss + 0.5 * cfg.mu * sum(((p - q) ** 2).sum() for p, q in zip(y.parameters(), xs))
                loss.backward()
                g = [p.grad.detach().clone() for p in y.parameters()]
                if alg == "scaffold":
                    g = [gg - a + b for gg, a, b in zip(g, ci[i], c)]
                norm = math.sqrt(sum(float((gg.double() ** 2).sum()) for gg in g))
                f = 1.0 / max(1.0, norm / cfg.clip)
                n_clipped += norm > cfg.clip
                with torch.no_grad():
                    for p, gg in zip(y.parameters(), g):
                        p -= cfg.lr * (gg * f)
                k += 1
            steps_seen.append(k)
            ys.append([p.detach().clone() for p in y.parameters()])
            if alg == "scaffold":
                new = [a - b + (x0 - p) / (k * cfg.lr) for a, b, x0, p in zip(ci[i], c, xs, ys[-1])]
                dcs.append([u - v for u, v in zip(new, ci[i])])
                ci[i] = new
        with torch.no_grad():
            for j, p in enumerate(x.parameters()):
                if alg == "scaffold":
                    p.copy_(xs[j] + sum(yy[j] - xs[j] for yy in ys) / N)
                else:
                    p.copy_(sum(w * yy[j] for w, yy in zip(nk / nk.sum(), ys)))
        if alg == "scaffold":
            c = [c[j] + sum(d[j] for d in dcs) / N for j in range(len(c))]
    return x, steps_seen, n_clipped


@pytest.mark.parametrize("alg", ["fedavg", "fedprox", "scaffold"])
@pytest.mark.parametrize("mode", ["K", "epoch"])
def test_run_fl_clip_matches_reference(alg, mode):
    clients = _data([7, 40, 13])
    cfg = FLConfig(rounds=2, batch_size=8, lr=0.5, clip=1.0, mu=0.3,
                   local_steps=4 if mode == "K" else 0, local_epochs=1)
    val = (torch.zeros(4, 1, 28, 28), np.zeros(4, np.int64))
    ref, steps, n_clip = reference(alg, clients, cfg, seed=5)
    restore = _increasing_val()
    try:
        got, info = run_fl(alg, tiny, "mnist", clients, cfg, val, "cpu", seed=5)
    finally:
        restore()
    for p, q in zip(got.parameters(), ref.parameters()):
        assert torch.allclose(p, q, atol=1e-5), (p - q).abs().max()
    b = info["budget"]
    assert b["local_steps_total"] == sum(steps)
    assert b["clipped_steps_total"] == n_clip and 0 < n_clip  # the rule was exercised
    if mode == "epoch":  # K_i = ceil(n_i / B): 1, 5, 2 steps
        assert steps == [1, 5, 2] * 2


def test_clip_rejects_momentum():
    clients = _data([8, 8])
    val = (torch.zeros(2, 1, 28, 28), np.zeros(2, np.int64))
    with pytest.raises(ValueError):
        run_fl("fedavg", tiny, "mnist", clients, FLConfig(rounds=1, clip=1.0, momentum=0.9, local_steps=1), val, "cpu", 0)


class NaNAfter(nn.Module):
    """Linear model; the forward pass returns NaN logits in training mode."""

    def __init__(self):
        super().__init__()
        self.f = tiny()

    def forward(self, x):
        z = self.f(x)
        return z * float("nan") if self.training else z


class InfEval(NaNAfter):
    def forward(self, x):
        z = self.f(x)
        return z if self.training else z * float("inf")


def test_nonfinite_loss_stops():
    clients = _data([8, 8])
    val = (torch.zeros(2, 1, 28, 28), np.zeros(2, np.int64))
    with pytest.raises(NonFiniteError) as e:
        run_fl("fedavg", NaNAfter, "mnist", clients, FLConfig(rounds=2, clip=1.0, local_steps=2), val, "cpu", 0)
    assert e.value.info == {"what": "loss", "round": 1, "owner": 0, "local_step": 1, "detail": "nan"}


def test_nonfinite_logits_stop():
    clients = _data([8, 8])
    val = (torch.ones(2, 1, 28, 28), np.zeros(2, np.int64))
    with pytest.raises(NonFiniteError) as e:
        run_fl("scaffold", InfEval, "mnist", clients, FLConfig(rounds=2, clip=1.0, local_steps=2), val, "cpu", 0)
    assert e.value.info["what"] == "logits" and e.value.info["round"] == 1
