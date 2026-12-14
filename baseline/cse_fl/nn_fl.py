"""Federated baselines for the neural-network experiments: FedAvg, FedProx, SCAFFOLD.

Local/centralized training, batching and
evaluation helpers stay in cnn/cse_nn/train.py and are imported from there.
"""
import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cnn.cse_nn.train import Batches, accuracy, predict_logits

from .clip import NonFiniteError, all_finite, clip_direction_


# Table A.1 of the paper (fixed, not re-tuned): client lr per method, FedProx mu, rounds.
TABLE_A1 = {
    "mnist": {"fedavg": {"lr": 0.01}, "fedprox": {"lr": 0.01, "mu": 0.1}, "scaffold": {"lr": 0.01}, "rounds": 30},
    "fmnist": {"fedavg": {"lr": 0.01}, "fedprox": {"lr": 0.01, "mu": 0.1}, "scaffold": {"lr": 0.003}, "rounds": 50},
    "svhn": {"fedavg": {"lr": 0.0003}, "fedprox": {"lr": 0.0003, "mu": 0.001}, "scaffold": {"lr": 0.0003},
             "rounds": 100},
    "cifar10": {"fedavg": {"lr": 0.0003}, "fedprox": {"lr": 0.0003, "mu": 0.001}, "scaffold": {"lr": 0.0003},
                "rounds": 100},
}


@dataclass
class FLConfig:
    rounds: int = 30
    local_epochs: int = 1           # true passes over the client's data per round (used when local_steps == 0)
    local_steps: int = 0            # K > 0: every participating owner takes exactly K minibatch steps per round
                                    # (cycling through its data); 0: `local_epochs` passes, so steps differ per owner
    batch_size: int = 32
    lr: float = 0.015               # client lr (legacy FedGen-based baseline value for SGD)
    optimizer: str = "sgd"          # sgd | adamw (client state reset every round; SCAFFOLD/clipping require sgd)
    clip: float = 0.0               # C of the common clipping rule (clip.py); 0 = off (paper runs: 1.0)
    momentum: float = 0.0
    weight_decay: float = 0.0
    lr_decay: float = 1.0           # client lr multiplied by this every round
    participation: float = 1.0      # fraction of owners per round (1.0 = all, legacy)
    mu: float = 0.01                # FedProx proximal coefficient: + mu/2 ||w - w_global||^2
    server_lr: float = 1.0          # SCAFFOLD global step size
    augment: str = "none"
    aug_copies: int = 1
    num_workers: int = 0


# ------------------------------------------------------------------ federated
def _flat(model):
    return [p.detach().clone() for p in model.parameters()]


def auto_local_steps(clients, batch_size, copies=1):
    """Common K = mean over owners of ceil(copies * n_k / B) (rounded): the aggregate number of
    examples processed per round is ~ that of one local epoch per owner (copies = 1 + augmented
    copies per epoch when RandAugment is on, as in Batches.epoch_size)."""
    return max(1, int(round(float(np.mean([math.ceil(copies * len(c[1]) / batch_size) for c in clients])))))


def _client_steps(batches, local_epochs, local_steps):
    """Yield minibatches: K steps (cycling over epochs) if local_steps > 0 else `local_epochs` passes."""
    if local_steps > 0:
        done = 0
        while done < local_steps:
            for b in batches.epoch():
                yield b
                done += 1
                if done >= local_steps:
                    return
        return
    for _ in range(local_epochs):
        yield from batches.epoch()


def run_fl(alg, make_model, ds, clients, cfg: FLConfig, val, device, seed, log=None):
    """FedAvg / FedProx / SCAFFOLD with all-or-fraction participation.

    clients: list of (x_u8, y).
    FedAvg / FedProx (McMahan et al. 2017): new global = sum_{i in S} (n_i / sum_{j in S} n_j) * y_i.
    SCAFFOLD (Karimireddy et al. 2020, Algorithm 1, option II control variates):
      client i in S, K_i local steps  y_i <- y_i - eta_l * clip(g_i(y_i) - c_i + c)
      c_i^+ = c_i - c + (x - y_i) / (K_i eta_l)     K_i = steps owner i actually took this round,
                                                    x - y_i = its actual local model change
      server  x <- x + eta_g * (1/|S|) sum_{i in S} (y_i - x)       (uniform over participants)
              c <- c + (1/N) sum_{i in S} (c_i^+ - c_i)             (N = all owners)
    Local work: a common K (local_steps > 0) or `local_epochs` passes (K_i = ceil(n_i'/B) per pass).
    cfg.clip > 0 applies the common rule of baseline/cse_fl/clip.py to the full update direction of every
    local step (after the proximal term / SCAFFOLD correction); clipped and total step counts are recorded.
    Clipping and SCAFFOLD both need plain SGD (momentum 0, weight decay 0).
    Any non-finite loss, gradient, parameter, control variate or validation logit raises NonFiniteError
    (no fallback to an earlier round). Otherwise the global model of the round with the best validation
    accuracy is kept (ties -> earliest).
    """
    assert alg in ("fedavg", "fedprox", "scaffold")
    if (alg == "scaffold" or cfg.clip > 0) and (cfg.optimizer != "sgd" or cfg.momentum != 0.0
                                                 or cfg.weight_decay != 0.0):
        raise ValueError("SCAFFOLD option II and the clipping rule need plain SGD client steps "
                         "(sgd, momentum 0, weight decay 0)")
    torch.manual_seed(seed)
    gmodel = make_model().to(device)
    nk = np.array([len(c[1]) for c in clients], np.float64)
    rng = np.random.default_rng(seed)
    loaders = [Batches(ds, x, y, cfg.batch_size, device, cfg.augment, cfg.aug_copies, seed * 1000 + k, cfg.num_workers)
               for k, (x, y) in enumerate(clients)]
    if alg == "scaffold":
        c_glob = [torch.zeros_like(p) for p in gmodel.parameters()]
        c_loc = [[torch.zeros_like(p) for p in gmodel.parameters()] for _ in clients]
    xv, yv = val
    best = {"val_acc": -1.0, "round": -1, "state": None}
    hist, t0 = [], time.time()
    updates = np.zeros(len(clients), np.int64)
    examples = np.zeros(len(clients), np.int64)
    clipped = np.zeros(len(clients), np.int64)
    norm_max = 0.0
    steps_per_round = [[] for _ in clients]
    m_part = max(1, int(round(cfg.participation * len(clients))))
    lr = cfg.lr
    for r in range(cfg.rounds):
        rnd = r + 1
        sel = np.arange(len(clients)) if m_part == len(clients) else np.sort(rng.choice(len(clients), m_part, replace=False))
        g_params = _flat(gmodel)
        new_states, deltas_c, losses = [], [], []
        r_steps = r_clipped = 0
        for k in sel:
            local = copy.deepcopy(gmodel)
            local.train()
            if cfg.optimizer == "adamw":
                opt = torch.optim.AdamW(local.parameters(), lr=lr, weight_decay=cfg.weight_decay)
            else:
                opt = torch.optim.SGD(local.parameters(), lr=lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
            steps, tot = 0, 0.0
            for xb, yb in _client_steps(loaders[k], cfg.local_epochs, cfg.local_steps):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(local(xb), yb)
                lval = float(loss.detach())
                if not math.isfinite(lval):
                    raise NonFiniteError("loss", rnd, k, steps + 1, f"{lval}")
                obj = loss
                if alg == "fedprox" and cfg.mu > 0:
                    prox = sum(((p - g) ** 2).sum() for p, g in zip(local.parameters(), g_params))
                    obj = loss + 0.5 * cfg.mu * prox
                obj.backward()
                if alg == "scaffold":
                    for p, ci, cg in zip(local.parameters(), c_loc[k], c_glob):
                        p.grad.add_(cg - ci)
                norm, was_clipped = clip_direction_([p.grad for p in local.parameters()], cfg.clip)
                if not math.isfinite(norm):
                    raise NonFiniteError("gradient", rnd, k, steps + 1, f"update-direction norm {norm}")
                norm_max = max(norm_max, norm)
                clipped[k] += was_clipped; r_clipped += was_clipped
                opt.step()
                steps += 1; tot += lval; examples[k] += len(yb)
            if not all_finite(local.parameters()):
                raise NonFiniteError("parameter", rnd, k, steps, "local model after the round's local steps")
            updates[k] += steps
            r_steps += steps
            steps_per_round[k].append(steps)
            losses.append(tot / max(steps, 1))
            if alg == "scaffold":
                new_ci = [ci - cg + (g - p.detach()) / (steps * lr)
                          for ci, cg, g, p in zip(c_loc[k], c_glob, g_params, local.parameters())]
                if not all_finite(new_ci):
                    raise NonFiniteError("control variate", rnd, k, steps, "c_i^+")
                deltas_c.append([a - b for a, b in zip(new_ci, c_loc[k])])
                c_loc[k] = new_ci
            new_states.append(_flat(local))
        with torch.no_grad():
            if alg == "scaffold":
                scaffold_server_update(gmodel, g_params, new_states, c_glob, deltas_c, len(clients), cfg.server_lr)
                if not all_finite(c_glob):
                    raise NonFiniteError("control variate", rnd, None, None, "global c")
            else:
                w = nk[sel] / nk[sel].sum()
                for j, p in enumerate(gmodel.parameters()):
                    p.copy_(sum(float(wi) * st[j] for wi, st in zip(w, new_states)))
        if not all_finite(gmodel.parameters()):
            raise NonFiniteError("parameter", rnd, None, None, "global model after aggregation")
        lr *= cfg.lr_decay
        lv = predict_logits(gmodel, xv, device)
        if not np.isfinite(lv).all():
            raise NonFiniteError("logits", rnd, None, None, "validation logits of the global model")
        va = accuracy(lv, yv)
        hist.append({"round": rnd, "mean_client_train_loss": float(np.mean(losses)), "val_acc": va,
                     "updates_total": int(updates.sum()), "local_steps": r_steps, "clipped_steps": r_clipped})
        if log:
            log(f"      round {rnd:3d}/{cfg.rounds} loss {np.mean(losses):.4f} val {va:.2f} clipped {r_clipped}/{r_steps}")
        if va > best["val_acc"]:
            best = {"val_acc": va, "round": rnd, "state": copy.deepcopy(gmodel.state_dict())}
    gmodel.load_state_dict(best["state"])
    budget = {"rounds": cfg.rounds, "local_epochs": cfg.local_epochs if cfg.local_steps <= 0 else None,
              "local_steps_K": cfg.local_steps if cfg.local_steps > 0 else None,
              "local_work": (f"K={cfg.local_steps} minibatch steps per participating owner per round" if cfg.local_steps > 0
                             else f"{cfg.local_epochs} pass(es) over the owner's data per round (K_i = steps per pass)"),
              "batch_size": cfg.batch_size,
              "participating_owners_per_round": int(m_part), "n_owners": len(clients),
              "optimizer": cfg.optimizer, "client_lr": cfg.lr, "lr_decay_per_round": cfg.lr_decay,
              "momentum": cfg.momentum, "weight_decay": cfg.weight_decay,
              "clip_rule": (f"g <- g / max(1, ||g||_2 / {cfg.clip:g}) on the full local update direction (after the "
                            f"proximal term / SCAFFOLD correction), every local step; server aggregation not clipped"
                            if cfg.clip > 0 else "none"),
              "grad_clip": cfg.clip, "clipped_steps_per_owner": clipped.tolist(),
              "clipped_steps_total": int(clipped.sum()), "local_steps_total": int(updates.sum()),
              "update_direction_norm_max": norm_max,
              "mu": cfg.mu if alg == "fedprox" else None, "server_lr": cfg.server_lr if alg == "scaffold" else None,
              "aggregation": ("x += eta_g * mean_{i in S}(y_i - x); c += (1/N) sum_{i in S} dc_i; "
                              "dc_i from c_i^+ = c_i - c + (x - y_i)/(K_i eta_l), K_i = actual local steps"
                              if alg == "scaffold" else "sum_{i in S} n_i/sum_S n_j * y_i"),
              "client_loss": "CE" + (" + mu/2 ||w - w_global||^2" if alg == "fedprox" else "")
                             + (" (gradient corrected by c - c_i)" if alg == "scaffold" else ""),
              "augment": cfg.augment, "aug_copies": cfg.aug_copies if cfg.augment != "none" else 0,
              "minibatch_updates_per_owner": updates.tolist(), "minibatch_updates_total": int(updates.sum()),
              "examples_processed_per_owner": examples.tolist(), "examples_processed_total": int(examples.sum()),
              "steps_per_round_per_owner_minmax": [[int(min(s)), int(max(s))] if s else None for s in steps_per_round],
              "samples_per_owner": nk.astype(int).tolist(), "wall_s": time.time() - t0}
    return gmodel, {"best_round": best["round"], "best_val_acc": best["val_acc"], "diverged": False,
                    "budget": budget, "history": hist}


@torch.no_grad()
def scaffold_server_update(gmodel, g_params, new_states, c_glob, deltas_c, n_total, server_lr):
    """SCAFFOLD Algorithm 1 server step (in place): uniform mean of participant model deltas,
    control variate += (1/N) * sum of participant control deltas."""
    m = len(new_states)
    for j, p in enumerate(gmodel.parameters()):
        dx = sum(st[j] - g_params[j] for st in new_states) / m
        p.copy_(g_params[j] + server_lr * dx)
    for j in range(len(c_glob)):
        c_glob[j] = c_glob[j] + sum(d[j] for d in deltas_c) / n_total
    return c_glob



def cfg_dict(cfg):
    return asdict(cfg)
