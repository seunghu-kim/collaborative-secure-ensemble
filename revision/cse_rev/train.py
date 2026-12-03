"""Local / centralized training and federated baselines with a recorded budget.

Model selection uses ONLY the validation split (held out from the official
train set): the epoch (local, Ideal) or round (FL) with the highest validation
accuracy is kept (ties -> earliest). The official test set is never touched
during training; it is evaluated once on the selected checkpoint.

Budget bookkeeping: every trainer returns the exact number of minibatch
updates per party, epochs / rounds, batch size, optimizer and lr schedule.
"""
import copy
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .data import UInt8Dataset, make_augment, normalize_torch


# ------------------------------------------------------------------ configs
@dataclass
class LocalConfig:
    optimizer: str = "sgd"          # sgd | adamw
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 5e-4
    epochs: int = 30
    batch_size: int = 128
    scheduler: str = "cosine"       # cosine (T_max = epochs, stepped per epoch) | none
    augment: str = "none"           # none | randaug
    aug_copies: int = 1             # augmented copies appended to the clean data per epoch (legacy n=2 -> 1)
    num_workers: int = 0


# Defaults reproduce the optimiser / schedule / epochs of cnn/<ds>/py_pretrain/train_utils.py.
LOCAL_DEFAULTS = {
    "mnist": LocalConfig("sgd", 1e-3, 0.9, 5e-4, 30, 128, "cosine", "none"),
    "fmnist": LocalConfig("sgd", 1e-3, 0.9, 5e-4, 50, 128, "cosine", "none"),
    "svhn": LocalConfig("adamw", 2e-3, 0.0, 1e-2, 100, 128, "cosine", "randaug"),
    "cifar10": LocalConfig("adamw", 1e-3, 0.0, 1e-2, 100, 128, "cosine", "randaug"),
}


@dataclass
class FLConfig:
    rounds: int = 30
    local_epochs: int = 1           # true passes over the client's data per round (used when local_steps == 0)
    local_steps: int = 0            # K > 0: every participating owner takes exactly K minibatch steps per round
                                    # (cycling through its data); 0: `local_epochs` passes, so steps differ per owner
    batch_size: int = 32
    lr: float = 0.015               # client lr (legacy FedGen-based baseline value for SGD)
    optimizer: str = "sgd"          # sgd | adamw (client state reset every round; SCAFFOLD requires sgd)
    clip: float = 0.0               # max L2 norm of the client gradient (0 = no clipping)
    momentum: float = 0.0
    weight_decay: float = 0.0
    lr_decay: float = 1.0           # client lr multiplied by this every round
    participation: float = 1.0      # fraction of owners per round (1.0 = all, legacy)
    mu: float = 0.01                # FedProx proximal coefficient: + mu/2 ||w - w_global||^2
    server_lr: float = 1.0          # SCAFFOLD global step size
    augment: str = "none"
    aug_copies: int = 1
    num_workers: int = 0


# ------------------------------------------------------------------ batching
class Batches:
    """Minibatches of (normalised float32 image, label) on `device`.

    Without augmentation the uint8 data lives on the device and is permuted per
    epoch; with augmentation a DataLoader applies RandAugment to uint8 images
    (clean copy + `aug_copies` augmented copies per epoch). Normalisation is
    always data.normalize_torch, i.e. the same as validation/test.
    """

    def __init__(self, ds, x_u8, y, batch_size, device, augment="none", aug_copies=1, seed=0, num_workers=0,
                 drop_last=False):
        self.ds, self.device, self.bs, self.drop_last = ds, device, batch_size, drop_last
        self.gen = torch.Generator().manual_seed(int(seed))
        self.aug = make_augment(augment)
        self.n = len(y)
        if self.aug is None:
            self.x = torch.from_numpy(x_u8).to(device)
            self.y = torch.from_numpy(y).to(device)
            self.loader = None
            self.epoch_size = self.n
        else:
            parts = [UInt8Dataset(x_u8, y, None)] + [UInt8Dataset(x_u8, y, self.aug) for _ in range(aug_copies)]
            cat = torch.utils.data.ConcatDataset(parts)
            self.loader = torch.utils.data.DataLoader(cat, batch_size=batch_size, shuffle=True, generator=self.gen,
                                                      num_workers=num_workers, drop_last=drop_last,
                                                      persistent_workers=num_workers > 0)
            self.epoch_size = len(cat)

    def steps_per_epoch(self):
        if self.drop_last:
            return self.epoch_size // self.bs
        return math.ceil(self.epoch_size / self.bs)

    def epoch(self):
        if self.loader is not None:
            for xb, yb in self.loader:
                yield normalize_torch(self.ds, xb.to(self.device)), yb.to(self.device)
            return
        perm = torch.randperm(self.n, generator=self.gen).to(self.device)
        stop = (self.n // self.bs) * self.bs if self.drop_last else self.n
        for i in range(0, stop, self.bs):
            j = perm[i:i + self.bs]
            yield normalize_torch(self.ds, self.x[j]), self.y[j]


@torch.no_grad()
def predict_logits(model, x_norm, device, bs=2000):
    model.eval()
    out = []
    for i in range(0, len(x_norm), bs):
        xb = x_norm[i:i + bs]
        xb = xb.to(device) if torch.is_tensor(xb) else torch.from_numpy(xb).to(device)
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def accuracy(logits, y):
    return float((np.asarray(logits).argmax(1) == np.asarray(y)).mean() * 100.0)


def _make_opt(params, cfg):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(cfg.optimizer)


def _finite(model):
    return all(torch.isfinite(p).all() for p in model.parameters())


# ------------------------------------------------------------------ local / centralized
def train_local(model, ds, x_u8, y, loss_fn, cfg: LocalConfig, val, device, seed, log=None):
    """Train one model; keep the epoch with best validation accuracy."""
    model = model.to(device)
    loss_fn = loss_fn.to(device)
    batches = Batches(ds, x_u8, y, cfg.batch_size, device, cfg.augment, cfg.aug_copies, seed, cfg.num_workers)
    opt = _make_opt(model.parameters(), cfg)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs) if cfg.scheduler == "cosine" else None
    xv, yv = val
    best = {"val_acc": -1.0, "epoch": -1, "state": None}
    hist, updates, t0 = [], 0, time.time()
    for ep in range(cfg.epochs):
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in batches.epoch():
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += float(loss.detach()); nb += 1; updates += 1
        if sched is not None:
            sched.step()
        lv = predict_logits(model, xv, device)
        va = accuracy(lv, yv) if np.isfinite(lv).all() else float("nan")
        hist.append({"epoch": ep + 1, "train_loss": tot / max(nb, 1), "val_acc": va, "updates": updates})
        if log:
            log(f"      ep {ep + 1:3d}/{cfg.epochs} loss {tot / max(nb, 1):.4f} val {va:.2f}")
        if np.isfinite(va) and va > best["val_acc"]:
            best = {"val_acc": va, "epoch": ep + 1, "state": copy.deepcopy(model.state_dict())}
    if best["state"] is None:  # diverged from the first epoch: keep last weights, flag it
        best = {"val_acc": float("nan"), "epoch": cfg.epochs, "state": copy.deepcopy(model.state_dict())}
    model.load_state_dict(best["state"])
    budget = {"epochs": cfg.epochs, "batch_size": cfg.batch_size, "samples_per_epoch": batches.epoch_size,
              "steps_per_epoch": batches.steps_per_epoch(), "minibatch_updates": updates,
              "optimizer": cfg.optimizer, "lr": cfg.lr, "momentum": cfg.momentum, "weight_decay": cfg.weight_decay,
              "scheduler": cfg.scheduler, "augment": cfg.augment,
              "aug_copies": cfg.aug_copies if cfg.augment != "none" else 0, "wall_s": time.time() - t0}
    return model, {"best_epoch": best["epoch"], "best_val_acc": best["val_acc"], "budget": budget, "history": hist}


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
      client i in S, K local steps   y_i <- y_i - eta_l (g_i(y_i) - c_i + c)
      c_i^+ = c_i - c + (x - y_i) / (K eta_l)
      server  x <- x + eta_g * (1/|S|) sum_{i in S} (y_i - x)       (uniform over participants)
              c <- c + (1/N) sum_{i in S} (c_i^+ - c_i)             (N = all owners)
    SCAFFOLD requires plain SGD (no momentum, no clipping) and a common K (local_steps > 0).
    The global model of the round with best finite validation accuracy is kept; if every
    round is non-finite, info["diverged"] is True.
    """
    assert alg in ("fedavg", "fedprox", "scaffold")
    if alg == "scaffold":
        if cfg.optimizer != "sgd" or cfg.momentum != 0.0 or cfg.clip > 0:
            raise ValueError("SCAFFOLD option II assumes plain SGD client steps (sgd, momentum 0, no clipping)")
        if cfg.local_steps <= 0:
            raise ValueError("SCAFFOLD needs a common number of local steps K (local_steps > 0)")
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
    steps_per_round = [[] for _ in clients]
    m_part = max(1, int(round(cfg.participation * len(clients))))
    lr = cfg.lr
    for r in range(cfg.rounds):
        sel = np.arange(len(clients)) if m_part == len(clients) else np.sort(rng.choice(len(clients), m_part, replace=False))
        g_params = _flat(gmodel)
        new_states, deltas_c, losses = [], [], []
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
                obj = loss
                if alg == "fedprox" and cfg.mu > 0:
                    prox = sum(((p - g) ** 2).sum() for p, g in zip(local.parameters(), g_params))
                    obj = loss + 0.5 * cfg.mu * prox
                obj.backward()
                if alg == "scaffold":
                    for p, ci, cg in zip(local.parameters(), c_loc[k], c_glob):
                        p.grad.add_(cg - ci)
                if cfg.clip > 0:
                    torch.nn.utils.clip_grad_norm_(local.parameters(), cfg.clip)
                opt.step()
                steps += 1; tot += float(loss.detach()); examples[k] += len(yb)
            updates[k] += steps
            steps_per_round[k].append(steps)
            losses.append(tot / max(steps, 1))
            if alg == "scaffold":
                new_ci = [ci - cg + (g - p.detach()) / (steps * lr)
                          for ci, cg, g, p in zip(c_loc[k], c_glob, g_params, local.parameters())]
                deltas_c.append([a - b for a, b in zip(new_ci, c_loc[k])])
                c_loc[k] = new_ci
            new_states.append(_flat(local))
        with torch.no_grad():
            if alg == "scaffold":
                scaffold_server_update(gmodel, g_params, new_states, c_glob, deltas_c, len(clients), cfg.server_lr)
            else:
                w = nk[sel] / nk[sel].sum()
                for j, p in enumerate(gmodel.parameters()):
                    p.copy_(sum(float(wi) * st[j] for wi, st in zip(w, new_states)))
        lr *= cfg.lr_decay
        lv = predict_logits(gmodel, xv, device)
        va = accuracy(lv, yv) if np.isfinite(lv).all() else float("nan")
        hist.append({"round": r + 1, "mean_client_train_loss": float(np.mean(losses)), "val_acc": va,
                     "updates_total": int(updates.sum())})
        if log:
            log(f"      round {r + 1:3d}/{cfg.rounds} loss {np.mean(losses):.4f} val {va:.2f}")
        if np.isfinite(va) and va > best["val_acc"]:
            best = {"val_acc": va, "round": r + 1, "state": copy.deepcopy(gmodel.state_dict())}
    diverged = best["state"] is None
    if diverged:
        best = {"val_acc": float("nan"), "round": cfg.rounds, "state": copy.deepcopy(gmodel.state_dict())}
    gmodel.load_state_dict(best["state"])
    budget = {"rounds": cfg.rounds, "local_epochs": cfg.local_epochs if cfg.local_steps <= 0 else None,
              "local_steps_K": cfg.local_steps if cfg.local_steps > 0 else None,
              "local_work": (f"K={cfg.local_steps} minibatch steps per participating owner per round" if cfg.local_steps > 0
                             else f"{cfg.local_epochs} pass(es) over the owner's data per round (steps = ceil(n_k/B))"),
              "batch_size": cfg.batch_size,
              "participating_owners_per_round": int(m_part), "n_owners": len(clients),
              "optimizer": cfg.optimizer, "client_lr": cfg.lr, "grad_clip": cfg.clip, "lr_decay_per_round": cfg.lr_decay,
              "momentum": cfg.momentum, "weight_decay": cfg.weight_decay,
              "mu": cfg.mu if alg == "fedprox" else None, "server_lr": cfg.server_lr if alg == "scaffold" else None,
              "aggregation": ("x += eta_g * mean_{i in S}(y_i - x); c += (1/N) sum_{i in S} dc_i" if alg == "scaffold"
                              else "sum_{i in S} n_i/sum_S n_j * y_i"),
              "client_loss": "CE" + (" + mu/2 ||w - w_global||^2" if alg == "fedprox" else "")
                             + (" (gradient corrected by c - c_i)" if alg == "scaffold" else ""),
              "augment": cfg.augment, "aug_copies": cfg.aug_copies if cfg.augment != "none" else 0,
              "minibatch_updates_per_owner": updates.tolist(), "minibatch_updates_total": int(updates.sum()),
              "examples_processed_per_owner": examples.tolist(), "examples_processed_total": int(examples.sum()),
              "steps_per_round_per_owner_minmax": [[int(min(s)), int(max(s))] if s else None for s in steps_per_round],
              "samples_per_owner": nk.astype(int).tolist(), "wall_s": time.time() - t0}
    return gmodel, {"best_round": best["round"], "best_val_acc": best["val_acc"], "diverged": diverged,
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
