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


def cfg_dict(cfg):
    return asdict(cfg)
