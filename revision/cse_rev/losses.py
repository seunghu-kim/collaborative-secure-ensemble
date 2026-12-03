"""Training losses: CE, CE+ER, BS, BS+ER.

Definitions (identical to cnn/<ds>/py_pretrain/loss.py; the MNIST/FMNIST
version computed BS as log(n_c e^z_c / sum_j n_j e^z_j) without logsumexp,
which is the same function but overflows for large logits):

  CE      : -log softmax(z)_y
  BS      : -log softmax(z + log n)_y,  n_c = #training samples of class c held by
            the owner; classes with n_c = 0 are set to n_c = 1 (legacy rule,
            `sample_per_class[sample_per_class == 0] = 1`), i.e. log n_c = 0.
  H(z)    : Shannon entropy of softmax(z) in nats, -sum_c p_c log(p_c + 1e-7) >= 0
            (computed on the *unadjusted* logits z, as in the legacy code).
  X + ER  : L = L_X - beta * mean_batch H(z)   (beta >= 0 rewards high entropy)

So "ER" lowers the objective for high-entropy (less confident) predictions.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOSSES = ["ce", "ce_er", "bs", "bs_er"]


def formula(name, beta):
    base = {"ce": "CE(z,y)", "bs": "CE(z + log n, y), n_c:=max(n_c,1)"}[name.split("_")[0]]
    if name.endswith("_er"):
        return f"{base} - {beta} * H(softmax(z)), H = -sum p log(p+1e-7) [nats]"
    return base


class TrainLoss(nn.Module):
    def __init__(self, name, class_counts=None, beta=0.0):
        super().__init__()
        if name not in LOSSES:
            raise ValueError(f"unknown loss {name!r}; expected one of {LOSSES}")
        self.name, self.beta = name, float(beta) if name.endswith("_er") else 0.0
        if name.startswith("bs"):
            if class_counts is None:
                raise ValueError("BS needs per-owner class counts")
            n = np.asarray(class_counts, np.float64).copy()
            n[n == 0] = 1.0
            self.register_buffer("log_prior", torch.tensor(np.log(n), dtype=torch.float32))
        else:
            self.log_prior = None

    def forward(self, z, y):
        adj = z + self.log_prior.to(z.device)[None, :] if self.log_prior is not None else z
        loss = F.cross_entropy(adj, y)
        if self.beta:
            p = F.softmax(z, dim=1)
            ent = -(p * torch.log(p + 1e-7)).sum(1).mean()
            loss = loss - self.beta * ent
        return loss

    def meta(self):
        return {"loss": self.name, "beta": self.beta, "formula": formula(self.name, self.beta),
                "bs_zero_count_rule": "n_c=0 -> 1" if self.log_prior is not None else None}
