"""Common stabilisation rule of the FL baselines (neural networks and logistic regression).

At every local step, after the method's own gradient terms are in place (FedProx: gradient of the proximal
term; SCAFFOLD: the correction -c_i + c), the update direction g over ALL trainable coordinates of the owner's
local model is rescaled ONCE

    g <- g / max(1, ||g||_2 / C)          (C = 1.0 in the paper runs)

and the step is w <- w - eta * g (plain SGD: no momentum, no weight decay, so nothing is added after the
rescaling). Coordinates the owner does not hold (vertical logistic regression) are not part of its local model
and therefore not part of the norm. The server aggregation is never clipped.

Non-finite values are never repaired: `NonFiniteError` carries where they first appeared.
"""
import math

import torch


class NonFiniteError(RuntimeError):
    """A loss / gradient / parameter / control variate / logit became NaN or Inf."""

    def __init__(self, what, round_, owner=None, step=None, detail=None):
        self.info = {"what": what, "round": int(round_), "owner": None if owner is None else int(owner),
                     "local_step": None if step is None else int(step), "detail": detail}
        super().__init__(f"non-finite {what} at round {round_}" + (f", owner {owner}" if owner is not None else "")
                         + (f", local step {step}" if step is not None else "") + (f" ({detail})" if detail else ""))


def clip_direction_(grads, c):
    """Rescale the gradient tensors in place by 1/max(1, ||g||/c); returns (norm before, clipped?).

    The norm is computed in float64 over all tensors together. A non-finite norm is returned as is
    (the caller raises NonFiniteError) and the tensors are left untouched.
    """
    sq = torch.zeros((), dtype=torch.float64, device=grads[0].device)
    for g in grads:
        sq = sq + g.detach().double().pow(2).sum()
    norm = float(sq.sqrt())
    if not math.isfinite(norm):
        return norm, False
    if c > 0 and norm > c:
        f = c / norm   # = 1 / max(1, norm / c)
        for g in grads:
            g.mul_(f)
        return norm, True
    return norm, False


def all_finite(tensors):
    return all(bool(torch.isfinite(t).all()) for t in tensors)
