"""Statistics shared by the NN and LR tables: mean and sample SD (ddof = 1) of unrounded values, the
"mean (SD)" display with two decimals, and win/tie/loss counts from unrounded means."""
import numpy as np


def mean_sd(v):
    v = np.asarray(v, float)
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def fmt(m, sd):
    return f"{m:.2f} ({sd:.2f})"


def wtl(a, b):
    """(wins, ties, losses) of a against b, elementwise on unrounded means (tie = exactly equal)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return int((a > b).sum()), int((a == b).sum()), int((a < b).sum())
