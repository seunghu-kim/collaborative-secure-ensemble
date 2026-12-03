"""HE-friendly models (square activation) and the Go checkpoint JSON format.

Architectures are those of cnn/<ds>/py_pretrain/models.py:
  NN1 (MNIST)       : fc 784->64, x^2, fc 64->10
  NN2 (FMNIST)      : conv 1->4 (k2,s2), x^2, fc 784->64, x^2, fc 64->10
  NN3 (SVHN, CIFAR) : conv 3->64 (k2,s2), x^2, conv 64->128 (k2,s2), x^2, fc 8192->64, x^2, fc 64->10

`to_go_json` writes exactly the JSON layout read by cnn/<ds>/go_inference
(model_params<i>.json), so new checkpoints run unchanged on the Go runner.
`numpy_logits` is a float64 reference forward pass on that JSON, used as the
plaintext reference for the encrypted-inference comparison.
"""
import json

import numpy as np
import torch
import torch.nn as nn

from .common import MODEL_OF


class Square(nn.Module):
    def forward(self, x):
        return x * x


class NN1(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 10)
        self.sq = Square()

    def forward(self, x):
        return self.fc2(self.sq(self.fc1(x.reshape(len(x), -1))))


class NN2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 4, kernel_size=2, stride=2)
        self.fc1 = nn.Linear(784, 64)
        self.fc2 = nn.Linear(64, 10)
        self.sq = Square()

    def forward(self, x):
        h = self.sq(self.conv(x).reshape(len(x), -1))
        return self.fc2(self.sq(self.fc1(h)))


class NN3(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 64, 2, 2), Square(), nn.Conv2d(64, 128, 2, 2), Square())
        self.classifier = nn.Sequential(nn.Linear(128 * 8 * 8, 64), Square(), nn.Linear(64, 10))

    def forward(self, x):
        return self.classifier(self.features(x).reshape(len(x), -1))


def make_model(ds):
    return {"NN1": NN1, "NN2": NN2, "NN3": NN3}[MODEL_OF[ds]]()


def _l(t):
    return t.detach().cpu().double().numpy().tolist()


def to_go_json(model, ds):
    kind = MODEL_OF[ds]
    if kind == "NN1":
        return {"fc1.weight": _l(model.fc1.weight), "fc1.bias": _l(model.fc1.bias),
                "fc2.weight": _l(model.fc2.weight), "fc2.bias": _l(model.fc2.bias)}
    if kind == "NN2":
        k = model.conv.weight.detach().cpu().double().reshape(4, 4).numpy().tolist()  # w[i,0] row-major
        return {"conv_params": {"kernels": k, "bias": _l(model.conv.bias)},
                "fc1.weight": _l(model.fc1.weight), "fc1.bias": _l(model.fc1.bias),
                "fc2.weight": _l(model.fc2.weight), "fc2.bias": _l(model.fc2.bias)}
    f, c = model.features, model.classifier
    return {"conv_params": {"conv1": {"weight": _l(f[0].weight), "bias": _l(f[0].bias)},
                            "conv2": {"weight": _l(f[2].weight), "bias": _l(f[2].bias)}},
            "classifier_params": {"fc1": {"weight": _l(c[0].weight), "bias": _l(c[0].bias)},
                                  "fc2": {"weight": _l(c[2].weight), "bias": _l(c[2].bias)}}}


def save_go_json(model, ds, path):
    with open(path, "w") as f:
        json.dump(to_go_json(model, ds), f)


def from_go_json(ds, path):
    p = json.load(open(path))
    m = make_model(ds)
    T = lambda v: torch.tensor(v, dtype=torch.float32)
    kind = MODEL_OF[ds]
    if kind == "NN1":
        sd = {"fc1.weight": T(p["fc1.weight"]), "fc1.bias": T(p["fc1.bias"]),
              "fc2.weight": T(p["fc2.weight"]), "fc2.bias": T(p["fc2.bias"])}
    elif kind == "NN2":
        sd = {"conv.weight": T(p["conv_params"]["kernels"]).reshape(4, 1, 2, 2), "conv.bias": T(p["conv_params"]["bias"]),
              "fc1.weight": T(p["fc1.weight"]), "fc1.bias": T(p["fc1.bias"]),
              "fc2.weight": T(p["fc2.weight"]), "fc2.bias": T(p["fc2.bias"])}
    else:
        c, cl = p["conv_params"], p["classifier_params"]
        sd = {"features.0.weight": T(c["conv1"]["weight"]), "features.0.bias": T(c["conv1"]["bias"]),
              "features.2.weight": T(c["conv2"]["weight"]), "features.2.bias": T(c["conv2"]["bias"]),
              "classifier.0.weight": T(cl["fc1"]["weight"]), "classifier.0.bias": T(cl["fc1"]["bias"]),
              "classifier.2.weight": T(cl["fc2"]["weight"]), "classifier.2.bias": T(cl["fc2"]["bias"])}
    m.load_state_dict(sd)
    return m


# ------------------------------------------------------------------ float64 numpy reference
def _conv2x2s2(x, w, b):
    n, c, h, wd = x.shape
    xr = x.reshape(n, c, h // 2, 2, wd // 2, 2)
    return np.einsum("nchiwj,ocij->nohw", xr, w, optimize=True) + b[None, :, None, None]


def numpy_forward_fn(ds, path):
    p = json.load(open(path))
    A = lambda v: np.asarray(v, np.float64)
    kind = MODEL_OF[ds]
    if kind == "NN1":
        W1, b1, W2, b2 = A(p["fc1.weight"]), A(p["fc1.bias"]), A(p["fc2.weight"]), A(p["fc2.bias"])

        def f(x):
            h = x.reshape(len(x), -1) @ W1.T + b1
            return (h * h) @ W2.T + b2
    elif kind == "NN2":
        k = A(p["conv_params"]["kernels"]).reshape(4, 1, 2, 2)
        kb = A(p["conv_params"]["bias"])
        W1, b1, W2, b2 = A(p["fc1.weight"]), A(p["fc1.bias"]), A(p["fc2.weight"]), A(p["fc2.bias"])

        def f(x):
            h = _conv2x2s2(x, k, kb).reshape(len(x), -1)
            h = (h * h) @ W1.T + b1
            return (h * h) @ W2.T + b2
    else:
        c, cl = p["conv_params"], p["classifier_params"]
        w1, bb1, w2, bb2 = A(c["conv1"]["weight"]), A(c["conv1"]["bias"]), A(c["conv2"]["weight"]), A(c["conv2"]["bias"])
        F1, fb1, F2, fb2 = A(cl["fc1"]["weight"]), A(cl["fc1"]["bias"]), A(cl["fc2"]["weight"]), A(cl["fc2"]["bias"])

        def f(x):
            h = _conv2x2s2(x, w1, bb1); h = h * h
            h = _conv2x2s2(h, w2, bb2); h = h * h
            h = h.reshape(len(x), -1) @ F1.T + fb1
            return (h * h) @ F2.T + fb2
    return f


def numpy_logits(ds, path, x, bs=1000):
    f = numpy_forward_fn(ds, path)
    x = np.asarray(x, np.float64)
    return np.concatenate([f(x[i:i + bs]) for i in range(0, len(x), bs)])
