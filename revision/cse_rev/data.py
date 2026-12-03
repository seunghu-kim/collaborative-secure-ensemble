"""Dataset loading and THE single preprocessing function used everywhere.

Every code path (owner training, FL clients, Ideal, validation, full-test
evaluation, export of encrypted-inference queries for Go) goes through
`normalize_np` / `normalize_torch`:

    x_float = (uint8 / 255 - mean_c) / std_c      (float32, CHW, channel order R,G,B)

which is bit-for-bit the torchvision pipeline ToTensor() -> Normalize(mean, std)
of cnn/<ds>/py_pretrain/main.py (checked by `selftest_preprocessing`).

Augmentation (optional, SVHN/CIFAR-10) is applied to the uint8 image *before*
this normalisation, so augmented and clean images are normalised identically.
(The legacy AugmentedDataset un-normalised with mean=std=0.5 and re-normalised
with 0.5/0.5, so augmented copies were on a different scale than the clean
images and the test set; that path is not used here.)
"""
import os

import numpy as np

from .common import NORM, SHAPE

_TV = {"mnist": "MNIST", "fmnist": "FashionMNIST", "cifar10": "CIFAR10", "svhn": "SVHN"}


def _tv_dataset(ds, split, root, download):
    import torchvision
    cls = getattr(torchvision.datasets, _TV[ds])
    if ds == "svhn":
        return cls(os.path.join(root, "svhn"), split="train" if split == "train" else "test", download=download)
    return cls(root, train=(split == "train"), download=download)


def load_raw(ds, split, root, download=False):
    """Official split as uint8 (N, C, H, W) and int64 labels, in the official order."""
    d = _tv_dataset(ds, split, root, download)
    if ds in ("mnist", "fmnist"):
        x = d.data.numpy()[:, None, :, :]
        y = d.targets.numpy()
    elif ds == "cifar10":
        x = np.ascontiguousarray(np.transpose(d.data, (0, 3, 1, 2)))  # HWC -> CHW
        y = np.asarray(d.targets)
    else:  # svhn: torchvision stores (N, 3, 32, 32) and maps label 10 -> 0
        x = np.ascontiguousarray(d.data)
        y = np.asarray(d.labels)
    assert x.dtype == np.uint8 and x.shape[1:] == SHAPE[ds], (x.dtype, x.shape)
    return x, y.astype(np.int64)


def norm_arrays(ds):
    mean, std = NORM[ds]
    m = np.asarray(mean, np.float32).reshape(1, -1, 1, 1)
    s = np.asarray(std, np.float32).reshape(1, -1, 1, 1)
    return m, s


def normalize_np(ds, x_uint8):
    m, s = norm_arrays(ds)
    x = x_uint8.astype(np.float32) / np.float32(255.0)
    return ((x - m) / s).astype(np.float32)


def normalize_torch(ds, x_uint8, device=None):
    import torch
    m, s = norm_arrays(ds)
    m = torch.from_numpy(m).to(x_uint8.device if device is None else device)
    s = torch.from_numpy(s).to(m.device)
    x = x_uint8.to(m.device).float() / 255.0
    return (x - m) / s


def selftest_preprocessing(ds, x_uint8, n=64):
    """normalize_np and normalize_torch == torchvision ToTensor+Normalize (max abs diff)."""
    import torch
    import torchvision.transforms as T
    from PIL import Image
    mean, std = NORM[ds]
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    xs = x_uint8[:n]
    ref = []
    for img in xs:
        if img.shape[0] == 1:
            pil = Image.fromarray(img[0], mode="L")
        else:
            pil = Image.fromarray(np.transpose(img, (1, 2, 0)), mode="RGB")
        ref.append(tf(pil).numpy())
    ref = np.stack(ref)
    a = normalize_np(ds, xs)
    b = normalize_torch(ds, torch.from_numpy(xs)).numpy()
    return float(np.abs(a - ref).max()), float(np.abs(b - ref).max())


class UInt8Dataset:
    """torch Dataset over uint8 CHW images with optional uint8-domain augmentation."""

    def __init__(self, x, y, augment=None):
        import torch
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.augment is not None:
            img = self.augment(img)
        return img, self.y[i]


def make_augment(name, magnitude=4, num_ops=2):
    if name in (None, "none"):
        return None
    if name == "randaug":
        import torchvision.transforms.v2 as T2
        return T2.RandAugment(num_ops=num_ops, magnitude=magnitude)
    raise ValueError(f"unknown augmentation {name!r}")
