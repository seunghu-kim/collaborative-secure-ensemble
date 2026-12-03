"""Shared, persisted data splits.

For a (dataset, seed):
  val.json                          stratified validation indices drawn from the
                                    official TRAIN set (default 10%), shared by
                                    every n / partition / method of that seed.
For a (dataset, seed, n, partition):
  n<n>_<partition>.json             owner index lists into the official train set
                                    (val removed first), per-owner class counts,
                                    sha256 of every list, generation parameters.

Indices always refer to the official torchvision train order. Every method
(Ours, Local Avg, FedAvg, FedProx, SCAFFOLD, Ideal) reads the same file;
Ideal trains on the union of the owner lists.

Partition rules (the legacy algorithms, now seeded):
  balanced  : random permutation of the pool split into n equal parts of
              floor(|pool|/n) (remainder unused, as in the legacy code).
  dir<a>    : for each class, proportions ~ Dirichlet(a * 1_n); the class's shuffled
              indices are cut at floor(p * n_c) with the last owner taking the
              remainder (legacy create_dirichlet_split). If an owner would hold fewer
              than --min-owner-samples samples the draw is repeated (attempt count
              is recorded).
"""
import os

import numpy as np

from .common import NUM_CLASSES, partition_alpha, read_json, sha256_ints, write_json, now

SPLIT_VERSION = 1


def _rng(*key):
    return np.random.default_rng([SPLIT_VERSION] + [int(k) for k in key])


_DS_ID = {"mnist": 1, "fmnist": 2, "svhn": 3, "cifar10": 4}
_PART_ID = {"balanced": 0}


def _part_id(p):
    if p in _PART_ID:
        return _PART_ID[p]
    return 1000 + int(round(partition_alpha(p) * 1000))


def split_dir(out_root, ds, seed):
    return os.path.join(out_root, "splits", ds, f"seed{seed}")


def make_val(labels, val_frac, rng):
    val = []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        val.extend(idx[: int(round(len(idx) * val_frac))].tolist())
    return np.sort(np.asarray(val, np.int64))


def get_val(out_root, ds, seed, labels, val_frac=0.1):
    path = os.path.join(split_dir(out_root, ds, seed), "val.json")
    if os.path.exists(path):
        v = read_json(path)
        if abs(v["val_frac"] - val_frac) > 1e-12 or v["n_train_official"] != len(labels):
            raise RuntimeError(f"{path} was created with val_frac={v['val_frac']} on {v['n_train_official']} samples; "
                               f"requested {val_frac} on {len(labels)}")
        idx = np.asarray(v["val_indices"], np.int64)
        assert sha256_ints(idx) == v["sha256"], f"{path}: index hash mismatch"
        return idx
    idx = make_val(labels, val_frac, _rng(_DS_ID[ds], seed, 7))
    write_json(path, {"dataset": ds, "seed": seed, "val_frac": val_frac, "n_train_official": len(labels),
                      "n_val": len(idx), "class_counts": np.bincount(labels[idx], minlength=NUM_CLASSES).tolist(),
                      "sha256": sha256_ints(idx), "created": now(), "split_version": SPLIT_VERSION,
                      "val_indices": idx.tolist()})
    return idx


def _balanced(pool, n, rng):
    perm = rng.permutation(pool)
    size = len(pool) // n
    return [np.sort(perm[i * size:(i + 1) * size]) for i in range(n)]


def _dirichlet(pool, labels, n, alpha, rng):
    parts = [[] for _ in range(n)]
    props = rng.dirichlet(np.repeat(alpha, n), size=NUM_CLASSES)
    for c in range(NUM_CLASSES):
        idx = pool[labels[pool] == c].copy()
        rng.shuffle(idx)
        sizes = (props[c] * len(idx)).astype(int)
        sizes[-1] = len(idx) - sizes[:-1].sum()
        start = 0
        for k, s in enumerate(sizes):
            parts[k].extend(idx[start:start + s].tolist())
            start += s
    return [np.sort(np.asarray(p, np.int64)) for p in parts]


def get_partition(out_root, ds, seed, n, partition, labels, val_idx, min_owner_samples=10, max_attempts=1000):
    path = os.path.join(split_dir(out_root, ds, seed), f"n{n}_{partition}.json")
    if os.path.exists(path):
        s = read_json(path)
        if s["val_sha256"] != sha256_ints(val_idx):
            raise RuntimeError(f"{path} was built on a different validation split")
        owners = [np.asarray(o["indices"], np.int64) for o in s["owners"]]
        for o, rec in zip(owners, s["owners"]):
            assert sha256_ints(o) == rec["sha256"], f"{path}: owner index hash mismatch"
        return owners, s
    pool = np.setdiff1d(np.arange(len(labels)), val_idx)
    rng = _rng(_DS_ID[ds], seed, n, _part_id(partition))
    alpha = partition_alpha(partition)
    attempts = 0
    while True:
        attempts += 1
        owners = _balanced(pool, n, rng) if alpha is None else _dirichlet(pool, labels, n, alpha, rng)
        if min(len(o) for o in owners) >= min_owner_samples or alpha is None:
            break
        if attempts >= max_attempts:
            raise RuntimeError(f"no Dirichlet draw with >= {min_owner_samples} samples per owner in {max_attempts} attempts")
    all_idx = np.concatenate(owners)
    assert len(np.unique(all_idx)) == len(all_idx) and not np.isin(all_idx, val_idx).any()
    s = {"dataset": ds, "seed": seed, "n": n, "partition": partition, "alpha": alpha,
         "min_owner_samples": min_owner_samples, "attempts": attempts, "split_version": SPLIT_VERSION,
         "val_sha256": sha256_ints(val_idx), "pool_size": int(len(pool)), "unused": int(len(pool) - len(all_idx)),
         "created": now(),
         "owners": [{"owner": k, "size": int(len(o)),
                     "class_counts": np.bincount(labels[o], minlength=NUM_CLASSES).tolist(),
                     "n_classes_present": int((np.bincount(labels[o], minlength=NUM_CLASSES) > 0).sum()),
                     "sha256": sha256_ints(o), "indices": o.tolist()} for k, o in enumerate(owners)]}
    write_json(path, s)
    return owners, s
