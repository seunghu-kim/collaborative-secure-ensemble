"""Constants of the neural-network experiments, plus the shared path/provenance helpers of cse_common
(re-exported so that `from . import common as C` gives one namespace inside this package)."""
from cse_common.common import (DEFAULT_DATA_ROOT, DEFAULT_OUT_ROOT, REPO, _json_default, add_path_args,  # noqa: F401
                               git_info, host_info, now, read_json, rel, resolve_device, seed_everything,
                               sha256_bytes, sha256_file, sha256_ints, write_json)

DATASETS = ["mnist", "fmnist", "svhn", "cifar10"]
MODEL_OF = {"mnist": "NN1", "fmnist": "NN2", "svhn": "NN3", "cifar10": "NN3"}
NUM_CLASSES = 10
SHAPE = {"mnist": (1, 28, 28), "fmnist": (1, 28, 28), "svhn": (3, 32, 32), "cifar10": (3, 32, 32)}

# Identical to transforms.Normalize(mean, std) in cnn/<ds>/py_pretrain/main.py,
# i.e. the preprocessing of the deployed checkpoints and of <ds>_test.csv.
NORM = {
    "mnist": ((0.1307,), (0.3081,)),
    "fmnist": ((0.2860,), (0.3530,)),
    "svhn": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
}

PARTITIONS = ["balanced", "dir0.5", "dir0.1"]
NS = [2, 5, 10]
# directory name used by the legacy checkpoints in cnn/<ds>/go_inference/data/n<k>/
LEGACY_PARTITION_DIR = {"balanced": "balanced", "dir0.5": "dirichlet0.5", "dir0.1": "dirichlet0.1"}


def partition_alpha(p):
    if p == "balanced":
        return None
    if p.startswith("dir"):
        return float(p[3:])
    raise ValueError(f"unknown partition {p!r} (expected balanced or dir<alpha>)")
