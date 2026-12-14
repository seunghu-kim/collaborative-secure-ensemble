"""Path/device configuration and provenance helpers shared by every experiment package
(cnn/cse_nn, baseline/cse_fl, logistic_regression/cse_lr).

Every path is configurable so that splits/checkpoints produced on a training
server can be read unchanged on another machine:

  data root   : --data-root  or $CSE_DATA_ROOT  (default <repo>/data)
  output root : --out-root   or $CSE_OUT_ROOT   (default <repo>/outputs)
  device      : --device auto|cpu|cuda|cuda:N|mps  (auto: cuda > mps > cpu)

All files written below the output root store paths *relative* to the output
root, never absolute paths, so the whole tree can be copied between machines.
"""
import datetime
import hashlib
import json
import os
import platform
import subprocess

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_DATA_ROOT = os.path.join(REPO, "data")
DEFAULT_OUT_ROOT = os.path.join(REPO, "outputs")

def add_path_args(ap):
    ap.add_argument("--data-root", default=os.environ.get("CSE_DATA_ROOT", DEFAULT_DATA_ROOT))
    ap.add_argument("--out-root", default=os.environ.get("CSE_OUT_ROOT", DEFAULT_OUT_ROOT))
    ap.add_argument("--device", default=os.environ.get("CSE_DEVICE", "auto"))
    ap.add_argument("--download", action="store_true", help="download missing datasets with torchvision")


def resolve_device(name):
    import torch
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_ints(a):
    return sha256_bytes(np.asarray(a, dtype="<i8").tobytes())


def git_info():
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=REPO, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    commit = run("git", "rev-parse", "HEAD")
    dirty = run("git", "status", "--porcelain", "--untracked-files=no")
    branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
    subs = {}
    for line in (run("git", "submodule", "status") or "").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:  # "<sha> <path> (<describe>)", prefix '+' = checkout differs from the recorded SHA
            flag = line[0] if line[0] in "+-U" else ""
            subs[parts[1]] = {"sha": parts[0].lstrip("+-U"), "matches_recorded": flag == ""}
    return {"commit": commit, "branch": branch, "dirty": bool(dirty) if dirty is not None else None,
            "submodules": subs}


def host_info():
    import numpy
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
            "numpy": numpy.__version__, "cpu_count": os.cpu_count()}
    try:
        import torch
        import torchvision
    except ImportError:  # torch-free environments (e.g. logistic regression only)
        return info
    info |= {"torch": torch.__version__, "torchvision": torchvision.__version__, "cuda": torch.version.cuda,
             "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None}
    if torch.cuda.is_available():
        info["cuda_device"] = torch.cuda.get_device_name(0)
    return info


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def read_json(path):
    with open(path) as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def rel(path, root):
    return os.path.relpath(path, root)


def seed_everything(seed):
    import random
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
