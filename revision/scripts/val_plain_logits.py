"""Plaintext (float64 numpy) ensemble logits of validation rows, and comparison with a revrun run directory.

  python -m scripts.val_plain_logits  (run from revision/)  or
  python revision/scripts/val_plain_logits.py <dataset> <queries.csv> <go ckpt dir> <n> <index>[,<index>...] [<run dir>]

Uses cse_rev.models.numpy_forward_fn (the same forward as `he_queries compare`; NN1/NN2/NN3, and NN3Res when the
checkpoints carry "res_params") on the x columns of the validation CSV; ensemble = sum of the owners' raw logits.
With a run dir, compares with its samples.jsonl (max |logit error|, RMSE, argmax, output level / log2 scale, and the
label and input SHA-256 against the queries sidecar) and exits with status 1 on a label/input mismatch or a
non-finite HE logit.
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cse_rev.models import numpy_forward_fn  # noqa: E402


def main(ds, qpath, ckpt, n, idxs, run_dir=None):
    n, want = int(n), [int(v) for v in idxs.split(",")]
    rows = {}
    with open(qpath) as f:
        r = csv.reader(f)
        hdr = next(r)
        xs = [i for i, h in enumerate(hdr) if h.startswith("x")]
        for row in r:
            if int(row[0]) in want:
                rows[int(row[0])] = (int(row[1]), np.array([float(row[i]) for i in xs]))
    side = json.load(open(os.path.splitext(qpath)[0] + ".json"))
    shape = side["shape_chw"]
    side_sha = dict(zip(side.get("indices", []), side.get("input_sha256", [])))
    fns = [numpy_forward_fn(ds, os.path.join(ckpt, f"model_params{i}.json")) for i in range(1, n + 1)]
    he = {}
    if run_dir:
        for line in open(os.path.join(run_dir, "samples.jsonl")):
            rec = json.loads(line)
            he[rec["index"]] = rec
    out, bad = [], []
    for i in want:
        label, x = rows[i]
        z = sum(f(x.reshape(1, *shape))[0] for f in fns)
        s = np.sort(z)
        o = {"index": i, "label": label, "plain_argmax": int(z.argmax()), "plain_margin": float(s[-1] - s[-2]),
             "plain_logits": [float(v) for v in z]}
        if i in he:
            h = np.array(he[i]["logits_he"][:10])
            e = np.abs(h - z)
            o.update({"he_argmax": int(h.argmax()), "argmax_agree": int(h.argmax() == z.argmax()),
                      "max_abs_err": float(e.max()), "rmse": float(np.sqrt((e ** 2).mean())),
                      "end_to_end_ms": he[i].get("runner_wall_ms"), "peak_rss_mb": he[i].get("process_peak_rss_mb"),
                      "out_level": (he[i].get("client") or {}).get("out_level"),
                      "out_log2_scale": (he[i].get("client") or {}).get("out_log2_scale"),
                      "label_ok": he[i].get("label") == label,
                      "input_sha_ok": side_sha.get(i, he[i].get("input_sha256")) == he[i].get("input_sha256")})
            if not (np.isfinite(h).all() and o["label_ok"] and o["input_sha_ok"]):
                bad.append(i)
        out.append(o)
        print(json.dumps({k: v for k, v in o.items() if k != "plain_logits"}))
    if run_dir:
        with open(os.path.join(run_dir, "val_plain_comparison.json"), "w") as f:
            json.dump(out, f, indent=1)
        if bad:
            sys.exit(f"label/input mismatch or non-finite HE logits at indices {bad}")


if __name__ == "__main__":
    main(*sys.argv[1:])
