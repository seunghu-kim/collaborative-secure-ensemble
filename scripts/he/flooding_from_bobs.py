"""Flooding parameters from pre-flooding diagnostics (B_obs), as used for the HE profiles (cnn/he_profiles.json).

  python scripts/he/flooding_from_bobs.py [--floor B] DIAG [DIAG ...]

DIAG: an nn3diag output directory or summary.json (mode E: eval_e_l2_log2 = log2 of the coefficient l2 error of the
final owner sum before flooding, measured against Encode256 of the ideal output at the exact public output scale),
or a floodpilot layers.jsonl (stage "eval": extra.exactref_e_l2_log2, the same quantity). The rule uses the
unrounded observations:

  b = max(floor, ceil(log2 max B_obs) + 1),   sigma^2 = q * 2^(2*kappa + 2*b) = 200 * 2^(80 + 2b)  (q = 200, kappa = 40)

--floor is the profile's starting candidate exponent (0 = none). B_obs is an empirical design value; a finite sample
does not prove the 40-bit guarantee. Prints the observations, max, b and the exact decimal sigma^2.
"""
import argparse
import json
import math
import os

Q, KAPPA = 200, 40


def observations(path):
    if os.path.isdir(path):
        path = os.path.join(path, "summary.json")
    if path.endswith(".jsonl"):
        out = []
        for line in open(path):
            d = json.loads(line)
            if d.get("stage") == "eval":
                out.append((f"{path}:{d.get('index')}:keyset{d.get('keyset')}", d["extra"]["exactref_e_l2_log2"]))
        return out
    s = json.load(open(path))
    if s.get("mode") != "E":
        raise SystemExit(f"{path}: not an exact-scale (mode E) diagnostic")
    return [(f"{path}:{s['index']}", s["eval_e_l2_log2"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diags", nargs="+")
    ap.add_argument("--floor", type=int, default=0, help="starting candidate exponent of the profile (0 = none)")
    a = ap.parse_args()
    obs = [o for p in a.diags for o in observations(p)]
    for name, v in obs:
        print(f"{v:10.6f}  {name}")
    m = max(v for _, v in obs)
    b = max(a.floor, math.ceil(m) + 1)
    sigma2 = Q * 2 ** (2 * KAPPA + 2 * b)
    print(json.dumps({"n_observations": len(obs), "max_log2_B_obs": m, "floor": a.floor, "b_exp": b, "q": Q,
                      "kappa": KAPPA, "sigma2": str(sigma2), "flooding": f"exact-sigma2:{sigma2}"}, indent=1))


if __name__ == "__main__":
    main()
