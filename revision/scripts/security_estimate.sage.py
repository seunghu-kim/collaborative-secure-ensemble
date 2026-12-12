"""Lattice security estimate of the CIFAR-10 profiles with the lattice-estimator (https://github.com/malb/lattice-estimator).

  go run ./cnn/cifar10/go_inference/cmd/profileinfo N16-D80 N16-R24A > params.json      (from the repo root)
  sage -python revision/scripts/security_estimate.sage.py params.json OUT.json [--estimator DIR] [--jobs 4]

RLWE as LWE with n = N = 2^16 and modulus q = QP, the exact integer product of the Q and P primes (key-switching keys
live modulo QP, the largest modulus), m = N samples. Secret: snu-mghe GenSecretKey = ternary with P(0) = 1/2,
P(+1) = P(-1) = 1/4, modelled as fixed-weight sparse ternary with N/4 (+1) and N/4 (-1); the uniform ternary secret
(HE-standard table assumption) is estimated for reference. Error: discrete Gaussian, sigma = 3.2. Reports log2 of the
rop of LWE.estimate.rough and of LWE.estimate (all attacks except arora-gb and bkw) per profile and secret model.
log2(q) is computed in 256-bit floating point (a float64 conversion of the 1669-bit q overflows).
"""
import argparse
import json
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("params")
ap.add_argument("out")
ap.add_argument("--estimator", default=None, help="lattice-estimator checkout (default: importable 'estimator')")
ap.add_argument("--jobs", type=int, default=4)
a = ap.parse_args()
if a.estimator:
    sys.path.insert(0, a.estimator)
from sage.all import ZZ, RealField, log  # noqa: E402
from estimator import LWE, ND  # noqa: E402

R = RealField(256)
P = json.load(open(a.params))
res = {}
for name, p in P.items():
    N = 2 ** p["logN"]
    q = ZZ(p["QP_decimal"])  # exact integer QP
    for sname, Xs in [("ternary_P0_half", ND.SparseTernary(N // 4, N // 4, N)), ("uniform_ternary", ND.Uniform(-1, 1))]:
        prm = LWE.Parameters(n=N, q=q, Xs=Xs, Xe=ND.DiscreteGaussian(p["sigma"]), m=N, tag=f"{name}/{sname}")
        t0 = time.time()
        r = {"log2_q": float(R(q).log(2)), "q_bits": int(q.nbits()),
             "rough": {k: float(log(v["rop"], 2)) for k, v in LWE.estimate.rough(prm).items()}}
        try:
            full = LWE.estimate(prm, deny_list=("arora-gb", "bkw"), jobs=a.jobs)
            r["full"] = {k: float(log(v["rop"], 2)) for k, v in full.items()}
            r["min_log2_rop"] = min(r["full"].values())
        except Exception as e:  # keep the rough estimate
            r["full_error"] = repr(e)
        r["seconds"] = time.time() - t0
        res[f"{name}/{sname}"] = r
        print(name, sname, r, flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
