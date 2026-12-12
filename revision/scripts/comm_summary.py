"""Serialized communication of revrun output directories, setup vs online, by direction.

  python revision/scripts/comm_summary.py RUN_DIR [RUN_DIR ...] [--out DIR]

Bytes are the protobuf message sizes (proto.Size) the runners record: setup from segments.jsonl (owner enrolment =
encrypted model + the owner's public, relinearization and rotation keys; client key registration), online per query
from samples.jsonl (client -> CSP query, CSP -> owner decryption-share request, owner -> CSP encrypted share,
CSP -> client result). gRPC/HTTP2/TCP framing is not included. Values that are not identical across the queries /
segments of a run are reported as VARIES. Writes comm_per_run.csv and comm_by_condition.csv (dataset, n, profile,
model) to --out (default: current directory) and prints the per-condition table.
"""
import argparse
import csv
import json
import os


def one(values):
    vals = set(values)
    return vals.pop() if len(vals) == 1 else f"VARIES:{min(vals)}-{max(vals)}"


def run_record(d):
    man = json.load(open(os.path.join(d, "manifest.json")))
    seg = [json.loads(l) for l in open(os.path.join(d, "segments.jsonl"))]
    sm = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"))]
    owners = [o for s in seg for o in s["setup"]["owners"]]
    n = len(seg[0]["setup"]["owners"])
    r = {"run_dir": d, "dataset": man["dataset"], "n": n, "profile": man["ckks"]["profile"],
         "model": (man.get("app_options") or {}).get("model", ""), "queries": len(sm), "segments": len(seg),
         "setup_owner_enroll_req_bytes": one(o["enroll_req_bytes"] for o in owners),
         "setup_owner_model_ct_bytes": one(o["model_ct_bytes"] for o in owners),
         "setup_owner_key_bytes": one(o["key_bytes"] for o in owners),
         "setup_client_key_register_req_bytes": one(s["setup"]["client"]["register_req_bytes"] for s in seg),
         "client_key_mode": one(s["setup"]["client"]["key_mode"] for s in seg),
         "online_client_to_csp_req_bytes": one(x["client"]["req_bytes"] for x in sm),
         "online_csp_to_owner_req_bytes": one(o["req_bytes"] for x in sm for o in x["csp"]["owners"]),
         "online_owner_to_csp_resp_bytes": one(o["resp_bytes"] for x in sm for o in x["csp"]["owners"]),
         "online_csp_to_client_resp_bytes": one(x["client"]["resp_bytes"] for x in sm)}
    if not any(str(v).startswith("VARIES") for v in r.values()):
        r["setup_total_bytes"] = n * r["setup_owner_enroll_req_bytes"] + r["setup_client_key_register_req_bytes"]
        r["online_total_bytes_per_query"] = (r["online_client_to_csp_req_bytes"] + n * (r["online_csp_to_owner_req_bytes"]
                                             + r["online_owner_to_csp_resp_bytes"]) + r["online_csp_to_client_resp_bytes"])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    rows = [run_record(d) for d in a.runs]
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "comm_per_run.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    skip = {"run_dir", "queries", "segments"}
    cond = {}
    for r in rows:
        k = (r["dataset"], r["n"], r["profile"], r["model"])
        v = {a_: b for a_, b in r.items() if a_ not in skip}
        c = cond.setdefault(k, {"runs": 0, "values": v, "consistent": True})
        c["runs"] += 1
        c["consistent"] &= c["values"] == v
    out = [{"runs": c["runs"], "consistent_across_runs": c["consistent"], **c["values"]} for _, c in sorted(cond.items())]
    with open(os.path.join(a.out, "comm_by_condition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
    for r in out:
        st, on = r.get("setup_total_bytes"), r.get("online_total_bytes_per_query")
        print(f"{r['dataset']:8s} n={r['n']:<3d} {r['profile']:12s} {r['model'] or '-':7s} runs {r['runs']:3d} "
              f"consistent {r['consistent_across_runs']}  setup {st / 1e6 if st else float('nan'):10.1f} MB  "
              f"online {on / 1e6 if on else float('nan'):8.2f} MB/query")


if __name__ == "__main__":
    main()
