"""Per-query and setup cost table of a revrun output directory (NN3 cost pilot).

  python revision/scripts/cost_summary.py <run dir>   -> prints a table and writes cost_table.json
"""
import json
import os
import sys

import numpy as np


def main(d):
    S = [json.loads(l) for l in open(os.path.join(d, "samples.jsonl"))]
    G = [json.loads(l) for l in open(os.path.join(d, "segments.jsonl"))]
    seg = G[0]
    st = seg["setup"]
    MiB = 1 / (1 << 20)
    setup = {"setup_wall_s": st["wall_ms"] / 1000,
             "owner_keygen_ms_mean": float(np.mean([o["keygen_ms"] for o in st["owners"]])),
             "owner_model_encrypt_ms_mean": float(np.mean([o["model_encrypt_ms"] for o in st["owners"]])),
             "owner_enroll_rpc_ms_mean": float(np.mean([o["enroll_rpc_ms"] for o in st["owners"]])),
             "owner_enroll_req_MiB_each": float(np.mean([o["enroll_req_bytes"] for o in st["owners"]])) * MiB,
             "owner_model_ct_MiB_each": float(np.mean([o["model_ct_bytes"] for o in st["owners"]])) * MiB,
             "client_keygen_ms": st["client"]["keygen_ms"], "client_register_rpc_ms": st["client"]["register_rpc_ms"],
             "client_key_MiB": st["client"]["key_bytes"] * MiB, "hardware": seg["hardware"]}
    q = []
    for s in S:
        c, p = s["client"], s["csp"]
        conv2 = [l["wall_ms"] for l in p.get("layers") or [] if l.get("name") == "conv2"]
        q.append({"index": s["index"], "end_to_end_s": c["total_ms"] / 1000,
                  "client_encode_encrypt_ms": c["encode_encrypt_ms"], "client_decrypt_ms": c["decrypt_ms"],
                  "csp_handler_s": p["handler_ms"] / 1000,
                  "model_load_per_owner_ms": list((p["model_load_per_owner_ms"] or {}).values()),
                  "eval_per_owner_ms": list(p["inference_per_owner_ms"].values()),
                  "inference_total_s": p["inference_total_ms"] / 1000,
                  "conv2_ms_per_owner": conv2,
                  "owner_stage_wall_ms": p["owner_stage_wall_ms"],
                  "owner_handler_ms": [o["owner_side"].get("handler_ms") for o in p["owners"]],
                  "aggregate_ms": p["aggregate_ms"],
                  "bytes_MiB": {"client_to_csp": c["req_bytes"] * MiB, "csp_to_client": c["resp_bytes"] * MiB,
                                "csp_to_owners_total": sum(o["req_bytes"] for o in p["owners"]) * MiB,
                                "owners_to_csp_total": sum(o["resp_bytes"] for o in p["owners"]) * MiB},
                  "peak_rss_MiB": s["process_peak_rss_mb"], "pred_he": s["pred_he"], "label": s["label"]})
    out = {"run_dir": d, "n_queries": len(q), "setup": setup, "queries": q}
    json.dump(out, open(os.path.join(d, "cost_table.json"), "w"), indent=1)
    print(json.dumps(setup, indent=1))
    for r in q:
        print(f"idx {r['index']}: e2e {r['end_to_end_s']:.1f}s handler {r['csp_handler_s']:.1f}s "
              f"eval/owner mean {np.mean(r['eval_per_owner_ms']):.0f}ms [{min(r['eval_per_owner_ms']):.0f},{max(r['eval_per_owner_ms']):.0f}] "
              f"load/owner mean {np.mean(r['model_load_per_owner_ms']):.0f}ms conv2/owner mean "
              f"{np.mean(r['conv2_ms_per_owner']) if r['conv2_ms_per_owner'] else float('nan'):.0f}ms "
              f"owner stage {r['owner_stage_wall_ms']:.0f}ms bytes {r['bytes_MiB']} rss {r['peak_rss_MiB']:.0f}MiB")


if __name__ == "__main__":
    main(sys.argv[1])
