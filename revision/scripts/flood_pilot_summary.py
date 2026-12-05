"""Per-query summary of a floodpilot --mode layers run (eval records only).

  python revision/scripts/flood_pilot_summary.py <run dir>   -> <run dir>/eval_pairs.csv + printed summary

One row per (key set, input): pre-flooding log2 ||e_eval||_2 (phase - Encode256(y*) at the eval ciphertext's own
level and scale), plaintext ensemble top-1/top-2 logit gap, post-protocol max logit error, plaintext/HE argmax,
output scale along the decryption path and, when recorded, statistics of the flooding part the client received
(phase(aggregated; client key) - phase(eval; all keys)). Observations, not bounds.
"""
import csv
import json
import math
import os
import sys


def main(d):
    rows = []
    for line in open(os.path.join(d, "layers.jsonl")):
        r = json.loads(line)
        if r["stage"] != "eval":
            continue
        x = r["extra"]
        row = {
            "index": r["index"], "keyset": r["keyset"],
            "log2_e_eval_l2": round(r["e_coeff"]["l2_log2"], 4),
            "log2_e_eval_linf": round(r["e_coeff"]["linf_log2"], 3),
            "eval_level": r["level"], "eval_log2_scale": f"{r['scale_log2']:.12f}",
            "client_level": int(x["client_received_level"]), "client_log2_scale": f"{x['client_received_log2_scale']:.12f}",
            "plain_gap_top1_top2": round(x.get("plain_top1_minus_top2", float("nan")), 4),
            "post_logit_maxerr": x["final_logit_max_abs_err_after_protocol"],
            "plain_argmax": int(x.get("plain_argmax", -1)), "he_argmax": int(x.get("he_argmax", -1)),
            "argmax_agree": int(x["argmax_agree"]),
        }
        for k in ("flood_sigma_per_owner_log2", "flood_part_l2_log2", "flood_part_var_over_n_owners_sigma2",
                  "flood_part_mean_over_sigma_total", "flood_part_frac_abs_gt_sigma_total",
                  "flood_part_frac_abs_gt_3sigma_total"):
            if k in x:
                row[k] = x[k]
        rows.append(row)
    out = os.path.join(d, "eval_pairs.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    e = [r["log2_e_eval_l2"] for r in rows]
    worst = max(rows, key=lambda r: r["log2_e_eval_l2"])
    print(f"runs {len(rows)}; log2||e_eval||_2 min/max = {min(e):.3f}/{max(e):.3f} "
          f"(max at index {worst['index']}, key set {worst['keyset']}); B_obs = 2^{max(e):.3f}; "
          f"B_design (next power of two) = 2^{math.ceil(max(e))}")
    gaps = {}
    for r in rows:
        gaps[r["index"]] = r["plain_gap_top1_top2"]
    print("plaintext top1-top2 gap per input:", gaps)
    print("post-protocol max logit error: max", max(r["post_logit_maxerr"] for r in rows),
          "; argmax agree", sum(r["argmax_agree"] for r in rows), "/", len(rows))
    print("eval/client scale:", sorted({(r["eval_level"], r["eval_log2_scale"], r["client_level"], r["client_log2_scale"]) for r in rows}))
    if "flood_part_var_over_n_owners_sigma2" in rows[0]:
        for r in rows:
            print(f"  idx {r['index']} ks {r['keyset']}: sigma/owner 2^{r['flood_sigma_per_owner_log2']:.4f} "
                  f"var/(n sigma^2) {r['flood_part_var_over_n_owners_sigma2']:.5f} mean/sigma_tot {r['flood_part_mean_over_sigma_total']:+.5f} "
                  f"P(>s) {r['flood_part_frac_abs_gt_sigma_total']:.4f} P(>3s) {r['flood_part_frac_abs_gt_3sigma_total']:.5f}")
    print("written", out)


if __name__ == "__main__":
    main(sys.argv[1])
