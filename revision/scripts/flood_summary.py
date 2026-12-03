"""Summarise a floodpilot run (cnn/mnist/go_inference/cmd/floodpilot).

  python revision/scripts/flood_summary.py <run dir>

Writes <run dir>/summary.csv (one row per execution) and summary.json (per key set and overall:
max / median of the pre-flooding coefficient norms, flooding-part norms, logit errors, argmax).
Observed maxima are sample statistics of these executions, not bounds.
"""
import json
import os
import sys

import numpy as np
import pandas as pd


def main(d):
    recs = [json.loads(l) for l in open(os.path.join(d, "records.jsonl"))]
    meta = json.load(open(os.path.join(d, "meta.json")))
    rows = []
    for r in recs:
        rows.append({"keyset": r["keyset"], "index": r["index"], "label": r["label"], "q_in_keyset": r["query_number_under_this_keyset"],
                     "level": r["eval_level"], "scale_log2": r["eval_scale_log2"], "logQ_l": r["log2_Q_level"],
                     "e_eval_linf_log2": r["a_e_eval_coeff"]["linf_log2"], "e_eval_l2_log2": r["a_e_eval_coeff"]["l2_log2"],
                     "e_eval_sub_linf_log2": r["a_e_eval_coeff"]["sublattice_linf_log2"],
                     "e_eval_sub_l2_log2": r["a_e_eval_coeff"]["sublattice_l2_log2"],
                     "e_eval_decoded_max_all_slots": r["a_e_eval_decoded_max_abs_all_slots"],
                     "flood_linf_log2": r["b_flooding_part_coeff_sum_phi_plus_eps"]["linf_log2"],
                     "flood_l2_log2": r["b_flooding_part_coeff_sum_phi_plus_eps"]["l2_log2"],
                     "client_err_linf_log2": r["b_client_phase_minus_ref_coeff"]["linf_log2"],
                     "logit_max_err": r["b_logit_max_abs_err"], "logit_rmse": r["b_logit_rmse"],
                     "argmax_agree": r["argmax_agree"], "plain_top2_margin": r["plain_top2_margin"],
                     "ystar_max_all_slots": r.get("ystar_max_abs_all_slots"), "ystar_max_scores": r.get("ystar_max_abs_scores"),
                     "input_min": r.get("input_min"), "input_max": r.get("input_max"),
                     "replay_vs_forward": r["replay_slots0_9_vs_float64_forward_max_abs"], "query_ms": r["query_ms"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(d, "summary.csv"), index=False)

    def agg(g):
        return {"executions": int(len(g)), "inputs": int(g["index"].nunique()),
                "e_eval_linf_log2_max": float(g["e_eval_linf_log2"].max()),
                "e_eval_linf_log2_median": float(g["e_eval_linf_log2"].median()),
                "e_eval_l2_log2_max": float(g["e_eval_l2_log2"].max()),
                "e_eval_l2_log2_median": float(g["e_eval_l2_log2"].median()),
                "e_eval_sub_linf_log2_max": float(g["e_eval_sub_linf_log2"].max()),
                "e_eval_decoded_max_all_slots": float(g["e_eval_decoded_max_all_slots"].max()),
                "flood_linf_log2_max": float(g["flood_linf_log2"].max()),
                "flood_l2_log2_median": float(g["flood_l2_log2"].median()),
                "logit_max_err_max": float(g["logit_max_err"].max()),
                "logit_rmse_median": float(g["logit_rmse"].median()),
                "argmax_agree": f"{int(g['argmax_agree'].sum())}/{len(g)}",
                "plain_top2_margin_min": float(g["plain_top2_margin"].min()),
                "ystar_max_all_slots": float(g["ystar_max_all_slots"].max()) if g["ystar_max_all_slots"].notna().any() else None,
                "ystar_max_scores": float(g["ystar_max_scores"].max()) if g["ystar_max_scores"].notna().any() else None,
                "replay_vs_forward_max": float(g["replay_vs_forward"].max())}
    out = {"run_dir": d, "profile": meta["profile"], "flooding": meta["flooding"], "params": meta["params"],
           "ckpt_dir": meta["ckpt_dir"], "ckpt_sha256": meta["ckpt_sha256"], "queries": meta["queries"],
           "queries_sha256": meta["queries_sha256"], "weight_ranges": meta.get("weight_ranges_min_max_over_owners"),
           "note": "observed sample statistics over the listed executions; not bounds",
           "overall": agg(df), "per_keyset": {int(k): agg(g) for k, g in df.groupby("keyset")}}
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)
    print(json.dumps({"overall": out["overall"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
