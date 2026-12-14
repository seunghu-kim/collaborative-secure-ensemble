"""Per-run and per-group stability summary of a final root (RECONSTRUCTED from the inline command run on
2026-12-04 22:52 KST; same logic). Input: <root>/stability_audit/units.csv written by audit/stability_audit.py.

  python stability_summary.py <final_root> [<out_dir>]
out_dir defaults to <final_root>/stability_audit (the server wrote final_runs_stability.csv and
final_stability_summary.csv there). Existing files are never overwritten: pass a fresh out_dir to re-check.
A run's class is the worst class among its units (FL global model, Ideal model, every Ours owner).
"""
import os, sys
import pandas as pd

root = sys.argv[1]
D = os.path.join(root, "stability_audit")
OUT = sys.argv[2] if len(sys.argv) > 2 else D
os.makedirs(OUT, exist_ok=True)
for f in ("final_runs_stability.csv", "final_stability_summary.csv"):
    if os.path.exists(os.path.join(OUT, f)):
        sys.exit(f"{OUT}/{f} exists; pass another out_dir")

u = pd.read_csv(f"{D}/units.csv")
u = u[u.stage != "tune"].copy()
u["method"] = u.tag.str.replace(r"_b[0-9.]+$", "", regex=True)
order = {"FAIL_START": 0, "MID_NONFINITE": 1, "SHORT": 2, "RUNNING": 3, "OK": 4}
run = u.groupby(["stage", "ds", "cond", "method", "seed"]).agg(
    cls=("cls", lambda s: min(s, key=lambda x: order[x])),
    first_bad=("first_bad", "min"), R=("R", "first"), best=("best", "first")).reset_index()
run.to_csv(f"{OUT}/final_runs_stability.csv", index=False)


def agg(g):
    bad = g[g.cls != "OK"]
    return pd.Series({
        "runs": len(g), "ok_full_budget": int((g.cls == "OK").sum()),
        "mid_nonfinite": int((g.cls == "MID_NONFINITE").sum()),
        "fail_start": int((g.cls == "FAIL_START").sum()), "short": int((g.cls == "SHORT").sum()),
        "nonfinite_detail": "; ".join(f"{r.cond} {r.seed} from r{int(r.first_bad)}/{int(r.R)} (best r{int(r.best)})"
                                      for r in bad.itertuples())})


s = run.groupby(["stage", "ds", "method"]).apply(agg).reset_index()
s.to_csv(f"{OUT}/final_stability_summary.csv", index=False)
print(s.drop(columns="nonfinite_detail").to_string(index=False))
print(s[["runs", "ok_full_budget", "mid_nonfinite", "fail_start", "short"]].sum())
