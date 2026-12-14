"""Read-only stability audit of the formal outputs.
Classifies every training unit (FL global model / Ideal model / each Ours owner) by its per-round/epoch history:
  OK            every recorded round/epoch has finite val accuracy and finite train loss
  MID_NONFINITE finite at first, non-finite from round/epoch `first_bad` on (best checkpoint kept from earlier)
  FAIL_START    no finite validation round at all (meta diverged / status failed)
  NO_HISTORY    history not stored (non-selected FL tuning candidate): only best_val/best_round/diverged known;
                 best_round==R => last round finite => inferred OK (non-finite is absorbing); best_round<R => undecidable
  RUNNING       no meta.json yet
Writes CSVs into  $CSE_OUT_ROOT/stability_audit/  (new files only)."""
import csv, glob, json, math, os, sys
OUT = os.environ["CSE_OUT_ROOT"]; DST = os.path.join(OUT, "stability_audit"); os.makedirs(DST, exist_ok=True)

def fin(x):
    try: return math.isfinite(float(x))
    except Exception: return False

def classify(hpath, R, kcol):
    if not os.path.exists(hpath): return "NO_HISTORY", None, 0
    rows = list(csv.DictReader(open(hpath)))
    loss = "mean_client_train_loss" if "mean_client_train_loss" in rows[0] else "train_loss"
    bad = [int(r[kcol]) for r in rows if not (fin(r["val_acc"]) and fin(r[loss]))]
    if not bad: return ("OK" if len(rows) >= R else "SHORT"), None, len(rows)
    if len(bad) == len(rows): return "FAIL_START", bad[0], len(rows)
    return "MID_NONFINITE", bad[0], len(rows)

units, cands = [], []
def stage_of(path, meta):
    if "/tuning/" in path: return "tune"
    t = meta.get("tag", os.path.basename(path)) if meta else os.path.basename(path)
    if "__" in t: return "aux"
    if t.startswith("ours_") and not t.startswith("ours_bs_er"): return "ablation"
    return "main"

for d in sorted(glob.glob(f"{OUT}/runs/*/*/seed*/*") + glob.glob(f"{OUT}/tuning/runs/*/*/seed*/*")):
    if not os.path.isdir(d): continue
    p = d.split("/"); ds, cond, seed, tag = p[-4], p[-3], p[-2], p[-1]
    mp = os.path.join(d, "meta.json"); meta = json.load(open(mp)) if os.path.exists(mp) else None
    st = stage_of(d, meta); base = dict(stage=st, ds=ds, cond=cond, seed=seed, tag=tag)
    if meta is None:
        units.append(base | dict(unit="-", cls="RUNNING")); continue
    if tag == "ideal":
        R = meta["local_config"]["epochs"]
        c, fb, nr = classify(os.path.join(d, "history.csv"), R, "epoch")
        units.append(base | dict(unit="global", cls=c, first_bad=fb, R=R, rows=nr, best=meta.get("best_epoch"),
                                 best_val=meta.get("best_val_acc"), run_status=meta["status"]))
    elif tag.startswith("ours"):
        R = meta["local_config"]["epochs"]
        for k, o in enumerate(meta["owners"]):
            c, fb, nr = classify(os.path.join(d, f"history_owner{k}.csv"), R, "epoch")
            units.append(base | dict(unit=f"owner{k}", cls=c, first_bad=fb, R=R, rows=nr,
                                     best=o.get("best_epoch"), best_val=o.get("best_val_acc"),
                                     beta=meta["loss"].get("beta"), run_status=meta["status"]))
    else:
        tun = meta.get("tuning", {}); grid = tun.get("grid", [])
        R = (meta.get("fl_config") or {}).get("rounds") or meta.get("budget", {}).get("rounds")
        if meta["status"] == "failed":
            units.append(base | dict(unit="global", cls="FAIL_START", run_status="failed",
                                     lr=grid[0]["lr"] if grid else None, mu=grid[0]["mu"] if grid else None))
        else:
            c, fb, nr = classify(os.path.join(d, "history.csv"), R, "round")
            units.append(base | dict(unit="global", cls=c, first_bad=fb, R=R, rows=nr, best=meta["best_round"],
                                     best_val=meta["best_val_acc"], lr=meta["fl_config"]["lr"], mu=meta["fl_config"]["mu"],
                                     run_status="complete"))
        if st == "tune":
            sel = tun.get("selected") or {}
            Rg = R or 0
            for g in grid:
                is_sel = sel and g["lr"] == sel.get("lr") and g["mu"] == sel.get("mu")
                if g["diverged"]: c = "FAIL_START"
                elif is_sel: c = units[-1]["cls"]
                elif Rg and g["best_round"] == Rg: c = "OK_inferred(best=last)"
                else: c = "NO_HISTORY(best<R)"
                cands.append(dict(ds=ds, method=tag, lr=g["lr"], mu=g["mu"], best_val=g["best_val_acc"],
                                  best_round=g["best_round"], R=Rg, diverged=g["diverged"], selected=bool(is_sel),
                                  cls=c, first_bad=units[-1].get("first_bad") if is_sel else None))
def dump(name, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys: keys.append(k)
    with open(os.path.join(DST, name), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
dump("units.csv", units); dump("fl_tuning_candidates.csv", cands)
print("wrote", DST, len(units), "units", len(cands), "FL candidates")
