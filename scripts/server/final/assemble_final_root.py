"""Assemble the final output root from the original root and the stability-driver outputs (decision (b), 2026-12-04).

RECONSTRUCTED: on the server this was done with inline shell/python commands (2026-12-04 22:50-22:55 KST).
This file gathers exactly those steps. Its --check mode reproduced the stored final root read-only;
--apply has not been run in this form.

Steps (same order as on the server):
  1. splits/ of the final root must be identical to the original root (the driver copied them on start).
  2. copy list = every run dir under <old>/runs whose method is NOT a superseded group (SUPERSEDED below).
     The final root already holds the new runs of the changed groups (written by stab.py).
  3. copy those runs (cp -a, real copies) and <old>/tuning -> <final>/tuning.
  4. tuning/<ds>/selected.json: keep the original as selected.original.json; write the final values
     (changed FL groups taken from <stab>/tuning_roots/<ds>_<method>/tuning/<ds>/selected.json) plus a
     `stability_rule` block (original sha256, per-group original/final values, tuning-root file + sha256).
  5. copy the driver records into <final>/stability_selection/ (state, events, decided/, tuning_roots
     selected.json, r1/r2 json+csv without go/ and splits/, all driver logs -> check_logs/).
Then run the official stages in the final root (see post_and_pack.sh): main/ablation/aux reuse every run
(fingerprint + code hash), post, audit, pack.

Inputs (environment, no defaults):
  CSE_OLD_ROOT   original output root
  CSE_STAB_ROOT  stability-driver root (stab/stab.py)
  CSE_FINAL_ROOT final output root (default $CSE_STAB_ROOT/cse_outputs)
Usage:  python assemble_final_root.py --check     read-only: verifies an existing final root against these rules
        python assemble_final_root.py --apply     builds it; refuses to overwrite anything that exists
"""
import argparse, filecmp, hashlib, json, os, shutil, sys

DSS = ["mnist", "fmnist", "svhn", "cifar10"]
# groups whose ORIGINAL-root main runs are not used (changed by R1/R2, or held and never started there)
SUPERSEDED = {"mnist": {"scaffold"}, "svhn": {"fedprox", "scaffold"}, "cifar10": {"fedavg", "fedprox", "scaffold"}}


def need(k):
    v = os.environ.get(k)
    if not v:
        sys.exit(f"environment variable {k} is required")
    return v


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def tree_diff(a, b):
    out = []
    for root, dirs, files in os.walk(a):
        rel = os.path.relpath(root, a)
        for f in files:
            pa, pb = os.path.join(root, f), os.path.join(b, rel, f)
            if not os.path.exists(pb) or not filecmp.cmp(pa, pb, shallow=False):
                out.append(os.path.join(rel, f))
    for root, dirs, files in os.walk(b):
        rel = os.path.relpath(root, b)
        out += [os.path.join(rel, f) for f in files if not os.path.exists(os.path.join(a, rel, f))]
    return out


def copy_list(old):
    R = os.path.join(old, "runs")
    copy, skip = [], []
    for ds in sorted(os.listdir(R)):
        for cond in sorted(os.listdir(f"{R}/{ds}")):
            for sd in sorted(os.listdir(f"{R}/{ds}/{cond}")):
                for e in sorted(os.listdir(f"{R}/{ds}/{cond}/{sd}")):
                    rel = f"{ds}/{cond}/{sd}/{e}"
                    (skip if e.split("__")[0] in SUPERSEDED.get(ds, ()) else copy).append(rel)
    return copy, skip


def final_selected(orig_path, ds, tr):
    """Returns the exact text written on the server for tuning/<ds>/selected.json."""
    orig = json.load(open(orig_path))
    fin = json.loads(json.dumps(orig))
    recs = []
    for g in sorted(os.listdir(tr)):
        if not g.startswith(ds + "_"):
            continue
        alg = g[len(ds) + 1:]
        gp = f"{tr}/{g}/tuning/{ds}/selected.json"
        s = json.load(open(gp))
        fin["fl"][alg] = s["fl"][alg]
        recs.append({"group": alg, "original": orig["fl"][alg], "final": s["fl"][alg],
                     "main_runs_tuning_file": gp, "main_runs_tuning_file_sha256": sha(gp),
                     "stability_selection": s.get("stability_selection")})
    fin["stability_rule"] = {
        "decision": "(b) R1/R2, 2026-12-04", "original_file": "selected.original.json",
        "original_sha256": sha(orig_path), "changed_groups": recs,
        "note": "Unchanged groups' main runs record the original file's sha256 in hparam_source; changed groups' main "
                "runs record their own tuning-root file (listed above). Values here = values used by the final runs."}
    return json.dumps(fin, indent=1), [r["group"] for r in recs]


def record_files(rs):
    """(src, dst-relative-to-final/stability_selection) of step 5."""
    out = [(os.path.join(rs, x), x) for x in ("stability_selection.json", "state.txt", "events.tsv")]
    for base in ("decided",):
        for f in sorted(os.listdir(os.path.join(rs, base))):
            out.append((os.path.join(rs, base, f), os.path.join(base, f)))
    tr = os.path.join(rs, "tuning_roots")
    for g in sorted(os.listdir(tr)):
        ds = g.split("_")[0]
        rel = os.path.join("tuning_roots", g, "tuning", ds, "selected.json")
        out.append((os.path.join(rs, rel), rel))
    for top in ("r1", "r2"):
        for root, dirs, files in os.walk(os.path.join(rs, top)):
            relroot = os.path.relpath(root, rs)
            if {"go", "splits"} & set(relroot.split(os.sep)):   # find ... ! -path "*/go/*" ! -path "*/splits/*"
                continue
            for f in files:
                if f.endswith((".json", ".csv")):
                    out.append((os.path.join(root, f), os.path.join(relroot, f)))
    lg = os.path.join(rs, "logs")
    for f in sorted(os.listdir(lg)):
        out.append((os.path.join(lg, f), os.path.join("check_logs", f)))
    return out


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    old, rs = need("CSE_OLD_ROOT"), need("CSE_STAB_ROOT")
    final = os.environ.get("CSE_FINAL_ROOT") or os.path.join(rs, "cse_outputs")
    tr = os.path.join(rs, "tuning_roots")
    bad = []

    d = tree_diff(os.path.join(old, "splits"), os.path.join(final, "splits"))
    print("1. splits identical:", not d, d[:5])
    bad += ["splits differ"] if d else []

    copy, skip = copy_list(old)
    print(f"2. copy list {len(copy)} run dirs, superseded in old root {len(skip)}")
    if a.apply:
        for rel in copy:
            dst = os.path.join(final, "runs", rel)
            if os.path.exists(dst):
                sys.exit(f"refusing to overwrite {dst}")
        if os.path.exists(os.path.join(final, "tuning")):
            sys.exit("refusing to overwrite final/tuning")
        for rel in copy:
            os.makedirs(os.path.dirname(os.path.join(final, "runs", rel)), exist_ok=True)
            shutil.copytree(os.path.join(old, "runs", rel), os.path.join(final, "runs", rel), symlinks=True)
        shutil.copytree(os.path.join(old, "tuning"), os.path.join(final, "tuning"), symlinks=True)
    else:
        # files written later by `post` in the final root (old root never ran post): additions, not changes
        POST_ADDED = {"dropout_subsets.csv", "dropout_summary.json"}
        nd, added = [], 0
        for r in copy:
            pa, pb = os.path.join(old, "runs", r), os.path.join(final, "runs", r)
            d = tree_diff(pa, pb)
            extra = [f for f in d if not os.path.exists(os.path.join(pa, f)) and os.path.basename(f) in POST_ADDED]
            added += bool(extra)
            if set(d) - set(extra):
                nd.append(r)
        have = set()
        for ds in os.listdir(os.path.join(final, "runs")):
            for root, dirs, files in os.walk(os.path.join(final, "runs", ds)):
                if "meta.json" in files:
                    have.add(os.path.relpath(root, os.path.join(final, "runs")))
        new = sorted(have - set(copy))
        new_bad = [r for r in new if r.split("/")[3].split("__")[0] not in SUPERSEDED.get(r.split("/")[0], ())]
        print(f"3. copied runs whose every original file is byte-identical: {len(copy) - len(nd)}/{len(copy)} "
              f"({added} of them also hold post's dropout_subsets.csv/dropout_summary.json); "
              f"runs only in final root (new): {len(new)}, outside superseded groups: {new_bad}")
        bad += [f"{len(nd)} copied runs differ"] if nd else []
        bad += ["new runs outside superseded groups"] if new_bad else []

    for ds in DSS:
        sel = os.path.join(final, "tuning", ds, "selected.json")
        orig = os.path.join(final, "tuning", ds, "selected.original.json")
        if a.apply:
            shutil.copy2(sel, orig)
        text, changed = final_selected(orig, ds, tr)
        if a.apply:
            open(sel, "w").write(text)
        else:
            same_orig = sha(orig) == sha(os.path.join(old, "tuning", ds, "selected.json"))
            same_final = open(sel).read() == text
            print(f"4. {ds}: selected.original.json == old selected.json: {same_orig}; "
                  f"selected.json reproduced byte-exactly: {same_final}; changed groups {changed}")
            bad += [f"{ds} selected"] if not (same_orig and same_final) else []

    dst = os.path.join(final, "stability_selection")
    recs = record_files(rs)
    if a.apply:
        for s, rel in recs:
            p = os.path.join(dst, rel)
            if os.path.exists(p):
                sys.exit(f"refusing to overwrite {p}")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            shutil.copy2(s, p)
    else:
        nd = [rel for s, rel in recs if not (os.path.exists(os.path.join(dst, rel))
                                             and filecmp.cmp(s, os.path.join(dst, rel), shallow=False))]
        print(f"5. driver records present and identical: {len(recs) - len(nd)}/{len(recs)}", nd[:5])
        bad += ["records"] if nd else []

    print("RESULT:", "OK" if not bad else f"PROBLEMS {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
