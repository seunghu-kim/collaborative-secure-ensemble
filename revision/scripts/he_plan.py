"""Multi-machine plan, commands and aggregation for the main HE experiment: Ours BS+ER seed-0 checkpoints of the
36 conditions, the same fixed official test permutation per dataset, entries [0, k_total) per condition.

  python revision/scripts/he_plan.py plan      --conditions C.json --servers srv1,srv2 [--out-root O] --out plan.json
  python revision/scripts/he_plan.py commands  --plan plan.json --machine srv1 [--hours 20] [--dry-run]
  python revision/scripts/he_plan.py aggregate --plan plan.json --collect DIR --out DIR

Conditions file (JSON):
  {"k_total": 200, "mac_machine": "mac", "mac_range": [0, 50], "encode": "big256", "scale": "exact",
   "release_keys": 1, "gomemlimit": "28GiB",
   "conditions": [{"dataset": "fmnist", "condition": "n2_balanced", "profile": "N15-D81-P45",
                   "sigma2": "<integer or a/b>", "est_query_s": 24.2}, ...]}
  A condition whose profile or sigma2 is null is NOT READY: its jobs are planned but get no command.

plan
  Balanced conditions (n*_balanced): the Mac takes list entries mac_range (default [0, 50)), the servers the rest of
  [0, k_total). Every other condition: the servers take [0, k_total). Server ranges are cut into --chunk entries
  (default 50) and assigned to the servers by longest-processing-time first (cost = k x est_query_s).
  Each job gets a unique id; he_batch.sh (JOB=<id>) writes it to its own directory
  <O>/he/runs/main/<ds>/<condition>_seed0_<tag>__<profile>__<flooding>[__numerics][__memory][__idx<a>-<b>]__job-<id>.
  With --out-root, the plan records what every machine must use: the index-list sha256 and its first k_total entries
  per dataset, and the selected checkpoint (directory, sha256 of every model_params<i>.json) per condition.
commands
  One he_batch.sh call per ready job of one machine (uses $O, $BIN, $PY of the calling shell). --dry-run adds
  DRY_RUN=1: the runner writes and checks the manifest and prints its selection, without keys or inference.
  Rerunning a command resumes its directory (finished indices are skipped; the runner refuses other settings).
aggregate
  DIR/<machine>/ holds a copy of that machine's run directories (e.g. its <O>/he/runs/main), each with the files of
  the runner (manifest.json, samples.jsonl, segments.jsonl, failures.jsonl) and of `cse_rev.he_queries compare`
  (comparison.csv, comparison_summary.json, mismatches.json) run on that machine. Checks:
    - every job has exactly one directory, on its assigned machine; no unplanned job directories
    - manifest vs plan: dataset, owners, checkpoint path and sha256, index list sha256, offset, k, index order,
      profile and CKKS parameters, exact sigma^2, numerics, key mode; one git commit, clean tree, one Go source hash
      per dataset across all machines
    - compare output present and covering exactly the completed samples (else STALE: rerun compare)
    - per (dataset, condition, official index): exactly one valid result (input sha256 and label verified);
      duplicates and missing indices are reported; a sample that failed after the runner's retries or was not
      reached before the time budget counts as missing, so the condition stays INCOMPLETE
    - a plaintext/HE argmax disagreement on a verified input is a result: counted and listed, not a failure
  Writes conditions.csv, jobs.csv, indices.csv, problems.json, mac_timing.csv (Mac jobs only: setup, CSP inference,
  end-to-end, per job) and aggregate.json. Exit status 0 only if every condition is complete without problems.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import statistics
import struct
import sys
import time

DATASETS = ["mnist", "fmnist", "svhn", "cifar10"]
CONDITIONS = [f"n{n}_{p}" for n in (2, 5, 10) for p in ("balanced", "dir0.5", "dir0.1")]
SIGMA2_RE = re.compile(r"^[1-9][0-9]*(/[1-9][0-9]*)?$")


def read_json(p):
    with open(p) as f:
        return json.load(f)


def write_json(p, v):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, "w") as f:
        json.dump(v, f, indent=1)
        f.write("\n")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_ints(v):
    return hashlib.sha256(b"".join(struct.pack("<q", int(x)) for x in v)).hexdigest()


def flood_tag(flood):
    # same rule as he_batch.sh: FTAG=$(echo "$FLOOD" | tr ':,/' '___')
    return flood.replace(":", "_").replace(",", "_").replace("/", "_")


# ------------------------------------------------------------------ plan
def load_conditions(path, allow_subset):
    c = read_json(path)
    rows = c["conditions"]
    seen = set()
    for r in rows:
        key = (r["dataset"], r["condition"])
        if r["dataset"] not in DATASETS or r["condition"] not in CONDITIONS:
            sys.exit(f"unknown condition {key}")
        if key in seen:
            sys.exit(f"condition {key} listed twice")
        seen.add(key)
        if r.get("sigma2") is not None and not SIGMA2_RE.match(str(r["sigma2"])):
            sys.exit(f"{key}: sigma2 must be a positive integer or a/b, got {r['sigma2']!r}")
    want = {(d, k) for d in DATASETS for k in CONDITIONS}
    if not allow_subset and seen != want:
        sys.exit(f"the conditions file must list all 36 conditions; missing {sorted(want - seen)}")
    return c


def selected_checkpoint(out_root, ds, cond):
    """The validation-selected Ours BS+ER seed-0 run (same rule as he_batch.sh)."""
    hits = []
    for mp in glob.glob(os.path.join(out_root, "runs", ds, cond, "seed0", "ours_bs_er*", "meta.json")):
        m = read_json(mp)
        if m.get("status") == "complete" and m.get("selected_by_val") and m.get("test_evaluated") \
                and not m.get("functional_verification_only"):
            hits.append(os.path.dirname(mp))
    if len(hits) != 1:
        sys.exit(f"expected one selected ours_bs_er seed0 run in {out_root}/runs/{ds}/{cond}, found {hits}")
    return hits[0]


def expected_from_out_root(out_root, conds, k_total):
    dsx, cx = {}, {}
    for ds in sorted({r["dataset"] for r in conds}):
        li = read_json(os.path.join(out_root, "he", "indices", f"{ds}_seed0.json"))
        if li["sha256"] != sha256_ints(li["order"]):
            sys.exit(f"{ds}: index list sha256 does not match its order")
        if len(li["order"]) < k_total:
            sys.exit(f"{ds}: index list has {len(li['order'])} entries < k_total {k_total}")
        side = read_json(os.path.join(out_root, "he", "queries", f"{ds}_seed0.json"))
        if side.get("index_list_sha256") != li["sha256"] or side.get("k", 0) < k_total:
            sys.exit(f"{ds}: queries sidecar does not cover the first {k_total} entries of this index list")
        dsx[ds] = {"index_list_sha256": li["sha256"], "order": li["order"][:k_total]}
    for r in conds:
        ds, cond = r["dataset"], r["condition"]
        n = int(cond.split("_")[0][1:])
        d = selected_checkpoint(out_root, ds, cond)
        cks = [sha256_file(os.path.join(d, "go", f"model_params{i}.json")) for i in range(1, n + 1)]
        cx[f"{ds}/{cond}"] = {"run_dir": os.path.relpath(d, out_root), "tag": os.path.basename(d), "checkpoint_sha256": cks}
    return dsx, cx


def cut(a, b, chunk):
    out, x = [], a
    while x < b:
        out.append((x, min(b, x + chunk)))
        x += chunk
    return out


def cmd_plan(a):
    c = load_conditions(a.conditions, a.allow_subset)
    k_total = int(c.get("k_total", 200))
    mac = c.get("mac_machine", "mac")
    m0, m1 = c.get("mac_range", [0, 50])
    servers = [s for s in a.servers.split(",") if s]
    if not servers or mac in servers or len(set(servers)) != len(servers):
        sys.exit("--servers: one or more distinct names, not the Mac's")
    if not (0 <= m0 < m1 <= k_total):
        sys.exit(f"mac_range {m0, m1} outside [0, {k_total})")
    order = {(r["dataset"], r["condition"]): i for i, r in
             enumerate(sorted(c["conditions"], key=lambda r: (DATASETS.index(r["dataset"]), CONDITIONS.index(r["condition"]))))}
    pieces = []   # (dataset, condition, a, b, machine or None)
    for r in sorted(c["conditions"], key=lambda r: order[(r["dataset"], r["condition"])]):
        ds, cond = r["dataset"], r["condition"]
        if cond.endswith("_balanced"):
            pieces.append((r, m0, m1, mac))
            rest = [(0, m0), (m1, k_total)]
        else:
            rest = [(0, k_total)]
        for x, y in rest:
            for p, q in cut(x, y, a.chunk):
                pieces.append((r, p, q, None))
    # longest processing time first over the server pieces
    load = {s: 0.0 for s in servers}
    srv = sorted([p for p in pieces if p[3] is None], key=lambda p: (-(p[2] - p[1]) * float(p[0].get("est_query_s") or 1.0),
                                                                     order[(p[0]["dataset"], p[0]["condition"])], p[1]))
    assign = {}
    for p in srv:
        s = min(servers, key=lambda s: (load[s], servers.index(s)))
        assign[(p[0]["dataset"], p[0]["condition"], p[1])] = s
        load[s] += (p[2] - p[1]) * float(p[0].get("est_query_s") or 1.0)
    jobs = []
    for i, (r, p, q, m) in enumerate(sorted(pieces, key=lambda p: (order[(p[0]["dataset"], p[0]["condition"])], p[1]))):
        ds, cond = r["dataset"], r["condition"]
        machine = m or assign[(ds, cond, p)]
        ready = bool(r.get("profile")) and r.get("sigma2") is not None
        jobs.append({"id": f"j{i + 1:03d}-{machine}", "machine": machine, "dataset": ds, "condition": cond,
                     "n": int(cond.split("_")[0][1:]), "offset": p, "k": q - p, "range": [p, q],
                     "profile": r.get("profile"), "sigma2": None if r.get("sigma2") is None else str(r["sigma2"]),
                     "flooding": f"exact-sigma2:{r['sigma2']}" if ready else None, "ready": ready,
                     "est_query_s": r.get("est_query_s")})
    plan = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "conditions_file_sha256": sha256_file(a.conditions),
            "k_total": k_total, "mac_machine": mac, "mac_range": [m0, m1], "servers": servers, "chunk": a.chunk,
            "encode": c.get("encode", "big256"), "scale": c.get("scale", "exact"),
            "release_keys": int(c.get("release_keys", 1)), "gomemlimit": c.get("gomemlimit", "28GiB"),
            "conditions": sorted(c["conditions"], key=lambda r: order[(r["dataset"], r["condition"])]),
            "estimated_server_load_s": load, "jobs": jobs}
    if a.out_root:
        plan["expected_datasets"], plan["expected_checkpoints"] = expected_from_out_root(a.out_root, c["conditions"], k_total)
    check_plan(plan)
    write_json(a.out, plan)
    nr = sum(j["ready"] for j in jobs)
    print(f"plan: {len(jobs)} jobs ({nr} ready, {len(jobs) - nr} not ready: profile/sigma2 undecided) -> {a.out}")
    for s in [mac] + servers:
        js = [j for j in jobs if j["machine"] == s]
        print(f"  {s}: {len(js)} jobs, {sum(j['k'] for j in js)} queries ({sum(j['k'] for j in js if j['ready'])} ready)")


def check_plan(plan):
    """Every (dataset, condition) covers [0, k_total) exactly once; balanced Mac ranges as configured; ids unique."""
    K = plan["k_total"]
    ids = [j["id"] for j in plan["jobs"]]
    if len(ids) != len(set(ids)):
        sys.exit("duplicate job ids")
    by = {}
    for j in plan["jobs"]:
        by.setdefault((j["dataset"], j["condition"]), []).append(j)
    for (ds, cond), js in by.items():
        cover = sorted(x for j in js for x in range(j["offset"], j["offset"] + j["k"]))
        if cover != list(range(K)):
            sys.exit(f"{ds} {cond}: ranges do not cover [0, {K}) exactly once")
        macj = [j for j in js if j["machine"] == plan["mac_machine"]]
        if cond.endswith("_balanced"):
            if [j["range"] for j in macj] != [plan["mac_range"]]:
                sys.exit(f"{ds} {cond}: Mac range {[j['range'] for j in macj]} != {plan['mac_range']}")
        elif macj:
            sys.exit(f"{ds} {cond}: non-balanced condition assigned to the Mac")


# ------------------------------------------------------------------ commands
def sh(s):
    return "'" + str(s).replace("'", "'\\''") + "'"


def cmd_commands(a):
    plan = read_json(a.plan)
    js = [j for j in plan["jobs"] if j["machine"] == a.machine]
    if not js:
        sys.exit(f"no jobs for machine {a.machine}")
    print(f"# {a.machine}: {len(js)} jobs from plan {os.path.basename(a.plan)}; needs O, BIN, PY in the environment;")
    print("# run from the repository root; one heavy HE process at a time; rerun a command to resume it")
    for j in js:
        head = f"# {j['id']} {j['dataset']} {j['condition']} entries [{j['offset']}, {j['offset'] + j['k']})"
        if not j["ready"]:
            print(f"{head}: NOT READY (profile/sigma2 undecided), no command")
            continue
        env = [f"K={j['k']}", f"OFFSET={j['offset']}", f"JOB={j['id']}", f"ENCODE={plan['encode']}",
               f"SCALE={plan['scale']}", f"RELEASE_KEYS={plan['release_keys']}",
               f"GOMEMLIMIT={a.gomemlimit or plan['gomemlimit']}"]
        if a.dry_run:
            env.append("DRY_RUN=1")
        print(head)
        print(f'O="$O" BIN="$BIN" PY="$PY" {" ".join(env)} bash revision/scripts/he_batch.sh {j["dataset"]} '
              f'{sh(j["profile"])} {sh(j["flooding"])} {a.hours} {j["condition"]}')


# ------------------------------------------------------------------ aggregate
def read_jsonl(p):
    out = []
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    return out


def find_job_dirs(collect, machines):
    """{job id: [(machine, dir)]} for every directory ending in __job-<id> with a manifest."""
    found = {}
    for m in sorted(os.listdir(collect)):
        root = os.path.join(collect, m)
        if not os.path.isdir(root):
            continue
        for d, dirs, files in os.walk(root):
            name = os.path.basename(d)
            if "__job-" in name and "manifest.json" in files:
                found.setdefault(name.rsplit("__job-", 1)[1], []).append((m, d))
                dirs[:] = []
    return found


def truthy(v):
    return str(v).strip().lower() in ("true", "1")


def cmd_aggregate(a):
    plan = read_json(a.plan)
    K = plan["k_total"]
    machines = [plan["mac_machine"]] + plan["servers"]
    found = find_job_dirs(a.collect, machines)
    jobs = {j["id"]: j for j in plan["jobs"]}
    problems = []

    def prob(kind, job=None, **kw):
        problems.append({"kind": kind, "job": job, **kw})

    for jid, locs in found.items():
        if jid not in jobs:
            # attach it to its condition (from the checkpoint path), so that condition is not reported complete
            m = read_json(os.path.join(locs[0][1], "manifest.json"))
            p = [c["path"].replace(os.sep, "/") for c in m.get("checkpoints", [])][:1]
            mm = re.search(r"runs/([^/]+)/([^/]+)/seed0/", p[0]) if p else None
            prob("UNPLANNED_JOB_DIR", jid, dirs=[d for _, d in locs], dataset=mm.group(1) if mm else m.get("dataset"),
                 condition=mm.group(2) if mm else None)
    exp_ds = plan.get("expected_datasets", {})
    exp_ck = plan.get("expected_checkpoints", {})
    rows_by = {}        # (ds, cond, index) -> [row dict]
    jobrows, timing = [], []
    commits, src = set(), {}
    ckks_by, listsha_by, ckpt_by = {}, {}, {}
    for jid, j in jobs.items():
        ds, cond = j["dataset"], j["condition"]
        rng = list(range(j["offset"], j["offset"] + j["k"]))
        jr = {"job": jid, "machine": j["machine"], "dataset": ds, "condition": cond, "range": f"{rng[0]}-{rng[-1] + 1}",
              "ready": j["ready"], "dir": "", "completed": 0, "valid": 0, "argmax_disagree": 0, "failed_after_retries": 0,
              "status": ""}
        jobrows.append(jr)
        locs = found.get(jid, [])
        if not j["ready"]:
            jr["status"] = "not ready"
            if locs:
                prob("RUN_FOR_UNREADY_JOB", jid, dirs=[d for _, d in locs])
            continue
        if not locs:
            jr["status"] = "missing"
            prob("MISSING_RUN_DIR", jid, machine=j["machine"])
            continue
        if len(locs) > 1:
            prob("DUPLICATE_RUN_DIR", jid, dirs=[d for _, d in locs])
        mach, d = locs[0]
        jr["dir"] = os.path.relpath(d, a.collect)
        if mach != j["machine"]:
            prob("WRONG_MACHINE", jid, expected=j["machine"], found=mach)
        man = read_json(os.path.join(d, "manifest.json"))
        bad = []

        def want(field, got, exp):
            if got != exp:
                bad.append({"field": field, "manifest": got, "plan": exp})

        want("dataset", man.get("dataset"), ds)
        want("owners", man.get("owners"), list(range(j["n"])))
        want("index_source", man.get("index_source"), "list")
        want("index_offset", man.get("index_offset"), j["offset"])
        want("k", man.get("k"), j["k"])
        want("ckks.profile", (man.get("ckks") or {}).get("profile"), j["profile"])
        want("flooding.sigma2", (man.get("flooding") or {}).get("sigma2"), j["sigma2"])
        want("numerics", [(man.get("numerics") or {}).get("encoding"), (man.get("numerics") or {}).get("scale_mode")],
             [plan["encode"], plan["scale"]])
        want("key_mode", man.get("key_mode"), "setup")
        paths = [c["path"].replace(os.sep, "/") for c in man.get("checkpoints", [])]
        if not paths or not all(f"runs/{ds}/{cond}/seed0/ours_bs_er" in p for p in paths):
            bad.append({"field": "checkpoint path", "manifest": paths, "plan": f"runs/{ds}/{cond}/seed0/ours_bs_er*"})
        cks = [c["sha256"] for c in man.get("checkpoints", [])]
        if f"{ds}/{cond}" in exp_ck:
            want("checkpoint sha256", cks, exp_ck[f"{ds}/{cond}"]["checkpoint_sha256"])
        ckpt_by.setdefault((ds, cond), set()).add(tuple(cks))
        prefix = man.get("index_order_prefix") or []
        if ds in exp_ds:
            want("index_list_sha256", man.get("index_list_sha256"), exp_ds[ds]["index_list_sha256"])
            want("index_order_prefix", prefix, exp_ds[ds]["order"][j["offset"]:j["offset"] + j["k"]])
        listsha_by.setdefault(ds, set()).add(man.get("index_list_sha256"))
        ckks_by.setdefault((ds, j["profile"]), set()).add(json.dumps(man.get("ckks"), sort_keys=True))
        cv = man.get("code_version") or {}
        commits.add(cv.get("git_commit"))
        src.setdefault(ds, set()).add(cv.get("source_sha256"))
        if cv.get("git_dirty") is not False:
            prob("CODE_DIRTY_OR_UNKNOWN", jid, git_dirty=cv.get("git_dirty"))
        if bad:
            prob("MANIFEST_MISMATCH", jid, fields=bad)
        # samples, failures, comparison
        samples = {}
        for r in read_jsonl(os.path.join(d, "samples.jsonl")):
            samples.setdefault(r["index"], r)        # first record wins (as compare)
        fails = {r["index"] for r in read_jsonl(os.path.join(d, "failures.jsonl"))}
        done = [i for i in prefix if i in samples]
        jr["completed"] = len(done)
        cmp_path = os.path.join(d, "comparison.csv")
        crow = {}
        if os.path.exists(cmp_path):
            with open(cmp_path) as f:
                for r in csv.DictReader(f):
                    crow[int(r["index"])] = r
        if done and not crow:
            prob("COMPARE_MISSING", jid, completed=len(done))
        elif set(crow) != set(done):
            prob("COMPARE_STALE", jid, compared=len(crow), completed=len(done),
                 note="rerun `python -m cse_rev.he_queries compare --run-dir <dir>` on that machine")
        nfail = 0
        for i in rng_indices(prefix):
            if i not in samples:
                if i in fails:
                    nfail += 1
                continue
            r = crow.get(i)
            if r is None:
                continue
            valid = truthy(r["input_sha_match"]) and r["label"] == r["label_go"]
            if not valid:
                prob("INTEGRITY_FAILURE", jid, index=i, input_sha_match=r["input_sha_match"], label=r["label"],
                     label_go=r["label_go"])
                continue
            pl = [float(r[f"plain_{c}"]) for c in range(10)]
            he = [float(r[f"he_{c}"]) for c in range(10)]
            rows_by.setdefault((ds, cond, i), []).append({
                "dataset": ds, "condition": cond, "index": i, "job": jid, "machine": mach, "label": int(r["label"]),
                "pred_plain": int(r["pred_plain"]), "pred_he": int(r["pred_he"]), "argmax_agree": int(r["argmax_agree"]),
                "correct_plain": int(r["correct_plain"]), "correct_he": int(r["correct_he"]),
                "max_abs_err": float(r["max_abs_err"]), "plain_margin": float(r["plain_margin"]),
                "sq_err_sum": sum((x - y) ** 2 for x, y in zip(pl, he))})
            jr["valid"] += 1
            jr["argmax_disagree"] += int(r["argmax_agree"]) == 0
        jr["failed_after_retries"] = nfail
        if any(i not in prefix for i in samples):
            prob("SAMPLE_OUTSIDE_RANGE", jid, indices=sorted(i for i in samples if i not in prefix))
        jr["status"] = "complete" if jr["valid"] == j["k"] else "incomplete"
        # Mac timing: the designated range only, verified samples only
        if j["machine"] == plan["mac_machine"]:
            segs = read_jsonl(os.path.join(d, "segments.jsonl"))
            ok_idx = {x["index"] for x in rows_by_job(rows_by, jid)}
            ss = [samples[i] for i in prefix if i in ok_idx]
            timing.append(timing_row(jid, ds, cond, j, segs, ss))
    for key, v in ckpt_by.items():
        if len(v) > 1:
            prob("CHECKPOINT_DIFFERS_ACROSS_JOBS", None, condition=list(key), values=sorted(map(list, v)))
    for ds, v in listsha_by.items():
        if len(v) > 1:
            prob("INDEX_LIST_DIFFERS_ACROSS_JOBS", None, dataset=ds, values=sorted(map(str, v)))
    for key, v in ckks_by.items():
        if len(v) > 1:
            prob("CKKS_PARAMS_DIFFER_ACROSS_JOBS", None, dataset=key[0], profile=key[1])
    if len(commits) > 1:
        prob("GIT_COMMIT_DIFFERS", None, values=sorted(map(str, commits)))
    for ds, v in src.items():
        if len(v) > 1:
            prob("GO_SOURCE_HASH_DIFFERS", None, dataset=ds, values=sorted(map(str, v)))
    # index level
    idx_rows, cond_rows = [], []
    for r in plan["conditions"]:
        ds, cond = r["dataset"], r["condition"]
        cj = [j for j in plan["jobs"] if j["dataset"] == ds and j["condition"] == cond]
        if ds in exp_ds:
            expected = exp_ds[ds]["order"]
        else:
            expected = []
            for j in sorted(cj, key=lambda j: j["offset"]):
                loc = found.get(j["id"])
                expected += (read_json(os.path.join(loc[0][1], "manifest.json")).get("index_order_prefix") or []) if loc \
                    else [None] * j["k"]
        got = {}
        for (d2, c2, i), rs in rows_by.items():
            if (d2, c2) == (ds, cond):
                got[i] = rs
        dup = sorted(i for i, rs in got.items() if len(rs) > 1)
        missing = [p for p, i in enumerate(expected) if i is None or i not in got]
        extra = sorted(i for i in got if i not in expected)
        for i in dup:
            prob("DUPLICATE_INDEX", None, dataset=ds, condition=cond, index=i, jobs=[x["job"] for x in got[i]])
        if extra:
            prob("INDEX_NOT_IN_PLAN", None, dataset=ds, condition=cond, indices=extra)
        use = [got[i][0] for i in expected if i is not None and i in got]
        for x in use:
            idx_rows.append({k: v for k, v in x.items() if k != "sq_err_sum"})
        ready = all(j["ready"] for j in cj)
        cprob = [p for p in problems if (p.get("job") in {j["id"] for j in cj})
                 or (p.get("dataset") == ds and p.get("condition") in (cond, None))
                 or (p.get("condition") == [ds, cond])]
        n = len(use)
        status = "not ready" if not ready else ("complete" if n == K and not missing and not dup and not cprob
                                                 else "incomplete")
        cond_rows.append({
            "dataset": ds, "condition": cond, "profile": r.get("profile"), "sigma2": r.get("sigma2"), "status": status,
            "planned": K, "valid_unique": n, "missing": len(missing), "duplicates": len(dup), "problems": len(cprob),
            "acc_plain": round(100 * sum(x["correct_plain"] for x in use) / n, 4) if n else "",
            "acc_he": round(100 * sum(x["correct_he"] for x in use) / n, 4) if n else "",
            "argmax_agree": sum(x["argmax_agree"] for x in use),
            "argmax_disagree_indices": " ".join(str(x["index"]) for x in use if not x["argmax_agree"]),
            "logit_max_abs_err": max((x["max_abs_err"] for x in use), default=""),
            "logit_rmse": math.sqrt(sum(x["sq_err_sum"] for x in use) / (10 * n)) if n else ""})
    os.makedirs(a.out, exist_ok=True)
    wcsv(os.path.join(a.out, "conditions.csv"), cond_rows)
    wcsv(os.path.join(a.out, "jobs.csv"), jobrows)
    wcsv(os.path.join(a.out, "indices.csv"), idx_rows)
    wcsv(os.path.join(a.out, "mac_timing.csv"), timing)
    write_json(os.path.join(a.out, "problems.json"), problems)
    st = {}
    for c in cond_rows:
        st[c["status"]] = st.get(c["status"], 0) + 1
    summ = {"plan": os.path.abspath(a.plan), "collect": os.path.abspath(a.collect), "created": time.strftime("%F %T"),
            "conditions": len(cond_rows), "status_counts": st, "problems": len(problems),
            "problem_kinds": sorted({p["kind"] for p in problems}),
            "git_commits": sorted(map(str, commits)), "go_source_sha256": {k: sorted(map(str, v)) for k, v in src.items()}}
    write_json(os.path.join(a.out, "aggregate.json"), summ)
    print(json.dumps({k: summ[k] for k in ("conditions", "status_counts", "problems", "problem_kinds")}, indent=1))
    sys.exit(0 if st.get("complete", 0) == len(cond_rows) and not problems else 1)


def rng_indices(prefix):
    return list(prefix)


def rows_by_job(rows_by, jid):
    return [x for rs in rows_by.values() for x in rs if x["job"] == jid]


def stats(v):
    if not v:
        return {"mean": "", "median": "", "min": "", "max": ""}
    return {"mean": statistics.fmean(v), "median": statistics.median(v), "min": min(v), "max": max(v)}


def timing_row(jid, ds, cond, j, segs, ss):
    setup = [s["setup"]["wall_ms"] / 1000 for s in segs if (s.get("setup") or {}).get("wall_ms") is not None]
    csp = [s["csp"]["inference_total_ms"] / 1000 for s in ss]
    e2e = [s["client"]["total_ms"] / 1000 for s in ss]
    wall = [s["runner_wall_ms"] / 1000 for s in ss]
    row = {"job": jid, "dataset": ds, "condition": cond, "range": f"{j['offset']}-{j['offset'] + j['k']}",
           "designated": j["k"], "timed": len(ss), "segments": len(segs),
           "setup_s_per_segment": " ".join(f"{x:.1f}" for x in setup)}
    for name, v in (("csp_inference_s", csp), ("end_to_end_s", e2e), ("runner_wall_s", wall)):
        for k, x in stats(v).items():
            row[f"{name}_{k}"] = round(x, 3) if x != "" else ""
    host = {(s.get("hardware") or {}).get("cpu_model") for s in segs}
    row["hardware"] = " | ".join(sorted(str(h) for h in host))
    return row


def wcsv(p, rows):
    with open(p, "w", newline="") as f:
        if not rows:
            f.write("")
            return
        keys = list(rows[0].keys())
        for r in rows[1:]:
            keys += [k for k in r if k not in keys]
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--conditions", required=True)
    p.add_argument("--servers", required=True, help="comma-separated server names")
    p.add_argument("--chunk", type=int, default=50, help="entries per server job (default 50)")
    p.add_argument("--out-root", help="out-root with runs/ and he/: record the expected checkpoints and index lists")
    p.add_argument("--allow-subset", action="store_true", help="fixtures only: fewer than 36 conditions")
    p.add_argument("--out", required=True)
    p = sub.add_parser("commands")
    p.add_argument("--plan", required=True)
    p.add_argument("--machine", required=True)
    p.add_argument("--hours", default="20", help="he_batch.sh wall-time budget per job (integer hours)")
    p.add_argument("--gomemlimit", help="override the plan's GOMEMLIMIT on this machine")
    p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("aggregate")
    p.add_argument("--plan", required=True)
    p.add_argument("--collect", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "plan" and a.chunk < 1:
        sys.exit("--chunk must be positive")
    {"plan": cmd_plan, "commands": cmd_commands, "aggregate": cmd_aggregate}[a.cmd](a)


if __name__ == "__main__":
    main()
