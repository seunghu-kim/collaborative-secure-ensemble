"""Stability-rule driver (decision (b), 2026-12-04), GPU server. No training option is changed: every job is a
`python -m cse_rev.run` call with the arguments of server_run.sh / sched/scheduler.py.

R1  seed 100, n5 dir0.5 (original tuning split): candidates are ranked by the ORIGINAL validation score with the
    original tie rule (higher val; exact tie -> first in grid order). A candidate passes R1 only if its stored history
    shows finite train loss and finite validation accuracy (= all validation logits finite, run.py) in every
    round/epoch of the full budget (Ours: every owner). FL candidates whose history was not stored are re-run (bit-identical
    reproduction verified) only when the ranking reaches them; "best round = last round" alone is NOT accepted.
R2  the first R1-passing candidate is trained once on the separate tuning seed 101, n10 dir0.1 (validation-only tune
    phase) and must again be finite in every round/epoch (every owner). Seed-101 accuracy is never used for ranking.
    Fail -> next candidate in R1 order. The first candidate passing both is fixed for all 9 conditions x seeds 0/1/2.
Extension (FL only, after the whole original grid failed): one extra lr (mnist/fmnist 0.001, svhn/cifar10 0.00003;
    FedProx: that lr x original mu grid), trained on seed 100 like the original grid; then R1/R2 as above. If still
    nothing passes: group FAILED, nothing launched. Ours: no extension; all-fail is reported.
Actions after a decision (only once <old>/logs/parts/final.tune.<ds>.status == 0):
    unchanged + SVHN FL  -> run the held main (27) / aux (3) parts in the ORIGINAL root (same commands as scheduler.py)
    changed              -> new tuning root with the new value; main 27 (+aux 3 / ablation 3) in $CSE_STAB_ROOT/cse_outputs
Test scores are never read.

Environment: CSE_OLD_ROOT (original output root, written by sched/scheduler.py), CSE_STAB_ROOT (driver root),
REPO (repository). Concurrent main runs: the integer in $STAB_MAXMAIN_FILE (default $CSE_STAB_ROOT/maxmain; 28 on
the server) or else STAB_MAXMAIN (default 16). Linux only (/proc is read to adopt running jobs after a restart).
"""
import csv, glob, json, math, os, shutil, subprocess, time

OLD = os.environ["CSE_OLD_ROOT"]
RS = os.environ["CSE_STAB_ROOT"]
FINAL = os.path.join(RS, "cse_outputs")
REPO = os.environ["REPO"]
LOGS = os.path.join(RS, "logs")
OLDPARTS = os.path.join(OLD, "logs", "parts")
MAXMAIN = int(os.environ.get("STAB_MAXMAIN", "16"))
MAXMAIN_FILE = os.environ.get("STAB_MAXMAIN_FILE", os.path.join(RS, "maxmain"))
DSS = ["mnist", "fmnist", "svhn", "cifar10"]
BUDGET = {"mnist": 30, "fmnist": 50, "svhn": 100, "cifar10": 100}
EXT_LR = {"mnist": 0.001, "fmnist": 0.001, "svhn": 0.00003, "cifar10": 0.00003}
MU_GRID = [0.001, 0.01, 0.1, 1.0]
EST = {"mnist": 1, "fmnist": 2, "svhn": 8, "cifar10": 6}
NS, PARTS_, SEEDS = [2, 5, 10], ["balanced", "dir0.5", "dir0.1"], [0, 1, 2]
GROUPS = [(ds, g) for ds in DSS for g in ("ours_bs_er", "ours_ce_er", "fedavg", "fedprox", "scaffold")]
os.makedirs(LOGS, exist_ok=True)
os.makedirs(os.path.join(RS, "decided"), exist_ok=True)

running = {}   # jid -> (Popen, status_path, gpu, t0)


class Adopted:
    """A job started by an earlier driver instance (still running). Exit status from its log:
    run.py prints '== <ds> finished in' only on normal completion."""
    def __init__(self, pid, log):
        self.pid, self.log = pid, log

    def poll(self):
        try:
            st = open(f"/proc/{self.pid}/stat").read().split(")")[-1].split()[0]
            if st != "Z":
                return None
        except FileNotFoundError:
            pass
        return 0 if "finished in" in open(self.log).read() else 1


def adopt():
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline").read().split("\0")
            if cmd[:3] != ["python", "-m", "cse_rev.run"]:
                continue
            st = open(f"/proc/{pid}/stat").read().split(")")[-1].split()[0]
            log = os.readlink(f"/proc/{pid}/fd/1")
        except Exception:
            continue
        if st == "Z" or not log.endswith(".log"):
            continue
        jid = os.path.basename(log)[:-4]
        if log.startswith(LOGS):
            sp = os.path.join(LOGS, jid + ".status")
        elif log.startswith(OLDPARTS):
            sp = os.path.join(OLDPARTS, jid + ".status")
        else:
            continue
        g = int(dict(l.split("=", 1) for l in open(f"/proc/{pid}/environ").read().split("\0") if "=" in l)
                .get("CUDA_VISIBLE_DEVICES", "0"))
        running[jid] = (Adopted(int(pid), log), sp, g, os.stat(log).st_mtime)
        event("adopt", jid, f"pid={pid}")


def maxmain():
    try:
        return int(open(MAXMAIN_FILE).read())
    except Exception:
        return MAXMAIN
_rr = [0]


def now():
    return time.strftime("%F %T")


def event(*a):
    with open(os.path.join(RS, "events.tsv"), "a") as f:
        f.write("\t".join([now(), *map(str, a)]) + "\n")


def fin(x):
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def rj(p):
    return json.load(open(p))


def tg(x):
    return f"{x:g}"


# ------------------------------------------------------------------ history checks
def check_rows(path, R, key):
    if not os.path.exists(path):
        return False, "history missing"
    rows = list(csv.DictReader(open(path)))
    loss = "mean_client_train_loss" if rows and "mean_client_train_loss" in rows[0] else "train_loss"
    for r in rows:
        if not (fin(r["val_acc"]) and fin(r[loss])):
            return False, f"non-finite from {key} {r[key]}/{R}"
    if len(rows) < R:
        return False, f"only {len(rows)}/{R} {key}s recorded"
    return True, f"finite in all {R} {key}s"


def check_fl_dir(d, R):
    mp = os.path.join(d, "meta.json")
    if not os.path.exists(mp):
        return None, "no meta"
    m = rj(mp)
    if m.get("status") == "failed":
        return False, "no finite round (FAIL_START)"
    return check_rows(os.path.join(d, "history.csv"), R, "round")


def check_ours_dir(d, E):
    mp = os.path.join(d, "meta.json")
    if not os.path.exists(mp):
        return None, "no meta"
    m = rj(mp)
    for k in range(len(m["owners"])):
        ok, note = check_rows(os.path.join(d, f"history_owner{k}.csv"), E, "epoch")
        if not ok:
            return False, f"owner {k}: {note}"
    return True, f"all {len(m['owners'])} owners finite in all {E} epochs"


# ------------------------------------------------------------------ jobs
def job_status(jid):
    p = os.path.join(LOGS, jid + ".status")
    return open(p).read().strip() if os.path.exists(p) else None


def launch(jid, cmd, out_root, status_path=None, log_path=None, copy_splits=()):
    status_path = status_path or os.path.join(LOGS, jid + ".status")
    log_path = log_path or os.path.join(LOGS, jid + ".log")
    for src, dst in copy_splits:
        if not os.path.exists(dst):
            shutil.copytree(src, dst)
    g = _rr[0] % 2; _rr[0] += 1
    env = dict(os.environ, CSE_OUT_ROOT=out_root, OMP_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0",
               CUDA_VISIBLE_DEVICES=str(g))
    if status_path.startswith(OLDPARTS):
        with open(status_path, "w") as f:
            f.write("STAB_RUNNING")
    pr = subprocess.Popen(["python", "-m", "cse_rev.run", "--device", "cuda", *map(str, cmd)],
                          cwd=os.path.join(REPO, "revision"), env=env, stdout=open(log_path, "w"),
                          stderr=subprocess.STDOUT)
    running[jid] = (pr, status_path, g, time.time())
    event("start", jid, f"gpu{g}", out_root, " ".join(map(str, cmd)))


def reap():
    for jid, (pr, sp, g, t0) in list(running.items()):
        rc = pr.poll()
        if rc is not None:
            with open(sp, "w") as f:
                f.write(str(rc))
            event("end", jid, f"rc={rc}", f"{time.time() - t0:.0f}s")
            del running[jid]


def ensure(jid, cmd, out_root, copy_splits=()):
    """Launch once; return exit status string or None while pending/running."""
    st = job_status(jid)
    if st is not None:
        return st
    if jid not in running:
        launch(jid, cmd, out_root, copy_splits=copy_splits)
    return None


# ------------------------------------------------------------------ candidates
def orig_candidates(ds, group):
    """Original grid with seed-100 validation scores, ranked (val desc, grid order). None if tuning not finished."""
    base = os.path.join(OLD, "tuning", "runs", ds, "n5_dir0.5", "seed100")
    if group.startswith("ours"):
        # read the 6 candidate runs directly (each beta was its own part); same rule as run.py select():
        # highest val_acc_ensemble, exact tie -> first in grid order (ascending beta)
        loss = group[5:]
        cs = []
        for i, b in enumerate([0.05, 0.1, 0.2, 0.5, 1.0, 2.0]):
            d = os.path.join(base, f"ours_{loss}_b{tg(b)}")
            if not (os.path.exists(os.path.join(d, "meta.json")) and os.path.exists(os.path.join(d, "metrics.json"))):
                return None
            v = rj(os.path.join(d, "metrics.json"))["val_acc_ensemble"]
            cs.append(dict(key=f"ours_{loss}_b{tg(b)}", beta=b, val=v, gi=i, src="orig", selected=False))
        best = None
        for c in cs:
            if fin(c["val"]) and (best is None or c["val"] > best["val"]):
                best = c
        if best is not None:
            best["selected"] = True
    else:
        sp = os.path.join(OLDPARTS, f"tune.{ds}.{group}.status")
        if not (os.path.exists(sp) and open(sp).read().strip() == "0"):
            return None
        m = rj(os.path.join(base, group, "meta.json"))
        s = m["tuning"]["selected"] or {}
        cs = []
        for i, c in enumerate(m["tuning"]["grid"]):
            key = f"{group}_lr{tg(c['lr'])}" + (f"_mu{tg(c['mu'])}" if group == "fedprox" else "")
            cs.append(dict(key=key, lr=c["lr"], mu=c["mu"], val=c["best_val_acc"], gi=i, src="orig",
                           best_round=c["best_round"], diverged=c["diverged"],
                           selected=(c["lr"] == s.get("lr") and c["mu"] == s.get("mu"))))
    return sorted(cs, key=lambda c: (-(c["val"] if fin(c["val"]) else -1e9), c["gi"]))


def fl_cmd(ds, group, c, r2=False):
    cmd = ["--datasets", ds, "--phase", "tune", "--methods", group, "--fl-lr-grid", c["lr"]]
    if group == "fedprox":
        cmd += ["--fedprox-mu-grid", c["mu"]]
    if r2:
        cmd += ["--seeds", 101, "--ns", 10, "--partitions", "dir0.1"]
    return cmd


def split_copy(ds, root, seed):
    src = os.path.join(OLD if seed == 100 else os.path.join(RS, "splits_gen"), "splits", ds, f"seed{seed}")
    return [(src, os.path.join(root, "splits", ds, f"seed{seed}"))]


def r1(ds, group, c):
    """(True/False/None, note, source)"""
    R = BUDGET[ds]
    base = os.path.join(OLD, "tuning", "runs", ds, "n5_dir0.5", "seed100")
    if group.startswith("ours"):
        ok, note = check_ours_dir(os.path.join(base, c["key"]), R)
        return ok, note, "stored history (original run)"
    if c["src"] == "ext":
        root = os.path.join(RS, "ext", ds, c["key"])
        ok, note = check_fl_dir(os.path.join(root, "tuning", "runs", ds, "n5_dir0.5", "seed100", group), R)
        return ok, note, "extension run (seed 100)"
    if not fin(c["val"]):
        return False, "diverged flag: no finite validation round (FAIL_START)", "stored record"
    if c["selected"]:
        ok, note = check_fl_dir(os.path.join(base, group), R)
        return ok, note, "stored history (original selected candidate)"
    root = os.path.join(RS, "r1", ds, c["key"])
    st = ensure(f"r1.{ds}.{c['key']}", fl_cmd(ds, group, c), root, split_copy(ds, root, 100))
    if st is None:
        return None, "re-run in progress", "re-run"
    d = os.path.join(root, "tuning", "runs", ds, "n5_dir0.5", "seed100", group)
    ok, note = check_fl_dir(d, R)
    if ok is None:
        return False, f"re-run exit {st}, no meta (job error)", "re-run"
    mp = rj(os.path.join(d, "meta.json"))
    rv = mp.get("best_val_acc")
    same = (rv == c["val"]) or (not fin(rv) and not fin(c["val"]))
    return ok, note + ("; rerun val identical to original" if same else f"; RERUN VAL {rv} != original {c['val']}"), "re-run"


def r2(ds, group, c):
    R = BUDGET[ds]
    root = os.path.join(RS, "r2", ds, c["key"])
    if group.startswith("ours"):
        cmd = ["--datasets", ds, "--phase", "tune", "--methods", "ours", "--losses", group[5:], "--beta-grid", c["beta"],
               "--seeds", 101, "--ns", 10, "--partitions", "dir0.1"]
    else:
        cmd = fl_cmd(ds, group, c, r2=True)
    st = ensure(f"r2.{ds}.{c['key']}", cmd, root, split_copy(ds, root, 101))
    if st is None:
        return None, "R2 run in progress"
    ds_dirs = [d for d in glob.glob(os.path.join(root, "tuning", "runs", ds, "n10_dir0.1", "seed101", "*"))
               if os.path.isdir(d)]
    if len(ds_dirs) != 1:
        return False, f"R2 exit {st}, run dir not found (job error)"
    ok, note = (check_ours_dir if group.startswith("ours") else check_fl_dir)(ds_dirs[0], R)
    if ok is None:
        return False, f"R2 exit {st}, no meta (job error)"
    return ok, note


def ext_candidates(ds, group):
    lr = EXT_LR[ds]
    mus = MU_GRID if group == "fedprox" else [None]
    cs, pending = [], False
    for i, mu in enumerate(mus):
        c = dict(key=f"{group}_lr{tg(lr)}" + (f"_mu{tg(mu)}" if mu is not None else ""), lr=lr, mu=mu, gi=100 + i,
                 src="ext", selected=False)
        root = os.path.join(RS, "ext", ds, c["key"])
        st = ensure(f"ext.{ds}.{c['key']}", fl_cmd(ds, group, c), root, split_copy(ds, root, 100))
        if st is None:
            pending = True
            continue
        mp = os.path.join(root, "tuning", "runs", ds, "n5_dir0.5", "seed100", group, "meta.json")
        if os.path.exists(mp):
            m = rj(mp)
            c["val"] = m.get("best_val_acc") if m.get("status") == "complete" else float("nan")
        else:
            c["val"] = float("nan")
        cs.append(c)
    if pending:
        return None
    return sorted(cs, key=lambda c: (-(c["val"] if fin(c["val"]) else -1e9), c["gi"]))


def walk(ds, group, cands, trail):
    for c in cands:
        ok1, n1, src = r1(ds, group, c)
        rec = dict(candidate=c["key"], seed100_val=c["val"], src=c["src"], original_selection=c["selected"],
                   R1=ok1, R1_note=n1, R1_source=src)
        trail.append(rec)
        if ok1 is None:
            return "wait", None
        if not ok1:
            continue
        ok2, n2 = r2(ds, group, c)
        rec.update(R2=ok2, R2_note=n2)
        if ok2 is None:
            return "wait", None
        if ok2:
            return "pass", c
    return "exhausted", None


def evaluate_group(ds, group):
    cands = orig_candidates(ds, group)
    if cands is None:
        return dict(state="waiting for original tuning"), None
    trail = []
    st, c = walk(ds, group, cands, trail)
    if st == "exhausted" and not group.startswith("ours"):
        ext = ext_candidates(ds, group)
        if ext is None:
            return dict(state="extension (seed 100) running", trail=trail), None
        st, c = walk(ds, group, ext, trail)
        if st == "exhausted":
            return dict(state="FAILED: no candidate passes R1+R2 (original grid + extension)", trail=trail), None
    elif st == "exhausted":
        return dict(state="FAILED_ALL (Ours: every beta fails R1/R2)", trail=trail), None
    if st == "wait":
        return dict(state="checking", trail=trail), None
    orig = next(x for x in cands if x["selected"])
    return dict(state="decided", selected=c["key"], original=orig["key"], changed=(c["key"] != orig["key"]),
                trail=trail), c


# ------------------------------------------------------------------ actions
def main_jobs(ds, group, out_root, troot):
    """(jid, cmd, status_path or None)"""
    J = []
    tr = ["--tuning-root", troot] if troot else []
    if group == "ours_ce_er":
        for s in SEEDS:
            J.append((f"abl.{ds}.s{s}.ce_er", ["--datasets", ds, "--ns", 10, "--partitions", "dir0.1", "--seeds", s,
                                                "--methods", "ours", "--losses", "ce_er", *tr]))
        return J
    m = "ours" if group == "ours_bs_er" else group
    for s in SEEDS:
        for n in NS:
            for p in PARTS_:
                J.append((f"main.{ds}.n{n}_{p}.s{s}.{m}", ["--datasets", ds, "--seeds", s, "--ns", n, "--partitions", p,
                                                           "--methods", m, "--losses", "bs_er", *tr]))
    if ds == "svhn" and m in ("fedavg", "fedprox"):
        for s in SEEDS:
            J.append((f"aux.{ds}.s{s}.{m}", ["--datasets", ds, "--ns", 10, "--partitions", "dir0.1", "--seeds", s,
                                              "--methods", m, "--fl-local-steps-default", "epoch", "--aux-variant", "epoch",
                                              *tr]))
    return J


def make_tuning_root(ds, group, c, info):
    troot = os.path.join(RS, "tuning_roots", f"{ds}_{group}")
    p = os.path.join(troot, "tuning", ds, "selected.json")
    if os.path.exists(p):
        return troot
    src = os.path.join(OLD, "tuning", ds, "selected.json")
    s = rj(src)
    if group.startswith("ours"):
        s["beta"][group[5:]] = c["beta"]
    else:
        s["fl"][group] = dict(s["fl"][group], lr=c["lr"], **({"mu": c["mu"]} if group == "fedprox" else {}))
    s["stability_selection"] = {
        "rule": "R1 (seed 100 n5 dir0.5: finite train loss and val logits in every round/epoch, every owner; ranking by "
                "original validation score + original tie rule) then R2 (seed 101 n10 dir0.1: finite in every round/epoch; "
                "completion only, accuracy unused). Written by revision/scripts/server/stab/stab.py.",
        "group": group, "derived_from": "original tuning/" + ds + "/selected.json",
        "derived_from_sha256": __import__("hashlib").sha256(open(src, "rb").read()).hexdigest(),
        "only_changed_value": group, "original": info["original"], "selected": info["selected"],
        "trail": info["trail"], "written": now()}
    s["created"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(s, open(p, "w"), indent=1)
    return troot


def main():
    if not os.path.exists(os.path.join(FINAL, "splits")):
        shutil.copytree(os.path.join(OLD, "splits"), os.path.join(FINAL, "splits"))
    adopt()
    for dp in glob.glob(os.path.join(RS, "decided", "*.json")):   # restart: re-queue unfinished actions
        info = rj(dp)
        if info.pop("actions_queued", None):
            json.dump(info, open(dp, "w"), indent=1, default=str)
    queue = []   # pending main jobs: (prio, jid, cmd, out_root, status_path, log_path)
    queued = set()
    while True:
        reap()
        summary = {}
        for ds, group in GROUPS:
            dp = os.path.join(RS, "decided", f"{ds}_{group}.json")
            if os.path.exists(dp):
                summary[f"{ds}.{group}"] = rj(dp)
                info = summary[f"{ds}.{group}"]
            else:
                info, c = evaluate_group(ds, group)
                summary[f"{ds}.{group}"] = info
                if info["state"] == "decided":
                    info["candidate"] = c
                    json.dump(info, open(dp, "w"), indent=1, default=str)
                    event("decided", ds, group, info["original"], "->", info["selected"],
                          "CHANGED" if info["changed"] else "unchanged")
                elif info["state"].startswith("FAILED"):
                    json.dump(info, open(dp, "w"), indent=1, default=str)
                    event("FAILED", ds, group, info["state"])
            # actions
            if info.get("state") != "decided" or info.get("actions_queued"):
                continue
            ftune = os.path.join(OLDPARTS, f"final.tune.{ds}.status")
            if not (os.path.exists(ftune) and open(ftune).read().strip() == "0"):
                continue
            c = info["candidate"]
            if info["changed"]:
                troot = make_tuning_root(ds, group, c, info)
                for jid, cmd in main_jobs(ds, group, FINAL, troot):
                    queue.append((EST[ds], "new." + jid, cmd, FINAL, os.path.join(LOGS, "new." + jid + ".status"),
                                  os.path.join(LOGS, "new." + jid + ".log")))
            elif ds == "svhn" and group in ("fedavg", "fedprox", "scaffold"):
                for jid, cmd in main_jobs(ds, group, OLD, None):
                    sp = os.path.join(OLDPARTS, jid + ".status")
                    if os.path.exists(sp) and open(sp).read().strip() not in ("HOLD",):
                        continue  # already run by the scheduler
                    queue.append((EST[ds], jid, cmd, OLD, sp, os.path.join(OLDPARTS, jid + ".log")))
            info["actions_queued"] = now()
            json.dump(info, open(dp, "w"), indent=1, default=str)
            event("queued", ds, group, "changed" if info["changed"] else "unchanged")
        # main queue
        queue.sort(key=lambda q: -q[0])
        MAXM = maxmain()
        nmain = sum(1 for j in running if not j.startswith(("r1.", "r2.", "ext.")))
        rest = []
        for q in queue:
            prio, jid, cmd, root, sp, lp = q
            if os.path.exists(sp) and open(sp).read().strip() == "0":
                continue
            if nmain < MAXM and jid not in running:
                launch(jid, cmd, root, status_path=sp, log_path=lp)
                nmain += 1
            elif jid not in running:
                rest.append(q)
        queue = rest
        with open(os.path.join(RS, "state.txt"), "w") as f:
            f.write(f"{now()}  running {len(running)} (main {nmain}/{MAXM})  queued {len(queue)}\n")
            for k, v in summary.items():
                f.write(f"{k:22s} {v.get('state')}" + (f"  {v.get('original')} -> {v.get('selected')}"
                                                       if v.get('state') == 'decided' else "") + "\n")
                for t in v.get("trail", []):
                    f.write(f"      {t['candidate']:26s} val {t['seed100_val']}  R1={t.get('R1')} ({t.get('R1_note')})"
                            f"  R2={t.get('R2', '-')} ({t.get('R2_note', '')})\n")
            for jid, (pr, sp, g, t0) in sorted(running.items()):
                f.write(f"  RUN gpu{g} {jid} {(time.time() - t0) / 60:.0f}min\n")
        json.dump(summary, open(os.path.join(RS, "stability_selection.json"), "w"), indent=1, default=str)
        all_final = all(v.get("state", "").startswith("FAILED") or v.get("actions_queued") for v in summary.values())
        if all_final and not running and not queue:
            break
        time.sleep(30)
    event("driver finished")


if __name__ == "__main__":
    main()
