"""DAG job runner for the formal plaintext/FL pipeline on the GPU server.

Each stage of revision/scripts/server_run.sh is split into independent `cse_rev.run` calls (one candidate grid /
one condition x method per process, exactly the arguments server_run.sh would use, restricted by
--seeds/--ns/--partitions/--methods/--losses/--beta-grid), followed by the official `server_run.sh <stage> <ds>`
pass, which re-checks every run (fingerprint + code hash), skips finished ones and writes
$CSE_OUT_ROOT/logs/<stage>_<ds>.{log,status}. No training option differs from server_run.sh; no EXTRA.

Gates (provenance): main/ablation/aux of a dataset start only after its final `server_run.sh tune <ds>` pass,
so every main-phase run records the same tuning-file sha256. tune is never re-run after that.
Ideal does not use tuned values (fixed local config) and only needs selected.json to exist.

Resumable: a job whose status file holds 0 is skipped. Failed jobs are NOT retried automatically.
A dataset is enabled by the file  <SCHED>/enable_<ds>.

Environment: CSE_OUT_ROOT (original output root), REPO (repository), CSE_SCHED_DIR (= <SCHED>: enable_<ds>,
state.txt, events.tsv), SLOTS (concurrent processes, default 28). Two GPUs (0, 1).
stab/stab.py reads the status files written here (<out>/logs/parts/*.status).
"""
import json, os, subprocess, sys, time

SCHED = os.environ["CSE_SCHED_DIR"]
OUT = os.environ["CSE_OUT_ROOT"]
REPO = os.environ["REPO"]
S = os.path.join(REPO, "revision", "scripts", "server_run.sh")
PARTS = os.path.join(OUT, "logs", "parts")
SLOTS = int(os.environ.get("SLOTS", "28"))
GPUS = [0, 1]
os.makedirs(PARTS, exist_ok=True)

DSS = ["mnist", "fmnist", "svhn", "cifar10"]
EPOCHS = {"mnist": 30, "fmnist": 50, "svhn": 100, "cifar10": 100}
# measured single-process seconds per Ours epoch (all owners) / FL round (all owners); cifar10 provisional
UNIT = {"mnist": dict(ours=1.4, fedavg=3.7, fedprox=6.6, scaffold=4.3),
        "fmnist": dict(ours=1.9, fedavg=5.0, fedprox=8.7, scaffold=5.5),
        "svhn": dict(ours=26.2, fedavg=33.7, fedprox=42.3, scaffold=32.1),
        "cifar10": dict(ours=18.0, fedavg=23.0, fedprox=29.0, scaffold=22.0)}
BETAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
NS, PARTS_ = [2, 5, 10], ["balanced", "dir0.5", "dir0.1"]
SEEDS = [0, 1, 2]


def run_cmd(ds, *args):
    return ["python", "-m", "cse_rev.run", "--device", "cuda", "--datasets", ds, *map(str, args)]


def jobs_for(ds):
    U, E = UNIT[ds], EPOCHS[ds]
    J = []
    def add(jid, cmd, deps, est, prio=0, kind="part"):
        J.append(dict(id=jid, ds=ds, cmd=cmd, deps=deps, est=est, prio=prio, kind=kind))
    # ---- tune parts (n5 dir0.5 seed100), same grids as server_run.sh tune
    tparts = []
    for loss in ("bs_er", "ce_er"):
        for b in BETAS:
            jid = f"tune.{ds}.ours.{loss}.b{b:g}"
            add(jid, run_cmd(ds, "--phase", "tune", "--methods", "ours", "--losses", loss, "--beta-grid", b), [], U["ours"] * E)
            tparts.append(jid)
    for alg, ncand in (("fedavg", 4), ("fedprox", 16), ("scaffold", 4)):
        jid = f"tune.{ds}.{alg}"
        add(jid, run_cmd(ds, "--phase", "tune", "--methods", alg), [], U[alg] * E * ncand, prio=1 if alg == "fedprox" else 0)
        tparts.append(jid)
    add(f"final.tune.{ds}", ["STAGE", "tune"], tparts, 60, prio=9, kind="final")
    gate = [f"final.tune.{ds}"]
    # ---- main parts
    mparts = []
    for s in SEEDS:
        jid = f"main.{ds}.ideal.s{s}"   # Ideal: fixed local config, needs selected.json to exist only
        add(jid, run_cmd(ds, "--seeds", s, "--methods", "ideal", "--losses", "bs_er"), [f"tune.{ds}.ours.bs_er.b0.05"],
            U["ours"] * E)
        mparts.append(jid)
        for n in NS:
            for p in PARTS_:
                for m in ("ours", "fedavg", "fedprox", "scaffold"):
                    jid = f"main.{ds}.n{n}_{p}.s{s}.{m}"
                    add(jid, run_cmd(ds, "--seeds", s, "--ns", n, "--partitions", p, "--methods", m, "--losses", "bs_er"),
                        gate, U[m] * E)
                    mparts.append(jid)
    add(f"final.main.{ds}", ["STAGE", "main"], mparts, 120, prio=9, kind="final")
    # ---- ablation parts (n10 dir0.1): CE, CE+ER, BS; BS+ER comes from main
    aparts = []
    for s in SEEDS:
        for loss in ("ce", "ce_er", "bs"):
            jid = f"abl.{ds}.s{s}.{loss}"
            add(jid, run_cmd(ds, "--ns", 10, "--partitions", "dir0.1", "--seeds", s, "--methods", "ours", "--losses", loss),
                gate, U["ours"] * E)
            aparts.append(jid)
    add(f"final.ablation.{ds}", ["STAGE", "ablation"], aparts + [f"final.main.{ds}"], 60, prio=9, kind="final")
    # ---- aux (SVHN only): FedAvg / FedProx with one local epoch per owner
    if ds == "svhn":
        xparts = []
        for s in SEEDS:
            for m in ("fedavg", "fedprox"):
                jid = f"aux.{ds}.s{s}.{m}"
                add(jid, run_cmd(ds, "--ns", 10, "--partitions", "dir0.1", "--seeds", s, "--methods", m,
                                 "--fl-local-steps-default", "epoch", "--aux-variant", "epoch"), gate, U[m] * E)
                xparts.append(jid)
        add(f"final.aux.{ds}", ["STAGE", "aux"], xparts, 60, prio=9, kind="final")
    return J


def status(jid):
    p = os.path.join(PARTS, jid + ".status")
    return open(p).read().strip() if os.path.exists(p) else None


def valid_selected(ds):
    p = os.path.join(OUT, "tuning", ds, "selected.json")
    if not os.path.exists(p):
        return
    try:
        json.load(open(p))
    except Exception:
        os.rename(p, p + ".corrupt")


def main():
    all_jobs = {j["id"]: j for ds in DSS for j in jobs_for(ds)}
    running = {}  # jid -> (Popen, gpu, t0)
    t_start = time.time()
    while True:
        enabled = {ds for ds in DSS if os.path.exists(os.path.join(SCHED, f"enable_{ds}"))}
        # reap
        for jid, (pr, g, t0) in list(running.items()):
            rc = pr.poll()
            if rc is not None:
                with open(os.path.join(PARTS, jid + ".status"), "w") as f:
                    f.write(str(rc))
                with open(os.path.join(SCHED, "events.tsv"), "a") as f:
                    f.write(f"{time.strftime('%F %T')}\tend\t{jid}\tgpu{g}\trc={rc}\t{time.time() - t0:.0f}s\n")
                del running[jid]
        done = {j for j in all_jobs if status(j) == "0"}
        failed = {j for j in all_jobs if status(j) not in (None, "0") and j not in running}
        ready = [j for j in all_jobs.values() if j["ds"] in enabled and j["id"] not in done and j["id"] not in failed
                 and j["id"] not in running and all(d in done for d in j["deps"])]
        ready.sort(key=lambda j: (-j["prio"], -j["est"]))
        # finals of the same dataset+stage must not overlap anything writing to that stage: deps guarantee it
        for j in ready:
            if len(running) >= SLOTS and j["kind"] != "final":
                break
            load = {g: sum(1 for _, gg, _ in running.values() if gg == g) for g in GPUS}
            g = min(GPUS, key=lambda x: load[x])
            env = dict(os.environ, OMP_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0")
            log = open(os.path.join(PARTS, j["id"] + ".log"), "w")
            if j["cmd"][0] == "STAGE":
                if j["cmd"][1] == "tune":
                    valid_selected(j["ds"])
                env["GPUS"] = str(g)
                cmd = ["bash", S, j["cmd"][1], j["ds"]]
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                cmd = j["cmd"]
            pr = subprocess.Popen(cmd, cwd=os.path.join(REPO, "revision"), env=env, stdout=log, stderr=subprocess.STDOUT)
            running[j["id"]] = (pr, g, time.time())
            with open(os.path.join(SCHED, "events.tsv"), "a") as f:
                f.write(f"{time.strftime('%F %T')}\tstart\t{j['id']}\tgpu{g}\test={j['est']:.0f}s\n")
        # state snapshot
        with open(os.path.join(SCHED, "state.txt"), "w") as f:
            tot = [j for j in all_jobs.values() if j["ds"] in enabled]
            f.write(f"{time.strftime('%F %T')} elapsed {(time.time() - t_start) / 3600:.2f}h  enabled={sorted(enabled)}\n")
            f.write(f"done {sum(1 for j in tot if j['id'] in done)}/{len(tot)}  running {len(running)}  "
                    f"failed {sorted(failed)}\n")
            for jid, (pr, g, t0) in sorted(running.items()):
                f.write(f"  RUN gpu{g} {jid} {(time.time() - t0) / 60:.0f}min\n")
        if not running and not ready and len(enabled) == len(DSS):
            break  # everything done, or only failed / blocked-by-failure work left
        time.sleep(20)
    print("scheduler finished", time.strftime("%F %T"))


if __name__ == "__main__":
    main()
