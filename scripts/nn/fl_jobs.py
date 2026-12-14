"""Run the neural-network FL baselines as independent single-run jobs on several GPUs.

  python scripts/nn/fl_jobs.py run    --out-root O [--gpus 0 1] [--slots 28] [--part main aux] [--datasets ...]
  python scripts/nn/fl_jobs.py status --out-root O

Jobs (one `python -m cnn.cse_nn.run` call each, Table A.1 values, common clipping rule C = --clip):
  main  4 datasets x n {2, 5, 10} x {balanced, dir0.5, dir0.1} x seeds {0, 1, 2} x {FedAvg, FedProx, SCAFFOLD}
        = 324 runs, common K local steps per round (tags fedavg / fedprox / scaffold)
  aux   SVHN n=10 dir0.1 x seeds {0, 1, 2} x {FedAvg, FedProx, SCAFFOLD} = 9 runs, one local epoch per owner
        (tags <method>__epoch; SCAFFOLD uses each owner's own K_i)
The splits must already exist under O/splits (the same files as the Ours runs); nothing else is trained.

Per job: O/logs/jobs/<id>.log and <id>.status (exit code; 3 = stopped by a non-finite value, see
O/alerts/nonfinite.jsonl). Finished jobs (status 0) are skipped, so re-running resumes; a job whose run
directory already holds a finished run is skipped by cnn.cse_nn.run itself (config fingerprint + code hash).
Longest datasets are started first. GPUs get jobs round-robin, `--slots` processes in total.
"""
import argparse
import itertools
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ORDER = ["cifar10", "svhn", "fmnist", "mnist"]   # longest first
METHODS = ["fedavg", "fedprox", "scaffold"]


def jobs(parts, datasets, clip):
    out = []
    common = ["--hparams", "table-a1", "--fl-clip", str(clip)]
    if "main" in parts:
        for ds, n, p, s, m in itertools.product([d for d in ORDER if d in datasets], [2, 5, 10],
                                                ["balanced", "dir0.5", "dir0.1"], [0, 1, 2], METHODS):
            out.append((f"main_{ds}_n{n}_{p}_s{s}_{m}",
                        ["--datasets", ds, "--ns", str(n), "--partitions", p, "--seeds", str(s), "--methods", m] + common))
    if "aux" in parts and "svhn" in datasets:
        for s, m in itertools.product([0, 1, 2], METHODS):
            out.append((f"aux_svhn_n10_dir0.1_s{s}_{m}__epoch",
                        ["--datasets", "svhn", "--ns", "10", "--partitions", "dir0.1", "--seeds", str(s), "--methods", m,
                         "--fl-local-steps-default", "epoch", "--aux-variant", "epoch"] + common))
    return out


def status_of(d, jid):
    p = os.path.join(d, f"{jid}.status")
    return open(p).read().strip() if os.path.exists(p) else None


def cmd_status(a):
    d = os.path.join(a.out_root, "logs", "jobs")
    js = jobs(a.part, a.datasets, a.clip)
    st = {}
    for jid, _ in js:
        st.setdefault(status_of(d, jid) or "pending", []).append(jid)
    for k in sorted(st, key=str):
        print(f"{k:>8}: {len(st[k])}" + ("" if k in ("0", "pending", "running") else f"  {st[k]}"))
    p = os.path.join(a.out_root, "alerts", "nonfinite.jsonl")
    if os.path.exists(p):
        print("NONFINITE:", open(p).read().strip())


def cmd_run(a):
    if not os.path.isdir(os.path.join(a.out_root, "splits")):
        sys.exit(f"{a.out_root}/splits not found: copy the Ours splits first")
    d = os.path.join(a.out_root, "logs", "jobs")
    os.makedirs(d, exist_ok=True)
    todo = [(j, args) for j, args in jobs(a.part, a.datasets, a.clip) if status_of(d, j) != "0"]
    print(f"{len(todo)} jobs to run, {a.slots} slots on GPUs {a.gpus}", flush=True)
    env0 = dict(os.environ, CSE_OUT_ROOT=a.out_root, OMP_NUM_THREADS="1", NVIDIA_TF32_OVERRIDE="0")
    running, gi = {}, 0
    while todo or running:
        while todo and len(running) < a.slots:
            jid, args = todo.pop(0)
            g = a.gpus[gi % len(a.gpus)]; gi += 1
            with open(os.path.join(d, f"{jid}.status"), "w") as f:
                f.write("running")
            log = open(os.path.join(d, f"{jid}.log"), "w")
            pr = subprocess.Popen([sys.executable, "-m", "cnn.cse_nn.run", "--device", "cuda", "--out-root", a.out_root]
                                  + args, cwd=REPO, env=dict(env0, CUDA_VISIBLE_DEVICES=str(g)), stdout=log,
                                  stderr=subprocess.STDOUT)
            running[jid] = (pr, log, time.time(), g)
            print(f"[{time.strftime('%F %T')}] start {jid} on GPU {g}", flush=True)
        time.sleep(5)
        for jid in list(running):
            pr, log, t0, g = running[jid]
            rc = pr.poll()
            if rc is None:
                continue
            log.close()
            with open(os.path.join(d, f"{jid}.status"), "w") as f:
                f.write(str(rc))
            tag = {0: "ok", 3: "NONFINITE"}.get(rc, "FAILED")
            print(f"[{time.strftime('%F %T')}] {tag} {jid} exit {rc} ({time.time() - t0:.0f}s)", flush=True)
            del running[jid]
    print("all jobs finished", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--gpus", nargs="+", default=["0"])
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--part", nargs="+", default=["main", "aux"], choices=["main", "aux"])
    ap.add_argument("--datasets", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--clip", type=float, default=1.0)
    a = ap.parse_args()
    a.out_root = os.path.abspath(a.out_root)
    {"run": cmd_run, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
