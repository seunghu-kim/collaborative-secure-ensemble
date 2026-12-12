# Revision experiments (Information Sciences, "Collaborative Inference with a Secure Ensemble")

Python package `cse_rev` (splits, training, plaintext evaluation, query export, plaintext–HE comparison)
and Go runners (`cnn/<ds>/go_inference/cmd/revrun`, `logistic_regression/go_inference/cmd/revrun_lr`)
for the encrypted-share protocol. Shared Go measurement code: `pkg/revexp`.

Plaintext experiments run on a GPU server; the outputs are copied to the Mac, where the HE runs read them.
Outputs (`revision/outputs/`, `revision/data/`) are not in the repository.

## 1. Server setup

```bash
git clone --recurse-submodules -b <branch> https://github.com/seunghu-kim/collaborative-secure-ensemble.git cse
cd cse && git checkout <commit>            # the exact commit announced for the run
git submodule update --init --recursive    # snu-mghe at the SHA recorded by this commit
git submodule status                       # must print the SHA without a leading '+'

conda create -y -n cse python=3.10 && conda activate cse
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121   # CUDA build
pip install -r revision/requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
```

Environment used for the verified pipeline: Python 3.10.15, torch 2.5.1, torchvision 0.20.1, numpy 1.26.4,
pandas 2.2.3, scipy 1.14.1; Go 1.23.4 (HE runners only, not needed on the GPU server).

## 2. Paths

Everything is configured by two variables (or `--data-root` / `--out-root`); nothing depends on the
machine that produced the code:

```bash
export CSE_DATA_ROOT=/data/cse_datasets     # torchvision layout; created by --download on first use
export CSE_OUT_ROOT=/data/cse_outputs       # all outputs
```

`CSE_DATA_ROOT` holds `MNIST/`, `FashionMNIST/`, `cifar-10-batches-py/`, `svhn/{train,test}_32x32.mat`.
The `splits` stage downloads missing files. Inside `CSE_OUT_ROOT` every file refers to others by
relative paths, so the whole folder can be moved to another machine.

## 3. Pipeline (server)

All stages go through `revision/scripts/server_run.sh`. It writes `$CSE_OUT_ROOT/logs/<stage>_<dataset>.log`
and `.status` (exit code), creating the folder itself. At the end it prints one line per job and names
each failed job with its log. Every stage can be re-run: finished runs are skipped after their config
fingerprint and training-code hash are checked, and a changed configuration stops with an error instead
of reusing old checkpoints.

GPU assignment: `GPUS="0"` (default) runs the datasets one after another on GPU 0.
`GPUS="0 1 2 3"` gives dataset i (order mnist, fmnist, svhn, cifar10) to `GPUS[i mod 4]`, with
`CUDA_VISIBLE_DEVICES` set per job.

```bash
cd cse
S=revision/scripts/server_run.sh

$S splits                     # 1. seeds 0 1 2 x 36 conditions + tuning split (n5 dir0.5 seed 100); no test set
GPUS="0" $S check mnist       # 2. CUDA smoke test (1 epoch, 300 samples/owner) -> $CSE_OUT_ROOT/_cuda_check
GPUS="0 1 2 3" $S tune        # 3. validation-only tuning -> $CSE_OUT_ROOT/tuning/<ds>/selected.json
GPUS="0 1 2 3" $S main        # 4. 36 conditions x seeds 0 1 2, six methods, tuned values fixed
GPUS="0 1 2 3" $S ablation    # 5. n10 dir0.1: CE, CE+ER, BS, BS+ER (BS+ER reused from main)
GPUS="0" $S aux               # 6. auxiliary: SVHN n10 dir0.1 FedAvg/FedProx with 1 local epoch per owner
$S post                       # 7. evaluate, 7-of-10 dropout, R2-2 aggregation rules, aggregate
$S pack                       # 8. tar.gz of $CSE_OUT_ROOT next to it
```

The underlying commands (run from `revision/`), for single conditions or reruns:

```bash
python -m cse_rev.run --splits-only --datasets mnist fmnist svhn cifar10 --ns 2 5 10 \
    --partitions balanced dir0.5 dir0.1 --seeds 0 1 2 --download
python -m cse_rev.run --phase tune --device cuda --datasets mnist \
    --methods ours fedavg fedprox scaffold --losses bs_er ce_er
python -m cse_rev.run --device cuda --datasets mnist --seeds 0 1 2 \
    --methods ours fedavg fedprox scaffold ideal --losses bs_er
python -m cse_rev.run --device cuda --datasets cifar10 --ns 10 --partitions dir0.1 --seeds 1 --methods fedavg  # one condition
```

Protocol fixed by these defaults:
- **Tuning** (`--phase tune`): n=5, Dirichlet α=0.5, seed 100, validation only; the test set is not loaded.
  - Ours β grid for BS+ER and CE+ER: {0.05, 0.1, 0.2, 0.5, 1, 2}.
  - Client lr grid: NN1/NN2 {0.003, 0.01, 0.03, 0.1}; NN3 {1e-4, 3e-4, 1e-3, 3e-3}.
  - FedProx: lr × μ joint grid, μ ∈ {0.001, 0.01, 0.1, 1}.
  - Selection: highest validation accuracy; ties go to the first candidate in the grid; non-finite
    candidates are skipped; if every candidate diverges the run is recorded as failed.
- **Main** (`--hparams tuned`, default): reads `tuning/<ds>/selected.json` and fixes the values for the
  9 conditions of the dataset.
  - Only the validation-selected model is evaluated on the official full test set.
  - Ours = sum of owner logits. Local Avg = mean of the per-owner test accuracies.
  - Ideal is trained on the whole non-validation training data.
- **FL**: plain SGD, batch 32, rounds = Ours epochs (30/50/100/100), all owners every round.
  - FedAvg, FedProx and SCAFFOLD all take a common K = round(mean_k ceil(c·n_k/32)) local steps per
    round, where c = 2 with augmentation (SVHN, CIFAR-10).
  - SCAFFOLD follows Karimireddy et al. 2020, Algorithm 1, option II: uniform server average,
    c += (1/N) Σ Δc_i.
- **Auxiliary** (`aux`): FedAvg/FedProx with one local epoch per owner; tags `fedavg__epoch`,
  `fedprox__epoch`; reported only in `results/aux_summary.csv`.

## 4. Outputs and provenance

```
$CSE_OUT_ROOT/splits/<ds>/seed<s>/{val.json, n<n>_<partition>.json}   indices, class counts, sha256
$CSE_OUT_ROOT/tuning/<ds>/selected.json                               selected values + every candidate
$CSE_OUT_ROOT/runs/<ds>/n<n>_<part>/seed<s>/<tag>/                    meta.json, metrics.json, history*.csv,
                                                                      owner<k>.pt / model.pt, go/*.json,
                                                                      test_logits.npy (Ours)
$CSE_OUT_ROOT/results/   main_raw.csv, main_summary.csv (mean ± sample SD), completeness.csv,
                         ablation_summary.csv, budget.csv, dropout_*.csv, aggrules_*.csv, aux_summary.csv
$CSE_OUT_ROOT/logs/      <stage>_<ds>.log/.status, invocations.jsonl
```

Each `meta.json` records:
- the repository commit, branch and dirty flag, and the submodule SHA;
- the training-code sha256 and the config fingerprint;
- argv, host, python/torch/CUDA versions and device;
- the split and validation sha256 and the tuning-file sha256;
- the checkpoint sha256 (`.pt` and Go JSON) and the full training budget.

`logs/invocations.jsonl` holds one line per command.
`results/completeness.csv` must show `ok=True` for every condition × method, with three distinct seeds.

## 5. To the Mac

```bash
# server
revision/scripts/server_run.sh pack          # prints .../cse_outputs_<date>.tar.gz
# Mac
scp server:/data/cse_outputs_<date>.tar.gz . && tar xzf cse_outputs_<date>.tar.gz
export CSE_OUT_ROOT=$PWD/cse_outputs CSE_DATA_ROOT=<mac data root>
cd <repo>/revision && python -m cse_rev.evaluate      # re-check stored accuracies on this machine
python -m cse_rev.aggregate
```

## 6. HE runs (Mac)

```bash
cd <repo>; BIN=$HOME/cse_bin; mkdir -p $BIN
for DS in mnist fmnist svhn cifar10; do (cd cnn/$DS/go_inference && go build -o $BIN/revrun_$DS ./cmd/revrun); done
(cd revision && python -m cse_rev.he_queries indices --seed 0 && \
  for DS in mnist fmnist svhn cifar10; do python -m cse_rev.he_queries export --dataset $DS --seed 0 --k 1000; done)
# day-sized, resumable: Ours seed-0 checkpoints of the 9 conditions, the same first-200 test indices
O=$CSE_OUT_ROOT BIN=$BIN K=200 PY=python revision/scripts/he_batch.sh mnist <profile> <flooding> 22
```

Several machines (`revision/scripts/he_plan.py`; every machine runs the same commit from a clean checkout, with the
same HE bundles and the same `he/indices` + `he/queries` files):

```bash
# conditions file: profile and exact sigma^2 per condition (null = undecided -> NOT READY, no command)
python revision/scripts/he_plan.py plan --conditions C.json --servers srv1,srv2 --out-root $CSE_OUT_ROOT --out plan.json
python revision/scripts/he_plan.py commands --plan plan.json --machine srv1 --dry-run > dry.sh   # then without --dry-run
O=$CSE_OUT_ROOT BIN=$BIN PY=python bash dry.sh
# copy each machine's $O/he/runs/main to collect/<machine>/, then
python revision/scripts/he_plan.py aggregate --plan plan.json --collect collect --out agg
```

Build the runners on each machine for its own OS/arch (`go build` uses the host's GOOS/GOARCH), e.g.
`cd cnn/<ds>/go_inference && go build -o $BIN/revrun_<ds> ./cmd/revrun` on macOS/arm64 and on Linux/amd64.
Calibration tools (pre-flooding error B_obs on validation inputs): `cmd/nn2diag` (F-MNIST), `cmd/nn3diag`
(SVHN, CIFAR-10 NN3/NN3Res), `cmd/floodpilot --mode layers` (MNIST, summary `revision/scripts/flood_pilot_summary.py`);
plaintext reference for validation runs: `revision/scripts/val_plain_logits.py`.

GPU-server helpers around `server_run.sh` (`revision/scripts/server/`, paths in `env.example.sh`):
`sched/scheduler.py` (parallel single-condition calls, then the official stage pass), `stab/stab.py` (R1/R2
stability rule, reruns, main runs of changed groups), `audit/stability_audit.py`, `final/assemble_final_root.py`,
`final/post_and_pack.sh`, `final/stability_summary.py`, `final/verify_final_root.py` (read-only checks),
`he/make_he_bundles.sh` (HE input bundles).

## 7. Tests

```bash
cd revision && python -m pytest -q tests        # or: python tests/test_scaffold.py  (SCAFFOLD option II / FedAvg checks)
PYN=python revision/scripts/test_he_batch.sh <MNIST n=2 go checkpoint dir>   # HE batch runner (no inference)
revision/scripts/test_he_plan.sh <MNIST n=2 go checkpoint dir>               # multi-machine plan / dry run / aggregation
(cd cnn/cifar10/go_inference && go test ./common ./server -run 'TestExactScales|TestCheckModelProfile|TestForEachBounded')
```

## 8. HE profiles, flooding, NN3Res and parallel owner evaluation

Profiles and owner flooding (`revision/he_profiles.json`): N15-D100 (MNIST, b = 25), N15-D81-P45 (F-MNIST, b = 27),
N16-D80 (SVHN, CIFAR-10 NN3, b = 22), N16-R24A (CIFAR-10 NN3Res, b = 22); q = 200, kappa = 40,
sigma^2 = 200 * 2^(80 + 2b), passed as `--flooding exact-sigma2:<sigma^2>`. b is derived from pre-flooding
diagnostics on validation inputs with fresh keys (`cmd/nn3diag --modes E`, `cmd/floodpilot --mode layers`):

```bash
python revision/scripts/flooding_from_bobs.py --floor <floor of the profile> <nn3diag out dir> ...  # b, exact sigma^2
(cd cnn/cifar10/go_inference && go run ./cmd/profileinfo --keysizes N16-D80 N16-R24A) > params.json  # primes, gadget, key sizes
sage -python revision/scripts/security_estimate.sage.py params.json security.json --estimator <lattice-estimator>
```

NN3Res (CIFAR-10): NN3 + one residual block h + conv1x1_b(x^2(conv1x1_a(h))) after the second x^2
(`cse_rev.models.NN3Res`). The HE block keeps the 128x8x8 slot layout (channel-diagonal 1x1 convolutions with an
8x16 baby-step/giant-step schedule on the existing rotation keys, residual weights encrypted at their level of use,
skip branch aligned to the exact scale) and needs the N16-R24A profile (13 rescale pairs).

```bash
python revision/scripts/train_nn3res.py --out-root $CSE_OUT_ROOT \
    --nn3-run $CSE_OUT_ROOT/runs/cifar10/n2_balanced/seed0/ours_bs_er_b0.05            # -> .../nn3res_bs_er_b0.05
revrun_cifar10 --model nn3res --profile N16-R24A --flooding exact-sigma2:<sigma^2 of N16-R24A> \
    --encode big256 --scale exact --release-eval-keys --key-mode setup --ckpt-dir <nn3res go dir> --n 2 ...
python revision/scripts/val_plain_logits.py cifar10 <queries.csv> <go ckpt dir> <n> <indices> <run dir>
```

CIFAR-10 runner options (recorded in the manifest as `app_options`; defaults reproduce the published path):

| option | default | meaning |
|---|---|---|
| `--model nn3\|nn3res` | nn3 | model; checked against the checkpoints (res_params) and the profile |
| `--workers W` | 1 | owners evaluated concurrently by the CSP within one query (W > 1 needs `--encode big256 --scale exact`) |
| `--verify-sequential` | off | diagnostic (W > 1): also evaluate sequentially; compares the encrypted owner sums coefficient by coefficient |
| `--csp-memory published\|lean` | published | lean: record store without gob message buffers, rotation-key continuations appended, model read back one ciphertext at a time, freed memory returned to the OS after each owner |
| `--drop-page-cache` | off | Linux: drop the page cache of the CSP store files |

Per query, `samples.jsonl` holds `csp.parallel`: workers, `csp_wall_ms` (first model/key loading -> encrypted owner
sum; real elapsed time), `first_eval_start_to_owner_sum_ms`, the sums of the owners' loading and evaluation times,
the per-owner schedule and, with `--verify-sequential`, the comparison. `csp.inference_total_ms`,
`model_load_per_owner_ms` and `inference_per_owner_ms` keep their published meaning. Each manifest records
`code_version.binary_sha256` and the binary's VCS stamp; `provenance` is `consistent` only for a binary built from
the clean commit of `--repo-root`. Communication per condition: `revision/scripts/comm_summary.py <run dirs>`;
per-run costs: `revision/scripts/cost_summary.py <run dir>`. Memory diagnostics (off by default):
`CSE_MEMPROBE=<file.jsonl>` and `CSE_HEAPPROF=<dir>` for `revrun` / `nn3diag` (CIFAR-10).
