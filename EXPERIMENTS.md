# Experiments (Information Sciences, "Collaborative Inference with a Secure Ensemble")

Python packages, all run from the repository root:
`cnn/cse_nn` (neural-network splits, training, plaintext evaluation, query export, plaintext–HE comparison),
`baseline/cse_fl` (FedAvg / FedProx / SCAFFOLD) and `cse_common` (paths and provenance shared by all of them)
and Go runners (`cnn/<ds>/go_inference/cmd/infer`, `logistic_regression/go_inference/cmd/infer_lr`)
for the encrypted-share protocol. Shared Go measurement code: `pkg/measure`.

Plaintext experiments run on a GPU server; the outputs are copied to the Mac, where the HE runs read them.
Outputs and datasets (`$CSE_OUT_ROOT`, `$CSE_DATA_ROOT`; defaults `outputs/`, `data/` in the repository root,
ignored by git) are not in the repository.

## 1. Server setup

```bash
git clone --recurse-submodules -b <branch> https://github.com/seunghu-kim/collaborative-secure-ensemble.git cse
cd cse && git checkout <commit>            # the exact commit announced for the run
git submodule update --init --recursive    # snu-mghe at the SHA recorded by this commit
git submodule status                       # must print the SHA without a leading '+'

conda create -y -n cse python=3.10 && conda activate cse
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121   # CUDA build
pip install -r requirements.txt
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

All stages go through `scripts/nn/server_run.sh`. It writes `$CSE_OUT_ROOT/logs/<stage>_<dataset>.log`
and `.status` (exit code), creating the folder itself. At the end it prints one line per job and names
each failed job with its log. Every stage can be re-run: finished runs are skipped after their config
fingerprint and training-code hash are checked, and a changed configuration stops with an error instead
of reusing old checkpoints.

GPU assignment: `GPUS="0"` (default) runs the datasets one after another on GPU 0.
`GPUS="0 1 2 3"` gives dataset i (order mnist, fmnist, svhn, cifar10) to `GPUS[i mod 4]`, with
`CUDA_VISIBLE_DEVICES` set per job.

```bash
cd cse
S=scripts/nn/server_run.sh

$S splits                     # 1. seeds 0 1 2 x 36 conditions + tuning split (n5 dir0.5 seed 100); no test set
GPUS="0" $S check mnist       # 2. CUDA smoke test (1 epoch, 300 samples/owner) -> $CSE_OUT_ROOT/_cuda_check
GPUS="0 1 2 3" $S tune        # 3. validation-only tuning -> $CSE_OUT_ROOT/tuning/<ds>/selected.json
GPUS="0 1 2 3" $S main        # 4. 36 conditions x seeds 0 1 2, six methods, tuned values fixed
GPUS="0 1 2 3" $S ablation    # 5. n10 dir0.1: CE, CE+ER, BS, BS+ER (BS+ER reused from main)
GPUS="0" $S aux               # 6. auxiliary: SVHN n10 dir0.1 FedAvg/FedProx/SCAFFOLD, 1 local epoch per owner
GPUS="0 1" $S fl              #    FL baselines only (Table A.1, clipping C = 1.0), no tuning / Ours / Ideal
$S post                       # 7. evaluate, 7-of-10 dropout, aggregation rules, aggregate
$S pack                       # 8. tar.gz of $CSE_OUT_ROOT next to it
```

The underlying commands (run from the repository root), for single conditions or reruns:

```bash
python -m cnn.cse_nn.run --splits-only --datasets mnist fmnist svhn cifar10 --ns 2 5 10 \
    --partitions balanced dir0.5 dir0.1 --seeds 0 1 2 --download
python -m cnn.cse_nn.run --phase tune --device cuda --datasets mnist \
    --methods ours fedavg fedprox scaffold --losses bs_er ce_er
python -m cnn.cse_nn.run --device cuda --datasets mnist --seeds 0 1 2 \
    --methods ours fedavg fedprox scaffold ideal --losses bs_er
python -m cnn.cse_nn.run --device cuda --datasets cifar10 --ns 10 --partitions dir0.1 --seeds 1 --methods fedavg  # one condition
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
- **FL** (`baseline/cse_fl/nn_fl.py`): plain SGD (momentum 0, weight decay 0), CE, batch 32, rounds = Ours epochs
  (30/50/100/100), all owners every round; the round with the best validation accuracy is evaluated on test.
  - FedAvg, FedProx and SCAFFOLD all take a common K = round(mean_k ceil(c·n_k/32)) local steps per
    round, where c = 2 with augmentation (SVHN, CIFAR-10).
  - FedAvg / FedProx: sample-weighted server average. SCAFFOLD follows Karimireddy et al. 2020, Algorithm 1,
    option II: uniform server average, c += (1/N) Σ Δc_i, c_i⁺ = c_i − c + (x − y_i)/(K_i η) with K_i the
    owner's actual local steps and x − y_i its actual model change.
  - `--fl-clip C` (stage `fl`, `aux`: C = 1.0): at every local step the full update direction (CE gradient +
    FedProx proximal gradient, or + SCAFFOLD's −c_i + c) is rescaled once, g ← g / max(1, ‖g‖₂/C), then
    w ← w − η g (`baseline/cse_fl/clip.py`); the server aggregation is not clipped. Clipped and total step counts
    are stored in each run's `meta.json` (`budget.clipped_steps_*`, `budget.local_steps_total`).
  - Any NaN/Inf in a loss, gradient, parameter, control variate or validation logit stops the run: `meta.json`
    status `failed` with `nonfinite` (what, round, owner, local step), a line in `alerts/nonfinite.jsonl`, exit 3.
    No earlier checkpoint is used instead.
  - `--hparams table-a1`: the fixed values of Table A.1 (`TABLE_A1` in `nn_fl.py`), FL methods only.
- **FL only** (`fl`): the 324 FL runs (36 conditions × 3 seeds × 3 methods) with Table A.1 and C = 1.0, without
  tuning, Ours or Ideal. `python scripts/nn/fl_jobs.py run --out-root O --gpus 0 1 --slots 28` runs the same
  324 + 9 auxiliary runs as single-run jobs (resumable; `status` prints the progress).
- **Auxiliary** (`aux`): SVHN n=10 Dir 0.1, FedAvg/FedProx/SCAFFOLD with one local epoch per owner, Table A.1,
  C = 1.0; tags `<method>__epoch`; reported only in `results/aux_summary.csv`.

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
scripts/nn/server_run.sh pack          # prints .../cse_outputs_<date>.tar.gz
# Mac
scp server:/data/cse_outputs_<date>.tar.gz . && tar xzf cse_outputs_<date>.tar.gz
export CSE_OUT_ROOT=$PWD/cse_outputs CSE_DATA_ROOT=<mac data root>
cd <repo> && python -m cnn.cse_nn.evaluate      # re-check stored accuracies on this machine
python -m cnn.cse_nn.aggregate
```

## 6. HE runs (Mac)

```bash
cd <repo>; BIN=$HOME/cse_bin; mkdir -p $BIN
for DS in mnist fmnist svhn cifar10; do (cd cnn/$DS/go_inference && go build -o $BIN/infer_$DS ./cmd/infer); done
(python -m cnn.cse_nn.he_queries indices --seed 0 && \
  for DS in mnist fmnist svhn cifar10; do python -m cnn.cse_nn.he_queries export --dataset $DS --seed 0 --k 1000; done)
# day-sized, resumable: Ours seed-0 checkpoints of the 9 conditions, the same first-200 test indices
O=$CSE_OUT_ROOT BIN=$BIN K=200 PY=python scripts/he/he_batch.sh mnist <profile> <flooding> 22
```

Several machines (`scripts/he/he_plan.py`; every machine runs the same commit from a clean checkout, with the
same HE bundles and the same `he/indices` + `he/queries` files):

```bash
# conditions file: profile and exact sigma^2 per condition (null = undecided -> NOT READY, no command)
python scripts/he/he_plan.py plan --conditions C.json --servers srv1,srv2 --out-root $CSE_OUT_ROOT --out plan.json
python scripts/he/he_plan.py commands --plan plan.json --machine srv1 --dry-run > dry.sh   # then without --dry-run
O=$CSE_OUT_ROOT BIN=$BIN PY=python bash dry.sh
# copy each machine's $O/he/runs/main to collect/<machine>/, then
python scripts/he/he_plan.py aggregate --plan plan.json --collect collect --out agg
```

Build the runners on each machine for its own OS/arch (`go build` uses the host's GOOS/GOARCH), e.g.
`cd cnn/<ds>/go_inference && go build -o $BIN/infer_<ds> ./cmd/infer` on macOS/arm64 and on Linux/amd64.
Calibration tools (pre-flooding error B_obs on validation inputs): `cmd/nn2diag` (F-MNIST), `cmd/nn3diag`
(SVHN, CIFAR-10 NN3/NN3Res), `cmd/floodpilot --mode layers` (MNIST, summary `scripts/he/flood_pilot_summary.py`);
plaintext reference for validation runs: `scripts/nn/val_plain_logits.py`.

GPU-server helpers around `server_run.sh` (`scripts/server/`, paths in `scripts/server/env.example.sh`):
`sched/scheduler.py` (parallel single-condition calls, then the official stage pass), `stab/stab.py` (R1/R2
stability rule, reruns, main runs of changed groups), `audit/stability_audit.py`, `final/assemble_final_root.py`,
`final/post_and_pack.sh`, `final/stability_summary.py`, `final/verify_final_root.py` (read-only checks),
`scripts/he/make_he_bundles.sh` (HE input bundles).

## 7. Tests

```bash
python -m pytest -q tests     # SCAFFOLD option II, FedAvg weights, clipping rule, K_i, non-finite stop
PYN=python scripts/he/test_he_batch.sh <MNIST n=2 go checkpoint dir>   # HE batch runner (no inference)
scripts/he/test_he_plan.sh <MNIST n=2 go checkpoint dir>               # multi-machine plan / dry run / aggregation
(cd cnn/cifar10/go_inference && go test ./common ./server -run 'TestExactScales|TestCheckModelProfile|TestForEachBounded')
```

## 8. HE profiles, flooding, NN3Res and parallel owner evaluation

Profiles and owner flooding (`cnn/he_profiles.json`): N15-D100 (MNIST, b = 25), N15-D81-P45 (F-MNIST, b = 27),
N16-D80 (SVHN, CIFAR-10 NN3, b = 22), N16-R24A (CIFAR-10 NN3Res, b = 22); q = 200, kappa = 40,
sigma^2 = 200 * 2^(80 + 2b), passed as `--flooding exact-sigma2:<sigma^2>`. b is derived from pre-flooding
diagnostics on validation inputs with fresh keys (`cmd/nn3diag --modes E`, `cmd/floodpilot --mode layers`):

```bash
python scripts/he/flooding_from_bobs.py --floor <floor of the profile> <nn3diag out dir> ...  # b, exact sigma^2
(cd cnn/cifar10/go_inference && go run ./cmd/profileinfo --keysizes N16-D80 N16-R24A) > params.json  # primes, gadget, key sizes
sage -python scripts/he/security_estimate.sage.py params.json security.json --estimator <lattice-estimator>
```

NN3Res (CIFAR-10): NN3 + one residual block h + conv1x1_b(x^2(conv1x1_a(h))) after the second x^2
(`cnn.cse_nn.models.NN3Res`). The HE block keeps the 128x8x8 slot layout (channel-diagonal 1x1 convolutions with an
8x16 baby-step/giant-step schedule on the existing rotation keys, residual weights encrypted at their level of use,
skip branch aligned to the exact scale) and needs the N16-R24A profile (13 rescale pairs).

```bash
python scripts/nn/train_nn3res.py --out-root $CSE_OUT_ROOT \
    --nn3-run $CSE_OUT_ROOT/runs/cifar10/n2_balanced/seed0/ours_bs_er_b0.05            # -> .../nn3res_bs_er_b0.05
infer_cifar10 --model nn3res --profile N16-R24A --flooding exact-sigma2:<sigma^2 of N16-R24A> \
    --encode big256 --scale exact --release-eval-keys --key-mode setup --ckpt-dir <nn3res go dir> --n 2 ...
python scripts/nn/val_plain_logits.py cifar10 <queries.csv> <go ckpt dir> <n> <indices> <run dir>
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
the clean commit of `--repo-root`. Communication per condition: `scripts/he/comm_summary.py <run dirs>`;
per-run costs: `scripts/he/cost_summary.py <run dir>`. Memory diagnostics (off by default):
`CSE_MEMPROBE=<file.jsonl>` and `CSE_HEAPPROF=<dir>` for `infer` / `nn3diag` (CIFAR-10).

## 9. Logistic regression: plaintext (server) and HE (Mac)

Plaintext (package `logistic_regression/cse_lr`, CPU):

```bash
python -m logistic_regression.cse_lr.run --out-root $LR --jobs 24        # 63 conditions x seeds 0-2: Ours (hard/soft/logit
                                                                         # votes), Local Avg, FedAvg, FedProx, SCAFFOLD
python -m logistic_regression.cse_lr.dropout --out-root $LR              # Table 4: 81 cells x 3 seeds x 10 trials
python -m logistic_regression.cse_lr.tables --out-root $LR               # $LR/tables: Table 3/4 CSVs, W/T/L, clipping, checks
python -m logistic_regression.cse_lr.export --out-root $LR --dest ENS    # the 189 Ours ensembles for the HE accuracy check
python -m logistic_regression.cse_lr.calib --dest VAL                    # validation batches (training rows) for diag_lr
```

- Fixed 80/20 split of `py_pretrain` (StandardScaler, `train_test_split(test_size=0.2, random_state=42)`); `data.py`
  checks it reproduces `go_inference/data/<ds>/<ds>_test.csv` bit for bit. Seeds 0-2 set the owner split
  (`splits.py`, legacy splitters with `random_state = seed`, persisted with sha256) and the training.
- Ours: one `LogisticRegression(max_iter=1000, random_state=seed)` per owner; votes of `py_pretrain/src/models/ensemble.py`
  (hard / soft / linear = logit soft). Table 3 reports Ours under each vote; the vote of the manuscript's Table 3 is not
  recorded in the code (both soft and logit are computed by the HE circuit).
- FL (`baseline/cse_fl/lr_fl.py`): recipe of `baseline/logistic` (100 rounds x 32 local epochs, lr 0.001, batch 32,
  FedProx mu 0.1 on the weights), common clipping C = 1 over the owner's local coordinates, SCAFFOLD option II with
  K_i; vertical owners never update (nor keep control variates on) features they do not hold. Final-round model,
  sigmoid > 0.5. Non-finite values stop the run (`alerts/nonfinite.jsonl`).
- Table 4 draws the online owners with `numpy default_rng([seed, n, rate%, trial, crc32(cell)])` (the legacy Go test
  used an unseeded generator).

HE, profile `LR-N15-D90` (package `logistic_regression/go_inference/exactlr`; legacy profile `runner` unchanged):

- N = 2^15; Q = 61-bit + 15 x 45-bit primes, P = 2 x 61-bit (log2 QP ~ 858); input and weights encoded with a 256-bit
  encoder at 2^75, intercept at 2^150; every constant multiplication is an integer multiplication followed by an exact
  division by chosen primes, with the scale tracked as an exact rational (mkckks' automatic rescale is bypassed);
  output at the exact public scale 2^90, level 2. Same models, packing, scalings (wdbc 25/50, hd 5/20, pima 5/20),
  degree-15 polynomial, votes and decision (> 0.5) as the legacy circuit.
- `cmd/diag_lr` (validation rows only, secret keys, no gRPC): e_eval, eps_i of the client-key Enc(0) masks, e_out
  measured directly at the exact output scale over all N coefficients (identity e_out = e_eval + sum eps_i checked);
  B_obs = max ||e_out||_2; b = ceil(log2 B_obs) + 1; sigma^2 = 200 * 2^(80 + 2b) per owner (exact discrete Gaussian).
  `--flooding` additionally runs the real owner response and reports decoded error and decision flips.
- `cmd/infer_lr --profile LR-N15-D90 --voting soft|logit`: one output ciphertext per request (separate soft and logit
  results, no double-counted stages), fresh randomness per request, `--warmup` untimed, `--max-decryptions 200`
  per key (owners and client, warm-up included), total decryption time measured directly (CSP results ready -> client
  results; the legacy runner halved it), raw timings (`--csv`) and medians; prediction comparison outside timing:
  original plaintext rule, 256-bit replay of the polynomial circuit, decrypted. `--ensemble FILE` loads a Table 3
  ensemble instead of the repository models (the two loaders are separate flags).
- Mac order: `scripts/lr/he_lr.sh build`, `val VAL OUT`, `sigma OUT` (fix sigma^2 before any test run), `time OUT S2`
  (Tables 5/6: 12 configurations x 2 votes, warm-up 2 + 50 repeats; the repeat count of the old tables is not
  recorded), `check ENS OUT S2` (Appendix C). Table 2 security: `scripts/he/security_estimate.sage.py` with the
  parameters printed by `diag_lr` / `infer_lr` (`ckks` block).
- Not yet run anywhere: the circuit was only compiled on the server; all execution checks are part of the Mac run.
