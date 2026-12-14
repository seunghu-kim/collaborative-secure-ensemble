#!/usr/bin/env bash
# Plaintext experiment stages on the GPU server (see EXPERIMENTS.md). Run from anywhere; works in the repo root.
#
#   scripts/nn/server_run.sh <stage> [dataset ...]
#
# stages
#   splits     validation + owner splits for seeds 0 1 2 (36 conditions) and the tuning split (n5 dir0.5 seed 100)
#   check      CUDA smoke test: 1 epoch / 2 rounds, 300 samples per owner, into $CSE_OUT_ROOT/_cuda_check
#   tune       validation-only tuning at n5 dir0.5 seed 100 (Ours BS+ER and CE+ER beta, FL lr, FedProx lr x mu)
#   main       36 conditions x seeds 0 1 2, Ours (BS+ER) / FedAvg / FedProx / SCAFFOLD / Ideal, tuned values
#   ablation   n10 dir0.1, seeds 0 1 2, Ours with CE / CE+ER / BS / BS+ER (BS+ER reused from main)
#   fl         FL baselines only (FedAvg / FedProx / SCAFFOLD), 36 conditions x seeds 0 1 2, Table A.1 values,
#              common clipping rule C = ${FL_CLIP:-1.0}; no tuning, no Ours / Ideal
#   aux        SVHN n10 dir0.1 only: FedAvg/FedProx/SCAFFOLD with one local epoch per owner (tag <method>__epoch),
#              Table A.1 values, clipping C = ${FL_CLIP:-1.0}
#   post       evaluate, dropout (7-of-10), aggregation rules, aggregate (+ completeness check)
#   pack       tar.gz of $CSE_OUT_ROOT for the Mac (without the cuda check)
#
# environment
#   CSE_DATA_ROOT, CSE_OUT_ROOT   required (absolute paths on the server)
#   GPUS     GPU ids, e.g. "0" (default) or "0 1 2 3". Datasets are assigned round-robin: dataset i runs on
#            GPUS[i mod #GPUS] with CUDA_VISIBLE_DEVICES set explicitly; datasets on the same GPU run one
#            after another. With one GPU everything is sequential.
#   PY       python interpreter (default: python)
#   POST_EXTRA  extra arguments for aggrules/aggregate in `post` (tests: --include-verification)
#   EXTRA    extra arguments appended to every run command (pipeline tests only, e.g. "--verification
#            --max-train-per-owner 200 --local-epochs 1 --fl-rounds 1")
#   DEVICE   torch device for training (default cuda; cpu/mps only for local pipeline tests)
#
# Logs: $CSE_OUT_ROOT/logs/<stage>_<dataset>.log and .status (exit code). The script prints a table of
# jobs at the end and exits non-zero if any job failed, naming it. Every stage can be re-run: finished
# runs are skipped (config fingerprint + code hash checked), so a failed job is resumed by re-running.
set -uo pipefail
STAGE=${1:?usage: server_run.sh <stage> [dataset ...]}; shift || true
DS_LIST=("$@"); [ ${#DS_LIST[@]} -eq 0 ] && DS_LIST=(mnist fmnist svhn cifar10)
: "${CSE_DATA_ROOT:?set CSE_DATA_ROOT}"; : "${CSE_OUT_ROOT:?set CSE_OUT_ROOT}"
PY=${PY:-python}; DEVICE=${DEVICE:-cuda}; read -r -a GPU_ARR <<< "${GPUS:-0}"
HERE=$(cd "$(dirname "$0")/../.." && pwd)  # repository root
LOGS="$CSE_OUT_ROOT/logs"; mkdir -p "$LOGS"
cd "$HERE"

cmd_for() {  # stage dataset -> python argument list (echoed)
  local st=$1 ds=$2
  case $st in
    check)    echo "-m cnn.cse_nn.run --hparams defaults --device $DEVICE --datasets $ds --ns 2 --partitions dir0.1 --seeds 0
                    --verification --max-train-per-owner 300 --local-epochs 1 --fl-rounds 2
                    --out-root $CSE_OUT_ROOT/_cuda_check" ;;
    tune)     echo "-m cnn.cse_nn.run --phase tune --device $DEVICE --datasets $ds
                    --methods ours fedavg fedprox scaffold --losses bs_er ce_er" ;;
    main)     echo "-m cnn.cse_nn.run --device $DEVICE --datasets $ds --seeds 0 1 2
                    --methods ours fedavg fedprox scaffold ideal --losses bs_er" ;;
    ablation) echo "-m cnn.cse_nn.run --device $DEVICE --datasets $ds --ns 10 --partitions dir0.1 --seeds 0 1 2
                    --methods ours --losses ce ce_er bs bs_er" ;;
    fl)       echo "-m cnn.cse_nn.run --device $DEVICE --datasets $ds --seeds 0 1 2
                    --methods fedavg fedprox scaffold --hparams table-a1 --fl-clip ${FL_CLIP:-1.0}" ;;
    aux)      echo "-m cnn.cse_nn.run --device $DEVICE --datasets $ds --ns 10 --partitions dir0.1 --seeds 0 1 2
                    --methods fedavg fedprox scaffold --hparams table-a1 --fl-clip ${FL_CLIP:-1.0}
                    --fl-local-steps-default epoch --aux-variant epoch" ;;
  esac
}

case $STAGE in
  splits)
    $PY -m cnn.cse_nn.run --download --splits-only --datasets "${DS_LIST[@]}" --ns 2 5 10 \
        --partitions balanced dir0.5 dir0.1 --seeds 0 1 2 2>&1 | tee "$LOGS/splits.log"
    exit "${PIPESTATUS[0]}" ;;
  post)
    rc=0
    for step in "cnn.cse_nn.evaluate --write" "cnn.cse_nn.dropout" "cnn.cse_nn.aggrules ${POST_EXTRA:-}" "cnn.cse_nn.aggregate ${POST_EXTRA:-}"; do
      name=${step%% *}; name=${name#cnn.cse_nn.}
      $PY -m $step > "$LOGS/post_$name.log" 2>&1; s=$?
      echo "$s" > "$LOGS/post_$name.status"
      printf '%-10s exit %s  (%s)\n' "$name" "$s" "$LOGS/post_$name.log"; [ $s -ne 0 ] && rc=1
    done
    exit $rc ;;
  pack)
    out="$CSE_OUT_ROOT/../cse_outputs_$(date +%Y%m%d_%H%M).tar.gz"
    tar -C "$(dirname "$CSE_OUT_ROOT")" --exclude "$(basename "$CSE_OUT_ROOT")/_cuda_check" \
        -czf "$out" "$(basename "$CSE_OUT_ROOT")" && echo "$out"
    exit $? ;;
  check|tune|main|ablation|fl|aux) ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
[ "$STAGE" = aux ] && DS_LIST=(svhn)

# one worker per GPU; worker j runs datasets i with i mod #GPUS == j, sequentially
pids=()
NG=${#GPU_ARR[@]}
for j in $(seq 0 $((NG - 1))); do
  g=${GPU_ARR[$j]}
  (
    for i in "${!DS_LIST[@]}"; do
      [ $(( i % NG )) -eq "$j" ] || continue
      ds=${DS_LIST[$i]}
      log="$LOGS/${STAGE}_${ds}.log"
      echo "[$(date '+%F %T')] GPU $g: $STAGE $ds -> $log"
      # shellcheck disable=SC2046
      rm -f "$LOGS/${STAGE}_${ds}.status"
      CUDA_VISIBLE_DEVICES=$g $PY $(cmd_for "$STAGE" "$ds") ${EXTRA:-} > "$log" 2>&1
      s=$?; echo "$s" > "$LOGS/${STAGE}_${ds}.status"
      echo "[$(date '+%F %T')] GPU $g: $STAGE $ds exit $s"
    done
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

rc=0; echo; echo "stage $STAGE:"
for ds in "${DS_LIST[@]}"; do
  s=$(cat "$LOGS/${STAGE}_${ds}.status" 2>/dev/null || echo "?")
  if [ "$s" != 0 ]; then rc=1; echo "  FAILED  $ds (exit $s): tail -50 $LOGS/${STAGE}_${ds}.log"; else echo "  ok      $ds"; fi
done
exit $rc
