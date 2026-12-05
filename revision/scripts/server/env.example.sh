# Copy, edit the paths, then `source` it (activate the Python environment with cse_rev's requirements yourself).
export REPO=/path/to/collaborative-secure-ensemble
export CSE_DATA_ROOT=/path/to/data
export CSE_OUT_ROOT=/path/to/run/cse_outputs                 # original output root (sched/scheduler.py)
export CSE_OLD_ROOT=$CSE_OUT_ROOT                            # same as above, used by stab/ and final/
export CSE_SCHED_DIR=/path/to/sched                          # scheduler state (enable_<ds>, state.txt, events.tsv)
export CSE_STAB_ROOT=/path/to/run_stab                       # stability driver root (stab/stab.py)
export CSE_FINAL_ROOT=$CSE_STAB_ROOT/cse_outputs             # final output root
export S=$REPO/revision/scripts/server_run.sh
export OMP_NUM_THREADS=1        # all formal runs
export NVIDIA_TF32_OVERRIDE=0   # all formal runs: no TF32, GPU logits match CPU / Go float64 forward
