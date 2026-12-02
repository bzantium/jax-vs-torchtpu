#!/bin/bash
# Round 11 follow-up: on torch_tpu 0.3.0 the GPT loop's host waits on every step (dispatch time
# about equal to the step time), and with every batch already on the device it doesn't. Is it the
# per-step host-to-device copy of the batch? The trainer and strict eager with the copy issued
# non_blocking (plain and from pinned host memory).
#   GIT_SHA=... bash scripts/run_h2d.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train
mkdir -p $L $T
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] h2d" | tee -a $L/progress.txt
BENCH_OUT=$T RUN_TAG=_seed1_h2dnb H2D=nonblocking MODE=trainer python train_torch.py > $L/h2d_trainer_nb.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_h2dpin H2D=nonblocking H2D_PIN=1 MODE=trainer python train_torch.py > $L/h2d_trainer_pin.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_h2dnb H2D=nonblocking MODE=strict python train_torch.py > $L/h2d_strict_nb.log 2>&1
echo "[$(date +%H:%M:%S)] H2D_DONE" | tee -a $L/progress.txt
