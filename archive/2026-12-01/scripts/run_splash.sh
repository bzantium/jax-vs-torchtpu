#!/bin/bash
# Pallas splash attention on both sides (the same kernel): GPT training and the E6 block.
# SingleTraceTrainer is left out: torch.tpu.ops.splash_sdpa's autograd.Function has no
# setup_context, so it can't run under the functorch transform the trainer uses.
#   GIT_SHA=... bash scripts/run_splash.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] splash" | tee -a $L/progress.txt
BENCH_OUT=$T RUN_TAG=_seed1_splash ATTN=splash python train_jax.py > $L/splash_train_jax.log 2>&1
for m in compile fuse strict; do
  BENCH_OUT=$T RUN_TAG=_seed1_splash ATTN=splash MODE=$m python train_torch.py > $L/splash_train_$m.log 2>&1
done
BENCH_OUT=$RAW/bench ATTN=splash python bench_jax.py block > $L/splash_block_jax.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$RAW/bench ATTN=splash MODE=$m python bench_torch.py block > $L/splash_block_$m.log 2>&1
done
echo "[$(date +%H:%M:%S)] SPLASH_DONE" | tee -a $L/progress.txt
