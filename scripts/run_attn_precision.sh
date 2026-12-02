#!/bin/bash
# GPT training with the attention-score precision matched across JAX and TorchTPU:
#   bf16 scores: JAX ATTN=bf16 vs SingleTraceTrainer with SDPA (default) and ATTN=manual
#   fp32 scores: JAX ATTN=xla (jax.nn.dot_product_attention, default) vs trainer ATTN=manual32
# Two batch orders each.
#   GIT_SHA=... bash scripts/run_attn_precision.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] attn_precision" | tee -a $L/progress.txt
for s in 1 11; do
  BENCH_OUT=$T DATA_SEED=$s RUN_TAG=_seed${s}_bf16attn ATTN=bf16 python train_jax.py > $L/attn_jax_bf16_$s.log 2>&1
  BENCH_OUT=$T DATA_SEED=$s RUN_TAG=_seed${s}_manual32attn ATTN=manual32 MODE=trainer python train_torch.py > $L/attn_trainer_manual32_$s.log 2>&1
done
BENCH_OUT=$T DATA_SEED=11 RUN_TAG=_seed11_manualattn ATTN=manual MODE=trainer python train_torch.py > $L/attn_trainer_manual_11.log 2>&1
echo "[$(date +%H:%M:%S)] ATTN_PRECISION_DONE" | tee -a $L/progress.txt
