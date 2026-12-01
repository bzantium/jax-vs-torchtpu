#!/bin/bash
# Is the loss gap between runs noise or systematic? Noise band from data seeds, a precision
# check, and a determinism rerun. Same model/config as followup.sh step 1.
set -u
cd "$(dirname "$0")"
R=results_followup; L=logs_followup
for s in 11 12 13; do
  BENCH_OUT=$R DATA_SEED=$s RUN_TAG=_seed$s python train_jax.py > $L/train_jax_seed$s.log 2>&1
done
BENCH_OUT=$R JAX_DEFAULT_MATMUL_PRECISION=highest RUN_TAG=_highest python train_jax.py > $L/train_jax_highest.log 2>&1
BENCH_OUT=$R MODE=trainer RUN_TAG=_rerun python train_torch.py > $L/train_torch_trainer_rerun.log 2>&1
BENCH_OUT=$R MODE=trainer DATA_SEED=11 RUN_TAG=_seed11 python train_torch.py > $L/train_torch_trainer_seed11.log 2>&1
# attention written as matmul + softmax instead of F.scaled_dot_product_attention
for m in strict fuse compile; do
  BENCH_OUT=$R MODE=$m ATTN=manual RUN_TAG=_manualattn python train_torch.py > $L/train_torch_${m}_manualattn.log 2>&1
done
echo EXTRA_DONE
