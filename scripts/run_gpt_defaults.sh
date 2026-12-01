#!/bin/bash
# The GPT with one program per step on both sides, defaults matched one at a time
# (draft review round 4: D4-1 GELU, D4-2 excess precision, D4-3 device-resident batches).
#   GELU:   JAX bf16 scores with TorchTPU's exp/divide GELU form; JAX and the trainer with ReLU
#   excess: trainer and torch.compile with allow_excess_precision on (cold cache, current code);
#           JAX bf16 scores with it off
#   batches on the device: the trainer picking each batch with index_select
#   GIT_SHA=... bash scripts/run_gpt_defaults.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train
mkdir -p $L $T
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] gpt_defaults" | tee -a $L/progress.txt
for s in 1 11; do
  BENCH_OUT=$T DATA_SEED=$s RUN_TAG=_seed${s}_bf16attn_gelusig ATTN=bf16 ACT=gelu_sigmoid python train_jax.py > $L/gd_jax_gelusig_$s.log 2>&1
  BENCH_OUT=$T DATA_SEED=$s RUN_TAG=_seed${s}_bf16attn_relu ATTN=bf16 ACT=relu python train_jax.py > $L/gd_jax_relu_$s.log 2>&1
  BENCH_OUT=$T DATA_SEED=$s RUN_TAG=_seed${s}_relu ACT=relu MODE=trainer python train_torch.py > $L/gd_trainer_relu_$s.log 2>&1
done
BENCH_OUT=$T RUN_TAG=_seed1_excess1cold ALLOW_EXCESS_PRECISION=1 MODE=trainer python train_torch.py > $L/gd_trainer_excess1.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_excess1cold ALLOW_EXCESS_PRECISION=1 MODE=compile python train_torch.py > $L/gd_compile_excess1.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_bf16attn_excess0 ATTN=bf16 XLA_FLAGS=--xla_allow_excess_precision=false python train_jax.py > $L/gd_jax_bf16_excess0.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_devbatchidx DEVICE_BATCHES=index MODE=trainer python train_torch.py > $L/gd_trainer_devbatchidx.log 2>&1
echo "[$(date +%H:%M:%S)] GPT_DEFAULTS_DONE" | tee -a $L/progress.txt
