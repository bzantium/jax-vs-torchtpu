#!/bin/bash
# Draft review round 6: does the one-program comparison hold at another size, and is the MLP
# sweep's remaining JAX lead the GELU?
#   GPT at seq 1024, d 768, 12 heads, batch 16 (the same 16,384 tokens per step), 300 steps:
#     JAX default attention, JAX with bf16 scores, JAX splash, trainer SDPA, trainer written-out; and the
#     bf16-score pair with ReLU
#   MLP train step at 16,384 and 65,536 tokens with ReLU: JAX jit and the trainer
#   GIT_SHA=... bash scripts/run_scale.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train_scale
mkdir -p $L $T
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] scale" | tee -a $L/progress.txt
export GPT_SEQ=1024 GPT_BATCH=16 GPT_D=768 GPT_HEADS=12 GPT_LAYERS=6 STEPS=300
BENCH_OUT=$T RUN_TAG=_seed1_s1024 python train_jax.py > $L/scale_jax.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_s1024_bf16attn ATTN=bf16 python train_jax.py > $L/scale_jax_bf16.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_s1024 MODE=trainer python train_torch.py > $L/scale_trainer.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_s1024_manualattn ATTN=manual MODE=trainer python train_torch.py > $L/scale_trainer_manual.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_s1024_splash ATTN=splash python train_jax.py > $L/scale_jax_splash.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_s1024_bf16attn_relu ATTN=bf16 ACT=relu python train_jax.py > $L/scale_jax_bf16_relu.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_s1024_relu ACT=relu MODE=trainer python train_torch.py > $L/scale_trainer_relu.log 2>&1
# E27: which kernel the trainer's SDPA runs at seq 1024 (8 steps, HLO dump)
STEPS=8 BENCH_OUT=$RAW/dump_s1024 RUN_TAG=_s1024 MODE=trainer TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$RAW/dumps_scale/gpt_trainer_s1024" \
  python train_torch.py > $L/scale_dump_trainer.log 2>&1
unset GPT_SEQ GPT_BATCH GPT_D GPT_HEADS GPT_LAYERS STEPS
for n in 16384 65536; do
  BENCH_OUT=$RAW/mlp_relu ACT=relu MLP_JAX_MODES=jit MLP_WLS=train MLP_TOKENS=$n python mlp_jax.py > $L/scale_mlp_relu_jax_$n.log 2>&1
  BENCH_OUT=$RAW/mlp_relu ACT=relu MODE=trainer MLP_WLS=train MLP_TOKENS=$n python mlp_torch.py > $L/scale_mlp_relu_trainer_$n.log 2>&1
done
echo "[$(date +%H:%M:%S)] SCALE_DONE" | tee -a $L/progress.txt
