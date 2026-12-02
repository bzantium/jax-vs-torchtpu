#!/bin/bash
# Round 12 (review E12): on torch_tpu 0.3.0 a plain .to("tpu") of each batch blocks the host, so
# every TorchTPU GPT row the post quotes is rerun with the copy issued non_blocking (H2D=nonblocking;
# JAX's jnp.asarray copy is already asynchronous), plus the same-code trainer row with excess
# precision on (matched to JAX's default), and two more batch orders at seq 1024.
#   GIT_SHA=... bash scripts/run_nonblocking.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train; S=$RAW/train_scale
mkdir -p $L $T $S
export GIT_SHA=${GIT_SHA:-unknown} H2D=nonblocking
cd bench
echo "[$(date +%H:%M:%S)] nonblocking" | tee -a $L/progress.txt
# the log name carries the mode: the same tag runs in several modes
r() { local tag=$1; shift; local m; m=$(printf '%s\n' "$@" | sed -n 's/^MODE=//p')
      env "$@" BENCH_OUT=$T RUN_TAG=$tag python train_torch.py > $L/nb_${m}$tag.log 2>&1; }
r _seed11_h2dnb DATA_SEED=11 MODE=trainer
r _seed1_manualattn_h2dnb ATTN=manual MODE=trainer
r _seed11_manualattn_h2dnb DATA_SEED=11 ATTN=manual MODE=trainer
r _seed1_manualattn_excess1_h2dnb ATTN=manual ALLOW_EXCESS_PRECISION=1 MODE=trainer
r _seed11_manualattn_excess1_h2dnb DATA_SEED=11 ATTN=manual ALLOW_EXCESS_PRECISION=1 MODE=trainer
r _seed1_manual32attn_h2dnb ATTN=manual32 MODE=trainer
r _seed1_relu_h2dnb ACT=relu MODE=trainer
r _seed1_excess1_h2dnb ALLOW_EXCESS_PRECISION=1 MODE=trainer
r _seed1_fp32_h2dnb DTYPE=fp32 MODE=trainer
r _seed1_h2dnb MODE=compile
r _seed1_manualattn_h2dnb ATTN=manual MODE=compile
r _seed1_h2dnb MODE=fuse
r _seed11_h2dnb MODE=compile DATA_SEED=11
r _seed11_manualattn_h2dnb ATTN=manual MODE=compile DATA_SEED=11
r _seed11_h2dnb MODE=fuse DATA_SEED=11
r _seed11_h2dnb MODE=strict DATA_SEED=11
export GPT_SEQ=1024 GPT_BATCH=16 GPT_D=768 GPT_HEADS=12 GPT_LAYERS=6 STEPS=300
for s in 1 11 12; do
  BENCH_OUT=$S DATA_SEED=$s RUN_TAG=_seed${s}_s1024_h2dnb MODE=trainer python train_torch.py > $L/nb_s1024_trainer_$s.log 2>&1
done
BENCH_OUT=$S RUN_TAG=_seed1_s1024_manualattn_h2dnb ATTN=manual MODE=trainer python train_torch.py > $L/nb_s1024_trainer_manual.log 2>&1
for s in 11 12; do
  BENCH_OUT=$S DATA_SEED=$s RUN_TAG=_seed${s}_s1024 python train_jax.py > $L/nb_s1024_jax_$s.log 2>&1
done
echo "[$(date +%H:%M:%S)] NONBLOCKING_DONE" | tee -a $L/progress.txt
