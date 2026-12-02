#!/bin/bash
# E32: one-flag check of what the code reading in docs/notes.md points to. torch_tpu 0.3.0 always
# emits softmax as Div(exp, sum) (commit 3bafaf87), which lets libtpu's MatchSoftmax rewrite the
# SDPA into an online-softmax Mosaic kernel (tpu_custom_call). Rerun the rows with that rewrite
# turned off through the libtpu flag xla_tpu_enable_flash_attention and count the custom calls.
#   GIT_SHA=... bash scripts/run_flashflag.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train; S=$RAW/train_scale
mkdir -p $L $T $S
export GIT_SHA=${GIT_SHA:-unknown} LIBTPU_INIT_ARGS="--xla_tpu_enable_flash_attention=false"
cd bench
echo "[$(date +%H:%M:%S)] flashflag" | tee -a $L/progress.txt
BENCH_OUT=$T RUN_TAG=_seed1_noflash MODE=trainer python train_torch.py > $L/ff_trainer.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_noflash_h2dnb H2D=nonblocking MODE=trainer python train_torch.py > $L/ff_trainer_nb.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed11_noflash_h2dnb DATA_SEED=11 H2D=nonblocking MODE=trainer python train_torch.py > $L/ff_trainer_nb_11.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_noflash python train_jax.py > $L/ff_jax.log 2>&1
STEPS=8 BENCH_OUT=$RAW/investigate/gpt_dump_noflash MODE=trainer TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$RAW/dumps_flashflag/gpt_trainer_noflash" python train_torch.py > $L/ff_dump.log 2>&1
GPT_SEQ=1024 GPT_BATCH=16 GPT_D=768 GPT_HEADS=12 GPT_LAYERS=6 STEPS=300 BENCH_OUT=$S RUN_TAG=_seed1_s1024_noflash_h2dnb H2D=nonblocking MODE=trainer python train_torch.py > $L/ff_s1024.log 2>&1
echo "[$(date +%H:%M:%S)] FLASHFLAG_DONE" | tee -a $L/progress.txt
