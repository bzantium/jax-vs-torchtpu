#!/bin/bash
# E34 (draft review D13-24, D13-25): what is left of the same-code GPT gap once the GELU and the
# softmax precision are matched too. TorchTPU's aten softmax computes bf16 input in fp32
# (InferComputationDtype -> toOpMathType); jax.nn.softmax on bf16 stays bf16. ATTN=manualbf16
# writes the softmax out so it stays bf16. Dumps of the trainer's written-out step and JAX's
# ATTN=bf16 step for the dtype and custom-call counts.
#   GIT_SHA=... bash scripts/run_samecode.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train; D=$RAW/dumps_samecode
mkdir -p $L $T $D
export GIT_SHA=${GIT_SHA:-unknown} H2D=nonblocking  # H2D only affects train_torch.py
cd bench
echo "[$(date +%H:%M:%S)] samecode" | tee -a $L/progress.txt
r() { tag=$1; shift; env "$@" BENCH_OUT=$T RUN_TAG=$tag MODE=trainer python train_torch.py > $L/sc$tag.log 2>&1; }
r _seed1_manualattn_relu_h2dnb ATTN=manual ACT=relu
r _seed11_manualattn_relu_h2dnb ATTN=manual ACT=relu DATA_SEED=11
r _seed1_manualbf16_h2dnb ATTN=manualbf16
r _seed11_manualbf16_h2dnb ATTN=manualbf16 DATA_SEED=11
r _seed1_manualbf16_relu_h2dnb ATTN=manualbf16 ACT=relu
r _seed1_manualbf16_excess1_h2dnb ATTN=manualbf16 ALLOW_EXCESS_PRECISION=1
# both defaults matched as well: ReLU in both, excess precision off in both or on in both
r _seed1_manualattn_relu_excess1_h2dnb ATTN=manual ACT=relu ALLOW_EXCESS_PRECISION=1
j() { tag=$1; shift; env "$@" BENCH_OUT=$T RUN_TAG=$tag python train_jax.py > $L/sc$tag.log 2>&1; }
j _seed1_bf16attn_relu_excess0 ATTN=bf16 ACT=relu XLA_FLAGS=--xla_allow_excess_precision=false
j _seed11_bf16attn_excess0 ATTN=bf16 DATA_SEED=11 XLA_FLAGS=--xla_allow_excess_precision=false
# JAX's written-out rows again on this runtime, as a drift check against the earlier session
j _seed1_bf16attn_drift ATTN=bf16
j _seed1_bf16attn_relu_drift ATTN=bf16 ACT=relu
STEPS=8 RUN_TAG=_manual ATTN=manual BENCH_OUT=$RAW/investigate/gpt_dump_samecode MODE=trainer TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/gpt_trainer_manual" python train_torch.py > $L/sc_dump_trainer_manual.log 2>&1
STEPS=8 RUN_TAG=_manualbf16 ATTN=manualbf16 BENCH_OUT=$RAW/investigate/gpt_dump_samecode MODE=trainer TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/gpt_trainer_manualbf16" python train_torch.py > $L/sc_dump_trainer_manualbf16.log 2>&1
STEPS=8 RUN_TAG=_bf16 ATTN=bf16 BENCH_OUT=$RAW/investigate/gpt_dump_samecode XLA_FLAGS="--xla_dump_to=$D/gpt_jax_bf16 --xla_dump_hlo_as_text" python train_jax.py > $L/sc_dump_jax_bf16.log 2>&1
STEPS=8 RUN_TAG=_default BENCH_OUT=$RAW/investigate/gpt_dump_samecode XLA_FLAGS="--xla_dump_to=$D/gpt_jax_default --xla_dump_hlo_as_text" python train_jax.py > $L/sc_dump_jax_default.log 2>&1
echo "[$(date +%H:%M:%S)] SAMECODE_DONE" | tee -a $L/progress.txt
