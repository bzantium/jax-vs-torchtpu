#!/bin/bash
# Checks on claims in the write-up:
#   1 where torch.compile breaks the train step       -> TORCH_LOGS=graph_breaks, block and GPT
#   2 the launch-barrier flag JAX sets and TorchTPU doesn't (--xla_tpu_use_enhanced_launch_barrier)
#                                                      -> JAX with it off, TorchTPU with it on: block and GPT
#   3 where torch.compile's copies around SDPA come from -> HLO dumps of the GPT step, sdpa and manual
#   GIT_SHA=... bash scripts/run_checks.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; C=$RAW/checks; D=$RAW/dumps_checks; T=$RAW/train
mkdir -p $L $C $D $T
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] checks" | tee -a $L/progress.txt
# 1
BENCH_OUT=$C/graph_breaks MODE=compile TORCH_LOGS=graph_breaks python bench_torch.py block > $L/check_graph_breaks_block.log 2>&1
STEPS=8 BENCH_OUT=$C/graph_breaks MODE=compile TORCH_LOGS=graph_breaks python train_torch.py > $L/check_graph_breaks_gpt.log 2>&1
# 2
LB_OFF="--xla_tpu_use_enhanced_launch_barrier=false"; LB_ON="--xla_tpu_use_enhanced_launch_barrier=true"
BENCH_OUT=$C/lb_jax_off LIBTPU_INIT_ARGS=$LB_OFF python bench_jax.py block > $L/check_lb_jax_block.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_lboff LIBTPU_INIT_ARGS=$LB_OFF python train_jax.py > $L/check_lb_jax_gpt.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$C/lb_torch_on LIBTPU_INIT_ARGS=$LB_ON MODE=$m python bench_torch.py block > $L/check_lb_${m}_block.log 2>&1
done
for m in trainer strict fuse; do
  BENCH_OUT=$T RUN_TAG=_seed1_lbon LIBTPU_INIT_ARGS=$LB_ON MODE=$m python train_torch.py > $L/check_lb_${m}_gpt.log 2>&1
done
# 3
for a in sdpa manual; do
  STEPS=8 BENCH_OUT=$C/sdpa_dump RUN_TAG=_$a ATTN=$a MODE=compile TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/gpt_compile_$a" \
    python train_torch.py > $L/check_dump_compile_$a.log 2>&1
done
echo "[$(date +%H:%M:%S)] CHECKS_DONE" | tee -a $L/progress.txt
