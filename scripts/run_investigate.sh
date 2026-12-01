#!/bin/bash
# Follow-up questions after the full run (see docs/results.md "Open questions"):
#   1 why SingleTraceTrainer's bf16 GPT step beats JAX's  -> HLO dumps of both train steps
#   2 does torch.tpu.allow_excess_precision reach the programs -> MLP dumps with it on and off
#   3 why device-resident batches recompile SingleTraceTrainer  -> TORCH_LOGS=recompiles
#   5 the exact DeferAndFuse split condition                 -> more probe_fanout cases
#   6 why one TorchTPU MLP program is slower than JAX's      -> MLP forward dumps on both sides
#   7 the same Pallas splash attention kernel on both sides  -> GPT and E6 block with ATTN=splash
#   GIT_SHA=... bash scripts/run_investigate.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
RAW=$PWD/results/raw/${1:?run name}
I=$RAW/investigate; D=$RAW/dumps_investigate; L=$RAW/logs
mkdir -p $I $D $L
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] investigate" | tee -a $L/progress.txt
# 1
STEPS=8 BENCH_OUT=$I/gpt_dump XLA_FLAGS="--xla_dump_to=$D/gpt_jax --xla_dump_hlo_as_text" python train_jax.py > $L/inv_gpt_dump_jax.log 2>&1
STEPS=8 BENCH_OUT=$I/gpt_dump MODE=trainer TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/gpt_trainer" python train_torch.py > $L/inv_gpt_dump_trainer.log 2>&1
# 2 and 6
for m in strict fuse; do
  TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/mlp_${m}_excess0" BENCH_OUT=$I/dump MODE=$m python bench_torch.py dump > $L/inv_dump_${m}_0.log 2>&1
  ALLOW_EXCESS_PRECISION=1 TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/mlp_${m}_excess1" BENCH_OUT=$I/dump_excess1 MODE=$m python bench_torch.py dump > $L/inv_dump_${m}_1.log 2>&1
done
XLA_FLAGS="--xla_dump_to=$D/mlp_jax --xla_dump_hlo_as_text" BENCH_OUT=$I/dump_jax python bench_jax.py fusion > $L/inv_dump_jax.log 2>&1
# 3
STEPS=12 BENCH_OUT=$I/devbatch DEVICE_BATCHES=1 MODE=trainer TORCH_LOGS=recompiles,guards python train_torch.py > $L/inv_devbatch_recompiles.log 2>&1
# 5
BENCH_OUT=$I/probe python probe_fanout.py > $L/inv_probe_fanout.log 2>&1
# 7
T=$RAW/train
BENCH_OUT=$T RUN_TAG=_seed1_splash ATTN=splash python train_jax.py > $L/inv_train_jax_splash.log 2>&1
for m in trainer compile fuse strict; do
  BENCH_OUT=$T RUN_TAG=_seed1_splash ATTN=splash MODE=$m python train_torch.py > $L/inv_train_${m}_splash.log 2>&1
done
BENCH_OUT=$RAW/bench ATTN=splash python bench_jax.py block > $L/inv_block_jax_splash.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$RAW/bench ATTN=splash MODE=$m python bench_torch.py block > $L/inv_block_${m}_splash.log 2>&1
done
echo "[$(date +%H:%M:%S)] INVESTIGATE_DONE" | tee -a $L/progress.txt
