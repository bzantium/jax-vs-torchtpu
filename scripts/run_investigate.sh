#!/bin/bash
# Follow-up questions after the full run (see docs/results.md "Open questions"):
#   1 why SingleTraceTrainer's bf16 GPT step beats JAX's  -> HLO dumps of both train steps
#   2 does torch.tpu.allow_excess_precision reach the programs -> MLP dumps with it on and off
#   6 why one TorchTPU MLP program is slower than JAX's      -> MLP forward dumps on both sides
#   7 JAX with Pallas splash attention on the GPT (splash can't run in SingleTraceTrainer: see
#     scripts/run_issue_checks.sh)
# Trimmed for the TorchTPU 0.3.0 update (ledger P10-16, P10-17): 3 (device-batch recompiles),
# 5 (probe_fanout, already in run_all) and the TorchTPU splash timings are no longer run; the
# 2026-12-01 run has them.
#   GIT_SHA=... bash scripts/run_investigate.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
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
# 7
T=$RAW/train
BENCH_OUT=$T RUN_TAG=_seed1_splash ATTN=splash python train_jax.py > $L/inv_train_jax_splash.log 2>&1
echo "[$(date +%H:%M:%S)] INVESTIGATE_DONE" | tee -a $L/progress.txt
