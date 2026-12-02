#!/bin/bash
# Round 12 (review): is the exp/divide GELU (#7277) also in torch.compile's MLP forward, in both
# weight layouts? HLO dumps of the fusion experiment (the timed program) under torch.compile;
# analysis/issue_checks.py counts tanh / exp / divide in every dumps*/mlp_* directory.
#   GIT_SHA=... bash scripts/run_gelu_dump.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; D=$RAW/dumps_gelu
mkdir -p $L $D
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] gelu_dump" | tee -a $L/progress.txt
for wl in out_in in_out; do
  TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/mlp_compile_$wl" BENCH_OUT=$RAW/gelu_dump/$wl WEIGHT_LAYOUT=$wl MODE=compile \
    python bench_torch.py fusion > $L/gelu_dump_compile_$wl.log 2>&1
done
echo "[$(date +%H:%M:%S)] GELU_DUMP_DONE" | tee -a $L/progress.txt
