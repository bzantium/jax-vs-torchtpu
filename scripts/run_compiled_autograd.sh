#!/bin/bash
# Draft review round 8: does PyTorch's compiled autograd bring torch.compile's train step to fewer
# programs on TorchTPU? Transformer block (E6) and the GPT (SDPA and written-out attention).
#   GIT_SHA=... bash scripts/run_compiled_autograd.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; T=$RAW/train
mkdir -p $L $T
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] compiled_autograd" | tee -a $L/progress.txt
BENCH_OUT=$RAW/compiled_autograd COMPILED_AUTOGRAD=1 TORCH_LOGS=graph_breaks MODE=compile python bench_torch.py block > $L/ca_block.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_cautograd COMPILED_AUTOGRAD=1 TORCH_LOGS=graph_breaks MODE=compile python train_torch.py > $L/ca_gpt.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_manualattn_cautograd COMPILED_AUTOGRAD=1 ATTN=manual MODE=compile python train_torch.py > $L/ca_gpt_manual.log 2>&1
echo "[$(date +%H:%M:%S)] COMPILED_AUTOGRAD_DONE" | tee -a $L/progress.txt
