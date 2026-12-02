#!/bin/bash
# C2: do the four upstream findings (google-pytorch/torch_tpu #7277-#7280) and two smaller known
# issues still hold on the installed TorchTPU? Each check writes its exit status to
# issues/status.tsv; analysis/issue_checks.py turns that, the logs and the HLO dumps into
# results/issue_checks.tsv. Needs run_all.sh's MLP dumps and run_checks.sh's GPT dumps on the same tag.
#   7280  the compile cache ignores allow_excess_precision: torch.compile chain, cold with the flag
#         off, cold with it on (positive control: faster), warm with it on reusing the cold-off
#         cache (FX graph and AOT autograd caches enabled)
#   7278  splash_sdpa inside SingleTraceTrainer (8 GPT steps)
#   sgd   torch.tpu.optimizers.Sgd inside SingleTraceTrainer
#   exit  exit code of a SingleTraceTrainer process (139 = segfault at interpreter exit)
#   7277 and 7279 are read from existing dumps by analysis/issue_checks.py
#   GIT_SHA=... bash scripts/run_issue_checks.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; I=$RAW/issues
mkdir -p $L $I
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] issue_checks" | tee -a $L/progress.txt
st() { echo -e "$1\t$2" >> $I/status.tsv; }
: > $I/status.tsv
# 7280: separate cache dirs; the warm run reuses the cold-off one
CA=$(mktemp -d /tmp/ind_off_XXXX); CB=$(mktemp -d /tmp/ind_on_XXXX)
export TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1
TORCHINDUCTOR_CACHE_DIR=$CA BENCH_OUT=$I/7280_cold_off ALLOW_EXCESS_PRECISION=0 MODE=compile python bench_torch.py chain > $L/issue_7280_cold_off.log 2>&1; st 7280_cold_off $?
TORCHINDUCTOR_CACHE_DIR=$CB BENCH_OUT=$I/7280_cold_on ALLOW_EXCESS_PRECISION=1 MODE=compile python bench_torch.py chain > $L/issue_7280_cold_on.log 2>&1; st 7280_cold_on $?
TORCHINDUCTOR_CACHE_DIR=$CA BENCH_OUT=$I/7280_warm_on ALLOW_EXCESS_PRECISION=1 MODE=compile python bench_torch.py chain > $L/issue_7280_warm_on.log 2>&1; st 7280_warm_on $?
unset TORCHINDUCTOR_FX_GRAPH_CACHE TORCHINDUCTOR_AUTOGRAD_CACHE
rm -rf $CA $CB
# 7278
STEPS=8 BENCH_OUT=$I/7278 RUN_TAG=_splash ATTN=splash MODE=trainer python train_torch.py > $L/issue_7278_trainer_splash.log 2>&1; st 7278_trainer_splash $?
# Sgd in the trainer
python issue_sgd.py > $L/issue_sgd.log 2>&1; st sgd_trainer $?
# exit code of a trainer process that finishes normally
STEPS=8 BENCH_OUT=$I/exit RUN_TAG=_exit MODE=trainer python train_torch.py > $L/issue_trainer_exit.log 2>&1; st trainer_exit $?
echo "[$(date +%H:%M:%S)] ISSUE_CHECKS_DONE" | tee -a $L/progress.txt
