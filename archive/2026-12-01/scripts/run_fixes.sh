#!/bin/bash
# Re-runs after the second review (PR #1): queued-call timing that keeps every result alive
# (DeferAndFuse skipped dropped results), a fresh torch.compile per matmul size (the recompile
# limit sent the 9th/10th sizes to eager), cold PyTorch compile caches, JAX's XLA memory plan, and
# GPT with SingleTraceTrainer + written-out attention. Writes over the affected files of a run.
#   GIT_SHA=... bash scripts/run_fixes.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}
L=$RAW/logs; mkdir -p $L
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] fixes" | tee -a $L/progress.txt
BENCH_OUT=$RAW/bench python bench_jax.py chain matmul precision fusion > $L/fix2_bench_jax.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$RAW/bench MODE=$m python bench_torch.py chain matmul precision fusion recompile > $L/fix2_bench_torch_$m.log 2>&1
done
BENCH_OUT=$RAW/bench/recompile64 RECOMPILE_LIMIT=64 MODE=compile python bench_torch.py recompile > $L/fix2_recompile64.log 2>&1
for r in 2 3; do
  BENCH_OUT=$RAW/bench/rep$r python bench_jax.py matmul precision > $L/fix2_rep${r}_jax.log 2>&1
  for m in strict fuse compile; do
    BENCH_OUT=$RAW/bench/rep$r MODE=$m python bench_torch.py matmul precision > $L/fix2_rep${r}_torch_$m.log 2>&1
  done
done
BENCH_OUT=$RAW/bench/jax_disable_jit EAGER_STYLE=disable_jit python bench_jax.py chain fusion > $L/fix2_jax_disable_jit.log 2>&1
BENCH_OUT=$RAW/bench/fuse_detect0 TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 MODE=fuse python bench_torch.py chain > $L/fix2_fuse_detect0.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$RAW/excess/torch_on ALLOW_EXCESS_PRECISION=1 MODE=$m python bench_torch.py chain fusion > $L/fix2_excess_torch_$m.log 2>&1
done
BENCH_OUT=$RAW/excess/jax_off XLA_FLAGS=--xla_allow_excess_precision=false python bench_jax.py chain fusion > $L/fix2_excess_jax.log 2>&1
for n in 256 1024 4096 16384 65536; do
  for jm in jit plain; do
    BENCH_OUT=$RAW/mlp MLP_JAX_MODES=$jm MLP_WLS=fwd MLP_TOKENS=$n python mlp_jax.py > $L/fix2_mlp_jax_${jm}_fwd_$n.log 2>&1
  done
  for m in strict fuse compile; do
    BENCH_OUT=$RAW/mlp MODE=$m MLP_WLS=fwd MLP_TOKENS=$n python mlp_torch.py > $L/fix2_mlp_torch_${m}_fwd_$n.log 2>&1
  done
done
for wl in fwd train; do
  for n in 16384 65536; do
    BENCH_OUT=$RAW/mlp_mem MLP_JAX_MODES=jit MLP_WLS=$wl MLP_TOKENS=$n python mlp_jax.py > $L/fix2_mem_jax_${wl}_$n.log 2>&1
  done
done
BENCH_OUT=$RAW/train RUN_TAG=_seed1_manualattn MODE=trainer ATTN=manual python train_torch.py > $L/fix2_train_trainer_manualattn.log 2>&1
echo "[$(date +%H:%M:%S)] FIXES_DONE" | tee -a $L/progress.txt
