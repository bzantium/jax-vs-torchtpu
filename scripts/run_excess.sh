#!/bin/bash
# The excess-precision comparison: TorchTPU defaults XLA's allow_excess_precision to False, XLA and
# JAX default it to True. Runs the fusion-sensitive experiments with each side flipped.
#   GIT_SHA=... bash scripts/run_excess.sh RUN_NAME      (writes into results/raw/RUN_NAME)
set -u
cd "$(dirname "$0")/.."
RAW=$PWD/results/raw/${1:?run name}
L=$RAW/logs; mkdir -p $L
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] excess" | tee -a $L/progress.txt
for m in strict fuse compile; do
  BENCH_OUT=$RAW/excess/torch_on ALLOW_EXCESS_PRECISION=1 MODE=$m python bench_torch.py chain fusion block > $L/excess_torch_$m.log 2>&1
done
BENCH_OUT=$RAW/excess/jax_off XLA_FLAGS=--xla_allow_excess_precision=false python bench_jax.py chain fusion block > $L/excess_jax_off.log 2>&1
for n in 1024 16384; do
  BENCH_OUT=$RAW/excess/mlp_torch_on ALLOW_EXCESS_PRECISION=1 MODE=trainer MLP_WLS=train MLP_TOKENS=$n python mlp_torch.py > $L/excess_mlp_trainer_$n.log 2>&1
  BENCH_OUT=$RAW/excess/mlp_torch_on ALLOW_EXCESS_PRECISION=1 MODE=compile MLP_WLS=fwd,train MLP_TOKENS=$n python mlp_torch.py > $L/excess_mlp_compile_$n.log 2>&1
  BENCH_OUT=$RAW/excess/mlp_jax_off XLA_FLAGS=--xla_allow_excess_precision=false MLP_JAX_MODES=jit MLP_WLS=fwd,train MLP_TOKENS=$n python mlp_jax.py > $L/excess_mlp_jax_$n.log 2>&1
done
T=$RAW/train
BENCH_OUT=$T RUN_TAG=_seed1_excess1 ALLOW_EXCESS_PRECISION=1 MODE=trainer python train_torch.py > $L/train_trainer_excess1.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_excess1 ALLOW_EXCESS_PRECISION=1 MODE=compile python train_torch.py > $L/train_compile_excess1.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_excess0 XLA_FLAGS=--xla_allow_excess_precision=false python train_jax.py > $L/train_jax_excess0.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_devbatch DEVICE_BATCHES=1 MODE=trainer python train_torch.py > $L/train_trainer_devbatch.log 2>&1
# fixes after the first full run: JAX E4 first-call timing, E5 with outputs kept alive
BENCH_OUT=$RAW/bench python bench_jax.py fusion > $L/fix_jax_fusion.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$RAW/bench MODE=$m python bench_torch.py recompile > $L/fix_recompile_$m.log 2>&1
done
BENCH_OUT=$RAW/bench/recompile64 RECOMPILE_LIMIT=64 MODE=compile python bench_torch.py recompile > $L/fix_recompile64.log 2>&1
# peak memory without queued calls in flight (the first MLP sweep read it after the queued runs)
for wl in fwd train; do
  for n in 16384 65536; do
    BENCH_OUT=$RAW/mlp_mem MLP_JAX_MODES=jit MLP_WLS=$wl MLP_TOKENS=$n python mlp_jax.py > $L/mem_jax_${wl}_$n.log 2>&1
    for m in strict fuse compile trainer; do
      [ $m = trainer ] && [ $wl = fwd ] && continue
      BENCH_OUT=$RAW/mlp_mem MODE=$m MLP_WLS=$wl MLP_TOKENS=$n python mlp_torch.py > $L/mem_torch_${m}_${wl}_$n.log 2>&1
    done
  done
done
echo "[$(date +%H:%M:%S)] EXCESS_DONE" | tee -a $L/progress.txt
