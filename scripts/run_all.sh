#!/bin/bash
# Every experiment, each framework/mode in its own process (the TPU is single-process, and
# TorchTPU reads its eager mode once at import). Run on the TPU host:
#   GIT_SHA=$(git rev-parse --short HEAD) bash scripts/run_all.sh [RUN_NAME]
# Results: results/raw/<RUN_NAME>/{bench,mlp,train,parity,probe}/*.json, logs in .../logs.
# Profiler traces and XLA dumps land next to them and are git-ignored (large).
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RUN=${1:-$(date +%Y-%m-%d)-v5e}
RAW=$PWD/results/raw/$RUN
L=$RAW/logs
mkdir -p $L
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
step() { echo "[$(date +%H:%M:%S)] $*" | tee -a $L/progress.txt; }

# ---- 1. micro benchmarks (E1-E7) -----------------------------------------------------------
step bench
BENCH_OUT=$RAW/bench python bench_jax.py all > $L/bench_jax.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$RAW/bench MODE=$m python bench_torch.py all > $L/bench_torch_$m.log 2>&1
  BENCH_OUT=$RAW/bench MODE=$m ATTN=manual python bench_torch.py block > $L/bench_torch_${m}_manualattn.log 2>&1
done
# variants: JAX eager in disable_jit (debug) style; fuse without the repeated-op heuristic;
# torch.compile with room for 24 shapes; two extra repeats of matmul and precision
BENCH_OUT=$RAW/bench/jax_disable_jit EAGER_STYLE=disable_jit python bench_jax.py chain fusion > $L/bench_jax_disable_jit.log 2>&1
BENCH_OUT=$RAW/bench/fuse_detect0 TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 MODE=fuse \
  python bench_torch.py chain block sync > $L/bench_fuse_detect0.log 2>&1
for p in medium high highest; do   # one precision per process (see bench_torch.exp_precision)
  BENCH_OUT=$RAW/bench/precision_per_process MODE=compile PRECISIONS=$p python bench_torch.py precision > $L/precision_compile_$p.log 2>&1
done
BENCH_OUT=$RAW/bench/recompile64 RECOMPILE_LIMIT=64 MODE=compile python bench_torch.py recompile > $L/bench_recompile64.log 2>&1
for r in 2 3; do
  BENCH_OUT=$RAW/bench/rep$r python bench_jax.py matmul precision > $L/rep${r}_jax.log 2>&1
  for m in strict fuse compile; do
    BENCH_OUT=$RAW/bench/rep$r MODE=$m python bench_torch.py matmul precision > $L/rep${r}_torch_$m.log 2>&1
  done
done

# ---- 2. where the programs come from: probes and XLA dumps ----------------------------------
step probe
BENCH_OUT=$RAW/probe python probe_fuse.py > $L/probe_fuse.log 2>&1
BENCH_OUT=$RAW/probe TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 python probe_fuse.py > $L/probe_fuse_detect0.log 2>&1
BENCH_OUT=$RAW/probe python probe_fanout.py > $L/probe_fanout.log 2>&1
BENCH_OUT=$RAW/probe TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 python probe_fanout.py > $L/probe_fanout_detect0.log 2>&1
D=$RAW/dumps
for m in strict fuse; do
  TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/mlp_$m" BENCH_OUT=$RAW/probe MODE=$m python bench_torch.py dump > $L/dump_mlp_$m.log 2>&1
done
TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/chain_fuse" BENCH_OUT=$RAW/probe/dump_chain MODE=fuse \
  python bench_torch.py chain > $L/dump_chain_fuse.log 2>&1
XLA_FLAGS="--xla_dump_to=$D/chain_jax --xla_dump_hlo_as_text" BENCH_OUT=$RAW/probe/dump_chain python bench_jax.py chain > $L/dump_chain_jax.log 2>&1

# ---- 3. MLP sweep: one config per process (clean peak memory on both sides) -----------------
step mlp
for wl in fwd train; do
  for n in 256 1024 4096 16384 65536; do
    for jm in jit plain; do
      BENCH_OUT=$RAW/mlp MLP_JAX_MODES=$jm MLP_WLS=$wl MLP_TOKENS=$n python mlp_jax.py > $L/mlp_jax_${jm}_${wl}_$n.log 2>&1
    done
    for m in strict fuse compile trainer; do
      [ $m = trainer ] && [ $wl = fwd ] && continue
      BENCH_OUT=$RAW/mlp MODE=$m MLP_WLS=$wl MLP_TOKENS=$n python mlp_torch.py > $L/mlp_torch_${m}_${wl}_$n.log 2>&1
    done
  done
done

# ---- 4. GPT training (bf16 unless noted) --------------------------------------------------
step train
T=$RAW/train
for s in 1 11 12; do
  BENCH_OUT=$T DATA_SEED=$s RUN_TAG=_seed$s python train_jax.py > $L/train_jax_seed$s.log 2>&1
  BENCH_OUT=$T DATA_SEED=$s RUN_TAG=_seed$s MODE=trainer python train_torch.py > $L/train_trainer_seed$s.log 2>&1
done
for m in compile fuse strict; do
  BENCH_OUT=$T RUN_TAG=_seed1 MODE=$m python train_torch.py > $L/train_${m}.log 2>&1
done
BENCH_OUT=$T RUN_TAG=_seed1_manualattn MODE=compile ATTN=manual python train_torch.py > $L/train_compile_manualattn.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_manualattn MODE=trainer ATTN=manual python train_torch.py > $L/train_trainer_manualattn.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_O2 MODE=strict EAGER_OPT_LEVEL=O2 python train_torch.py > $L/train_strict_O2.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_devbatch DEVICE_BATCHES=1 python train_jax.py > $L/train_jax_devbatch.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_devbatch DEVICE_BATCHES=1 MODE=trainer python train_torch.py > $L/train_trainer_devbatch.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_fp32 DTYPE=fp32 python train_jax.py > $L/train_jax_fp32.log 2>&1
BENCH_OUT=$T RUN_TAG=_seed1_fp32 DTYPE=fp32 MODE=trainer python train_torch.py > $L/train_trainer_fp32.log 2>&1

# ---- 5. numerical parity (fp32, precision highest) ----------------------------------------
step parity
BENCH_OUT=$RAW/parity python parity_jax.py > $L/parity_jax.log 2>&1
for m in strict fuse compile trainer; do
  BENCH_OUT=$RAW/parity MODE=$m python parity_torch.py > $L/parity_torch_$m.log 2>&1
done
python ../analysis/parity.py $RAW/parity > $L/parity_summary.log 2>&1
# ---- 6. XLA allow_excess_precision flipped on each side ----------------------------------
cd ..; bash scripts/run_excess.sh "$RUN"; cd bench
step ALL_DONE
