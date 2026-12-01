#!/bin/bash
# Remaining open items + config audit. Each run in its own process. Results in results_rem/.
set -u
cd "$(dirname "$0")"
R=results_rem; L=logs_rem; D=$PWD/dumps_rem
mkdir -p $R $L $D

# A. Where DeferAndFuse cuts the block step (nn modules vs plain ops, repeated-op heuristic on/off)
BENCH_OUT=$R python probe_fuse.py > $L/probe.log 2>&1
BENCH_OUT=$R TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 python probe_fuse.py > $L/probe_detect0.log 2>&1
echo A_DONE

# B. JAX eager without disable_jit (JAX's normal op-by-op mode)
BENCH_OUT=$R EAGER_STYLE=plain python bench_jax.py chain fusion > $L/jax_eager_plain.log 2>&1
BENCH_OUT=$R MLP_JAX_MODES=plain RUN_TAG=_plain python mlp_jax.py > $L/mlp_jax_plain.log 2>&1
echo B_DONE

# C. GPT training in pure bf16 (params, AdamW state, compute; CE in fp32)
export DTYPE=bf16
BENCH_OUT=$R RUN_TAG=_bf16 python train_jax.py > $L/train_jax_bf16.log 2>&1
for m in trainer compile strict fuse; do
  BENCH_OUT=$R MODE=$m RUN_TAG=_bf16 python train_torch.py > $L/train_torch_${m}_bf16.log 2>&1
done
BENCH_OUT=$R MODE=compile ATTN=manual RUN_TAG=_bf16_manualattn python train_torch.py > $L/train_torch_compile_bf16_manualattn.log 2>&1
BENCH_OUT=$R MODE=fuse TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 RUN_TAG=_bf16_detect0 python train_torch.py > $L/train_torch_fuse_bf16_detect0.log 2>&1
BENCH_OUT=$R MODE=strict EAGER_OPT_LEVEL=O2 RUN_TAG=_bf16_O2 python train_torch.py > $L/train_torch_strict_bf16_O2.log 2>&1
BENCH_OUT=$R MODE=strict ADAMW_FUSED=1 RUN_TAG=_bf16_fusedadamw python train_torch.py > $L/train_torch_strict_bf16_fusedadamw.log 2>&1
for s in 11 12; do
  BENCH_OUT=$R DATA_SEED=$s RUN_TAG=_bf16_seed$s python train_jax.py > $L/train_jax_bf16_seed$s.log 2>&1
done
BENCH_OUT=$R MODE=trainer DATA_SEED=11 RUN_TAG=_bf16_seed11 python train_torch.py > $L/train_torch_trainer_bf16_seed11.log 2>&1
unset DTYPE
echo C_DONE

# D. HLO dumps: fp32 'medium' matmul (strict/compile 2x slower) and the 8000 matmul dip
for m in strict fuse compile; do
  TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/prec_$m" MODE=$m BENCH_OUT=$R/d_prec_$m \
    python bench_torch.py precision > $L/dump_prec_$m.log 2>&1
  TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/mm8000_$m" MATMUL_SIZES=8000 MODE=$m BENCH_OUT=$R/d_mm_$m \
    python bench_torch.py matmul > $L/dump_mm_$m.log 2>&1
done
XLA_FLAGS="--xla_dump_to=$D/prec_jax --xla_dump_hlo_as_text" BENCH_OUT=$R/d_prec_jax python bench_jax.py precision > $L/dump_prec_jax.log 2>&1
XLA_FLAGS="--xla_dump_to=$D/mm8000_jax --xla_dump_hlo_as_text" MATMUL_SIZES=8000 BENCH_OUT=$R/d_mm_jax python bench_jax.py matmul > $L/dump_mm_jax.log 2>&1
echo D_DONE

# E. HLO dumps of the chain: fuse (one graph, heuristic off) vs compile vs JAX jit
TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/chain_fuse" MODE=fuse \
  BENCH_OUT=$R/d_chain_fuse python bench_torch.py chain > $L/dump_chain_fuse.log 2>&1
TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/chain_compile" MODE=compile BENCH_OUT=$R/d_chain_compile \
  python bench_torch.py chain > $L/dump_chain_compile.log 2>&1
XLA_FLAGS="--xla_dump_to=$D/chain_jax --xla_dump_hlo_as_text" BENCH_OUT=$R/d_chain_jax python bench_jax.py chain > $L/dump_chain_jax.log 2>&1
echo E_DONE

# F. JAX peak memory per MLP config (memory_stats has no reset, so one process per config)
for wl in fwd train; do
  for n in 1024 16384 65536; do
    BENCH_OUT=$R/mem MLP_JAX_MODES=jit MLP_WLS=$wl MLP_TOKENS=$n RUN_TAG=_mem_${wl}_$n python mlp_jax.py > $L/mem_${wl}_$n.log 2>&1
  done
done
echo ALL_DONE
