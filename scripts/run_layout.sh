#!/bin/bash
# Weight layout: nn.Linear's (out, in) against (in, out), on both sides, for the MLP forward (E4).
#   timing: TorchTPU strict/fuse/compile with WEIGHT_LAYOUT=in_out, JAX with WEIGHT_LAYOUT=out_in
#           (the defaults, TorchTPU out_in and JAX in_out, are in run_all.sh's E4)
#   HLO:    optimized-HLO dumps of all four (layout x framework) MLP forward programs, to see how
#           each compiler handles the transposed weight
#   GIT_SHA=... bash scripts/run_layout.sh RUN_NAME
set -u
cd "$(dirname "$0")/.."
source scripts/env_tpu.sh
RAW=$PWD/results/raw/${1:?run name}; L=$RAW/logs; O=$RAW/layout; D=$RAW/dumps_layout
mkdir -p $L $O $D
export GIT_SHA=${GIT_SHA:-unknown}
cd bench
echo "[$(date +%H:%M:%S)] layout" | tee -a $L/progress.txt
for m in strict fuse compile; do
  BENCH_OUT=$O/in_out WEIGHT_LAYOUT=in_out MODE=$m python bench_torch.py fusion > $L/layout_${m}_in_out.log 2>&1
done
BENCH_OUT=$O/out_in WEIGHT_LAYOUT=out_in python bench_jax.py fusion > $L/layout_jax_out_in.log 2>&1
for wl in out_in in_out; do
  # the fusion experiment itself (not bench_torch.py dump, which compiles a different program)
  for m in fuse compile; do
    TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/torch_${m}_$wl" BENCH_OUT=$O/dump_$wl WEIGHT_LAYOUT=$wl MODE=$m \
      python bench_torch.py fusion > $L/layout_dump_${m}_$wl.log 2>&1
  done
  XLA_FLAGS="--xla_dump_to=$D/jax_$wl --xla_dump_hlo_as_text" BENCH_OUT=$O/dump_$wl WEIGHT_LAYOUT=$wl \
    python bench_jax.py fusion > $L/layout_dump_jax_$wl.log 2>&1
done
# the activation fused into the second matmul, against layout (MLP forward timing only)
for act in relu gelu_sigmoid; do
  for wl in out_in in_out; do
    BENCH_OUT=$O/act_${act}_$wl ACT=$act WEIGHT_LAYOUT=$wl python bench_jax.py fusion > $L/layout_act_jax_${act}_$wl.log 2>&1
    if [ $act = relu ]; then
      for m in fuse compile; do
        BENCH_OUT=$O/act_${act}_$wl ACT=$act WEIGHT_LAYOUT=$wl MODE=$m python bench_torch.py fusion > $L/layout_act_${m}_${act}_$wl.log 2>&1
      done
    fi
  done
done
echo "[$(date +%H:%M:%S)] LAYOUT_DONE" | tee -a $L/progress.txt
