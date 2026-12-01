#!/bin/bash
# Follow-ups to the first run (see RESULTS.md "Open items"). Each run in its own process.
#   1. Training comparison: same char-level GPT in JAX and four TorchTPU modes, with traces.
#   2. Repeat matmul + precision 3x per framework/mode (was a single run).
#   3. DeferAndFuse: profile the chain, and rerun with repeated-op detection off.
#   4. torch.compile recompile test with a higher Dynamo recompile limit.
#   5. TorchTPU XLA dump through other knobs.
set -u
cd "$(dirname "$0")"
R=results_followup
mkdir -p $R logs_followup
L=logs_followup

# 1. training
BENCH_OUT=$R python train_jax.py > $L/train_jax.log 2>&1
for m in strict fuse compile trainer; do
  BENCH_OUT=$R MODE=$m python train_torch.py > $L/train_torch_$m.log 2>&1
done
echo TRAIN_DONE

# 2. repeats
for r in 1 2 3; do
  BENCH_OUT=$R/rep$r python bench_jax.py matmul precision > $L/rep${r}_jax.log 2>&1
  for m in strict fuse compile; do
    BENCH_OUT=$R/rep$r MODE=$m python bench_torch.py matmul precision > $L/rep${r}_torch_$m.log 2>&1
  done
done
echo REPEAT_DONE

# 3. DeferAndFuse
BENCH_OUT=$R python bench_jax.py chainprof > $L/chainprof_jax.log 2>&1
for m in strict fuse compile; do
  BENCH_OUT=$R MODE=$m python bench_torch.py chainprof > $L/chainprof_torch_$m.log 2>&1
done
BENCH_OUT=$R/fuse_norepeat TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 MODE=fuse \
  python bench_torch.py chain block sync chainprof > $L/fuse_norepeat.log 2>&1
echo FUSE_DONE

# 4. recompile limit
BENCH_OUT=$R/recompile64 RECOMPILE_LIMIT=64 MODE=compile python bench_torch.py recompile > $L/recompile64.log 2>&1
echo RECOMPILE_DONE

# 5. XLA dumps for TorchTPU
rm -rf dumps_followup && mkdir dumps_followup
for m in strict fuse; do
  BENCH_OUT=$R/dump DUMP_DIR=dumps_followup/opts_$m MODE=$m python bench_torch.py dump > $L/dump_opts_$m.log 2>&1
done
D=$PWD/dumps_followup
TORCH_TPU_INTERNAL_XLA_OPTIONS="--xla_dump_to=$D/env1 --xla_dump_hlo_as_text" MODE=strict BENCH_OUT=$R/dump_env1 \
  python bench_torch.py fusion > $L/dump_env1.log 2>&1
TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=$D/env2,xla_dump_hlo_as_text=true" MODE=strict BENCH_OUT=$R/dump_env2 \
  python bench_torch.py fusion > $L/dump_env2.log 2>&1
LIBTPU_INIT_ARGS="--xla_jf_dump_to=$D/jf" MODE=strict BENCH_OUT=$R/dump_jf \
  python bench_torch.py fusion > $L/dump_jf.log 2>&1
TORCH_TPU_INTERNAL_DUMP_MLIR_PASSES_TO=$D/mlir MODE=strict BENCH_OUT=$R/dump_mlir \
  python bench_torch.py fusion > $L/dump_mlir.log 2>&1
for d in dumps_followup/*; do
  echo "$d files=$(find $d -type f | wc -l) after_opt=$(find $d -name '*after_optimizations.txt' | wc -l)"
done | tee $R/dump_counts.txt
echo ALL_DONE
