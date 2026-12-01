#!/bin/bash
# Run every experiment for JAX and the three TorchTPU modes, each in its own process.
# Then rerun the MLP "fusion" experiment with an XLA dump to count compiled modules.
set -u
cd "$(dirname "$0")"
mkdir -p results logs

python bench_jax.py all > logs/jax.log 2>&1
for m in strict fuse compile; do
  MODE=$m python bench_torch.py all > logs/torch_$m.log 2>&1
done

# Count what the compiler built for the same MLP block.
rm -rf dumps && mkdir dumps
XLA_FLAGS="--xla_dump_to=dumps/jax --xla_dump_hlo_as_text" python bench_jax.py fusion > logs/dump_jax.log 2>&1
for m in strict fuse compile; do
  XLA_FLAGS="--xla_dump_to=dumps/torch_$m --xla_dump_hlo_as_text" \
  LIBTPU_INIT_ARGS="--xla_dump_to=dumps/torch_$m --xla_dump_hlo_as_text" \
  MODE=$m python bench_torch.py fusion > logs/dump_torch_$m.log 2>&1
done
for d in dumps/*; do
  echo "$d modules=$(ls $d 2>/dev/null | grep -c 'after_optimizations.txt')"
done | tee results/dump_counts.txt
echo ALL_DONE
