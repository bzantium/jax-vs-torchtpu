#!/bin/bash
# MLP deep dive: JAX (eager, jit) and TorchTPU (strict, fuse, compile, trainer), each in its own process.
set -u
cd "$(dirname "$0")"
mkdir -p results_mlp logs_mlp
python mlp_jax.py > logs_mlp/jax.log 2>&1
for m in strict fuse compile trainer; do
  MODE=$m python mlp_torch.py > logs_mlp/torch_$m.log 2>&1
done
echo MLP_DONE
