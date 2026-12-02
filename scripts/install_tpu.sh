#!/bin/bash
# The exact software stack of the TorchTPU 0.3.0 runs (docs/brief.md, Gate A 2026-12-02), installed
# over whatever the TPU image ships. Run once on the TPU host before run_all.sh.
#   bash scripts/install_tpu.sh
# TORCH_VERSION=2.14.1 installs that torch instead (the attribution run, docs/plan.md E30).
set -eux
TV=${TORCH_VERSION:-2.15.0}
python -m pip install -q "jax[tpu]==0.12.1" "jaxlib==0.12.1"        # libtpu 0.0.53.*
python -m pip install -q torch==$TV --index-url https://download.pytorch.org/whl/cpu
python -m pip install -q torch-tpu==0.3.0 torch==$TV --extra-index-url https://download.pytorch.org/whl/cpu  # keeps the CPU torch
test -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 || apt-get install -y -q libtcmalloc-minimal4  # preloaded by scripts/env_tpu.sh
python -m pip list 2>/dev/null | grep -Ei "^(jax|jaxlib|libtpu|torch|torch.tpu|torch_tpu|optax|flax|numpy) "
python -c "
import torch, jax, importlib.metadata as m
assert torch.__version__ == '$TV+cpu', torch.__version__
assert m.version('torch-tpu') == '0.3.0' and jax.__version__ == '0.12.1', (m.version('torch-tpu'), jax.__version__)
assert m.version('libtpu').startswith('0.0.53'), m.version('libtpu')
print('ok', torch.__version__, m.version('torch-tpu'), jax.__version__, m.version('libtpu'))"
