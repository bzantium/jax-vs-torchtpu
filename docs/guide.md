# Running the benchmarks

Everything runs on one TPU chip. The numbers in this repo come from a Colab TPU v5e-1 runtime
(Colab Pro). A Cloud TPU VM with one v5e or v6e chip works the same way.

## Software

The Colab TPU image already has everything in its system Python:

| Package | Version used |
|---|---|
| jax / jaxlib | 0.11.2 |
| libtpu | 0.0.50 |
| torch | 2.14.1 (+cpu wheel) |
| torch_tpu | 0.2.0 |
| optax / flax | 0.2.8 / 0.11.2 |
| numpy | 2.4.6 |

On a fresh TPU VM, install the same versions (`pip install jax[tpu] torch torch_tpu optax`).
JAX and TorchTPU share the same libtpu, and only one process can hold the TPU at a time. Run one
framework per process; `scripts/run_all.sh` does that.

## On Colab without a notebook

The runs here never used notebook cells for the experiments. Files go up over the runtime's
Jupyter contents API, and a kernel only starts the driver as a subprocess:

```bash
# 1. Upload the code. COLAB_URL / COLAB_TOKEN are the runtime's proxy URL and token
#    (connection info of the runtime; the token lasts about an hour).
export COLAB_URL=https://8080-...prod.r.colab.dev COLAB_TOKEN=...
for d in bench scripts analysis; do python scripts/colab.py put $d content/jvt/$d; done
```

```python
# 2. In any kernel on the runtime: start the driver in the background and poll it.
import subprocess
p = subprocess.Popen("cd /content/jvt && GIT_SHA=<sha> bash scripts/run_all.sh 2026-12-01-v5e "
                     "> /content/run_all.out 2>&1", shell=True)
print(open("/content/jvt/results/raw/2026-12-01-v5e/logs/progress.txt").read())
```

```bash
# 3. Pack the raw results on the runtime (skip traces and dumps unless you need them), then
#    download them and build the tables.
#    tar czf /content/raw.tgz -C /content/jvt results/raw --exclude='trace_*' --exclude='dumps'
python scripts/colab.py get content/raw.tgz /tmp/raw.tgz && tar xzf /tmp/raw.tgz
python analysis/summary.py results/raw/2026-12-01-v5e      # results/*.tsv + docs/results.md tables
bash scripts/figures.sh                                     # docs/figures/*.png (light and dark)
```

A full `run_all.sh` takes about 50 minutes on a v5e-1. Each stage writes a line to
`logs/progress.txt`.

## What runs

| Stage | Scripts | Output |
|---|---|---|
| bench | `bench_jax.py`, `bench_torch.py` (E1-E7, each torch mode; variants: block with written-out attention, fuse with the repeated-op heuristic off, compile with `recompile_limit=64`, JAX `disable_jit`, two extra matmul/precision repeats, compile precision one setting per process) | `raw/<run>/bench/` |
| probe | `probe_fuse.py`, `probe_fanout.py`, MLP and chain XLA dumps | `raw/<run>/probe/`, `raw/<run>/dumps/` |
| mlp | `mlp_jax.py` (jit, plain eager), `mlp_torch.py` (strict, fuse, compile, trainer), one config per process | `raw/<run>/mlp/` |
| train | `train_jax.py`, `train_torch.py`: char-level GPT, 1000 steps, bf16 (seeds 1/11/12 for JAX and trainer; compile, fuse, strict; written-out attention; strict at `-O2`; device-resident batches; fp32) | `raw/<run>/train/` |
| parity | `parity_jax.py`, `parity_torch.py`, `analysis/parity.py`: step-0 loss and gradients, AdamW on fixed gradients (fp32, precision highest) | `raw/<run>/parity/` |

## Knobs

| Env var | Where | Meaning |
|---|---|---|
| `MODE` | torch scripts | `strict`, `fuse`, `compile`, `trainer` (train and MLP only) |
| `EAGER_STYLE` | `bench_jax.py` | `plain` (default; call without jit) or `disable_jit` |
| `PIPELINE_K` | all | calls per sync for the `*_pipe` numbers (default 20) |
| `ATTN` | `bench_torch.py`, `train_torch.py` | `sdpa` (default) or `manual` (matmul + masked softmax) |
| `DTYPE` | train, parity | `bf16` (train default) or `fp32` |
| `DATA_SEED`, `STEPS` | train | batch order seed (default 1), steps (default 1000) |
| `DEVICE_BATCHES=1` | train | upload all batches before the loop |
| `EAGER_OPT_LEVEL=O2` | `train_torch.py` | compile strict-eager programs at -O2 |
| `ADAMW_FUSED=1` | `train_torch.py` | `torch.optim.AdamW(fused=True)` |
| `RECOMPILE_LIMIT` | `bench_torch.py` | `torch._dynamo.config.recompile_limit` |
| `PRECISIONS` | `bench_torch.py precision` | run only these float32 matmul precision settings |
| `TORCH_TPU_DEFER_AND_FUSE=1` | TorchTPU | set by `MODE=fuse` |
| `TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0` | TorchTPU | turn off DeferAndFuse's repeated-op heuristic |
| `TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=DIR"` | TorchTPU | dump HLO (one flag only, see known issues) |
| `XLA_FLAGS="--xla_dump_to=DIR --xla_dump_hlo_as_text"` | JAX | dump HLO |

## Reading a trace

`bench/trace_stats.py STEPS DIR` summarizes a profile from either framework: XLA programs launched
per step, device busy time, idle gaps inside a step, and the gap between steps (host sync and
Python). Open the same directories in XProf for the full timeline: `xprof --port 8791 DIR`.
