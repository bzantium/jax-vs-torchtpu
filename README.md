# JAX vs TorchTPU on one TPU chip

How differently do JAX and [TorchTPU](https://torchtpu.readthedocs.io) turn Python into TPU work?
The same models and inputs run through JAX (`jax.jit`, op-by-op eager) and TorchTPU 0.2.0 (strict
eager, DeferAndFuse, `torch.compile`, `SingleTraceTrainer`) on one TPU v5e chip, with profiles of
what each one launches on the device. The write-up is a blog post on
[bzantium.github.io](https://bzantium.github.io) (draft in progress).

## Results at a glance

![What one train step launches on the TPU: JAX jit runs one XLA program per step, torch.compile 4, DeferAndFuse 24 and strict eager 65](docs/figures/timeline_block.png#gh-light-mode-only)
![What one train step launches on the TPU: JAX jit runs one XLA program per step, torch.compile 4, DeferAndFuse 24 and strict eager 65](docs/figures/timeline_block-dark.png#gh-dark-mode-only)

Char-level GPT (6 layers, d=384, seq 256, batch 64), bf16, 1,000 steps, identical weights and
batches on both sides:

| Framework / mode | ms per step | MFU | XLA programs per step | Final loss (last 100 steps) |
|---|---:|---:|---:|---:|
| TorchTPU `SingleTraceTrainer` | **11.2** | **52.6%** | 1 | 1.39-1.56 (3 batch orders) |
| JAX `jax.jit` | 12.7 | 46.6% | 1 (+1 tiny) | 1.35-1.50 (3 batch orders) |
| TorchTPU DeferAndFuse | 32.8 | 18.0% | 154 | 1.41 |
| `torch.compile(backend="tpu")` | 42.3 | 14.0% | 5 | 1.49 |
| ... with attention written as matmul + softmax | 21.4 | 27.6% | 5 | 1.43 |
| TorchTPU strict eager | 43.5 | 13.6% | 438 | 1.47 |

What drives the differences, each measured in [docs/results.md](docs/results.md):

- **Programs per step decide the speed.** A whole-step trace (`jax.jit`, `SingleTraceTrainer`) runs
  as one XLA program; per-op and partly fused modes leave TPU work unfused and pay a round trip to
  HBM per op.
- **DeferAndFuse cuts its graphs at fan-out.** A deferred tensor with two or more consumers becomes
  a graph boundary. A forward pass fuses into one program; a train step, where backward reuses the
  forward activations, splits into many. A separate repeated-op heuristic also splits loops
  (`TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0` turns it off).
- **`torch.compile` breaks graphs** at `optimizer.zero_grad`, the optimizer step and
  `loss.backward()`, and treats `F.scaled_dot_product_attention` as an opaque unit.
- **Numerics match.** At fp32 and precision "highest", every TorchTPU mode's step-0 loss equals
  JAX's and gradients agree to under 1e-5; `torch.optim.AdamW`, `torch.tpu.optimizers.AdamW` and
  `optax.adamw` agree to under 6e-7. bf16 runs drift apart after a few steps by rounding, inside
  the run-to-run band.
- **Defaults differ.** XLA's `allow_excess_precision` is on in JAX and off in TorchTPU; turning it
  off in JAX makes a fused elementwise chain exactly as slow as TorchTPU's (0.36 -> 0.71 ms).
  Turning it on in TorchTPU did not change TorchTPU's speed anywhere we measured. `torch.compile`
  ignored `torch.set_float32_matmul_precision` (always one bf16 pass).

All numbers: [docs/results.md](docs/results.md). Surprises and workarounds:
[docs/known_issues.md](docs/known_issues.md).

## Reproduce

On a TPU host (a Colab TPU runtime works; [docs/guide.md](docs/guide.md) shows how without notebook
cells):

```bash
git clone https://github.com/bzantium/jax-vs-torchtpu && cd jax-vs-torchtpu
GIT_SHA=$(git rev-parse --short HEAD) bash scripts/run_all.sh 2026-12-01-v5e   # ~1 hour on v5e-1
```

Then, on any machine with [uv](https://docs.astral.sh/uv/):

```bash
uv run python analysis/summary.py results/raw/2026-12-01-v5e   # results/*.tsv, tables in docs/results.md
bash scripts/figures.sh                                          # docs/figures (plotkit, light + dark)
uv run python -m unittest discover -s tests
```

## Layout

| Path | What |
|---|---|
| `bench/` | everything that runs on the TPU: micro benchmarks (`bench_jax.py`, `bench_torch.py`), MLP sweep, GPT training, parity, DeferAndFuse probes, `trace_stats.py` |
| `scripts/` | `run_all.sh` (every experiment, one process per framework/mode), `run_excess.sh`, `colab.py` (file transfer to a Colab runtime), `figures.sh` |
| `analysis/` | `summary.py` (raw JSON to TSV and docs tables), `parity.py`, `timeline.py`, `plots.py` |
| `results/` | TSVs behind every number, raw JSON per run with git SHA and env vars ([README](results/README.md)) |
| `docs/` | `results.md`, `known_issues.md`, `guide.md`, `notes.md` (TPU and framework background), figures |
| `archive/2026-12-01/` | the first exploratory runs and their report |

Figures are drawn with [plotkit](https://github.com/bzantium/plotkit), the shared style of the
blog's figures.
