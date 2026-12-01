# JAX vs TorchTPU on one TPU v5e chip

The same models and inputs, run through JAX (`jax.jit` and op-by-op eager) and
[TorchTPU](https://torchtpu.readthedocs.io) 0.2.0 (strict eager, DeferAndFuse, `torch.compile`,
`SingleTraceTrainer`) on one TPU v5e chip, with profiles of what each one launches on the device.
Both compute the same math; how fast a step runs comes down to how many XLA programs it becomes
and what goes into them. This is a benchmark and analysis repo, not a library. The write-up is the
post [Same Math, Different Programs](https://bzantium.github.io/posts/jax-vs-torchtpu/).

## Results at a glance

![One transformer-block train step: JAX jit launches one XLA program, torch.compile 4, DeferAndFuse 24 and strict eager 65](docs/figures/timeline_block.png#gh-light-mode-only)
![One transformer-block train step: JAX jit launches one XLA program, torch.compile 4, DeferAndFuse 24 and strict eager 65](docs/figures/timeline_block-dark.png#gh-dark-mode-only)

XLA programs on the TPU over two train steps of one transformer block (B=8, S=512, d=1024, bf16),
from `jax.profiler` and `torch.profiler` traces on a Colab TPU v5e-1.

A char-level GPT (6 layers, d=384, seq 256, batch 64, bf16, AdamW), 1,000 steps from the same
weights and batches on both sides:

| Framework / mode | ms per step | MFU | XLA programs per step | Loss, last 100 steps |
|---|---:|---:|---:|---:|
| `jax.jit`, attention written out (scores in bf16) | **10.2** | **57.8%** | 1 | 1.46-1.48 (2 batch orders) |
| TorchTPU `SingleTraceTrainer` (SDPA, scores in bf16) | 11.2 | 52.6% | 1 | 1.39-1.56 (3 batch orders) |
| `jax.jit` with `jax.nn.dot_product_attention` (scores in fp32, the default) | 12.7 | 46.6% | 1 | 1.35-1.50 (3 batch orders) |
| `torch.compile(backend="tpu")`, attention written out | 21.4 | 27.6% | 5 | 1.43 |
| TorchTPU DeferAndFuse | 32.8 | 18.0% | 154 | 1.41 |
| `torch.compile(backend="tpu")` | 42.3 | 14.0% | 5 | 1.49 |
| TorchTPU strict eager (default) | 43.5 | 13.6% | 438 | 1.47 |

The default JAX and trainer rows don't do the same arithmetic: `jax.nn.dot_product_attention` stores the
attention scores in fp32 for bf16 inputs, TorchTPU's attention in the trainer stores them in bf16.
With bf16 scores JAX leads by 1.0 ms; that lead is TorchTPU's GELU lowering (`exp` and a divide
instead of `tanh`), and with ReLU in both the trainer is 4% ahead (9.9 against 10.3 ms). With
identical written-out attention code the trainer is 15% behind (12.1 against 10.2 ms), for a
reason not found. At seq 1024 and d 768, JAX with Pallas splash attention (46.7 ms) is 25% faster
than the trainer's best (62.1 ms, SDPA); splash doesn't run inside the trainer. Times are the mean
per step over 997 steps after 3 warmup steps, one run per row unless noted. All numbers, with the file each comes from: [docs/results.md](docs/results.md).

What the experiments show:

- **Whole-step programs win.** `jax.jit(train_step)` and `SingleTraceTrainer` (fwd + bwd +
  optimizer traced into one program) are fastest at every size of an MLP train step. The
  partly fused modes leave work unfused or the TPU waiting on the host.
- **DeferAndFuse cuts a graph at a deferred tensor shared by separate results.** A forward pass
  becomes one program; a train step, where forward activations feed the loss and several
  gradients, becomes many. A repeated-op heuristic also cuts loops
  (`TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0` turns it off).
- **torch.compile captures a train step as several graphs** (4 programs per block step, 5 per GPT
  step), and in the GPT most of its device time is layout copies around SDPA.
- **The math matches.** At fp32 and precision "highest", the step-0 loss of strict eager,
  torch.compile and the trainer equals JAX's and gradients agree to under 1e-5 (DeferAndFuse's
  parity run actually ran strict eager; see docs/results.md); `torch.optim.AdamW`, `torch.tpu.optimizers.AdamW` and
  `optax.adamw` agree to under 6e-7.
- **Defaults differ.** XLA's `allow_excess_precision` is on in JAX and off in TorchTPU; flipping it
  on either side moves a fused elementwise chain between 0.36 and 0.71 ms. PyTorch's persistent
  compile cache doesn't key on those settings (or on `set_float32_matmul_precision`), so a warm
  cache can hide them. TorchTPU lowers the tanh GELU with `exp` and a divide; JAX with that form
  matches torch.compile on the MLP forward pass, and with ReLU the two frameworks tie.

Surprises and workarounds: [docs/known_issues.md](docs/known_issues.md).

## Reproduce

Needs one TPU chip with JAX 0.11.2, torch 2.14.1, torch_tpu 0.2.0 and optax (all preinstalled on
the Colab TPU image). [docs/guide.md](docs/guide.md) shows how to drive a Colab runtime without
notebook cells.

```bash
git clone https://github.com/bzantium/jax-vs-torchtpu && cd jax-vs-torchtpu
export GIT_SHA=$(git rev-parse --short HEAD)
# the main experiments, one process per framework and mode
bash scripts/run_all.sh 2026-12-01-v5e
# the follow-ups: excess precision, fixes, DeferAndFuse probes, splash, attention precision,
# weight layout and GELU, the checks (graph breaks, launch barrier, SDPA copies), GPT defaults, size, compiled autograd
for s in excess fixes investigate splash attn_precision layout checks gpt_defaults scale compiled_autograd; do
  bash scripts/run_$s.sh 2026-12-01-v5e
done
```

Then, on any machine with [uv](https://docs.astral.sh/uv/):

```bash
uv run python analysis/summary.py results/raw/2026-12-01-v5e   # results/*.tsv and the tables in docs/results.md
bash scripts/figures.sh results/raw/2026-12-01-v5e               # docs/figures, light and dark
```


## Layout

| Path | What |
|---|---|
| `bench/` | everything that runs on the TPU: micro benchmarks (`bench_jax.py`, `bench_torch.py`), MLP sweep, GPT training, numerical parity, DeferAndFuse probes, `trace_stats.py` |
| `scripts/` | `run_all.sh` and the follow-up stages, `colab.py` (file transfer to a Colab runtime), `figures.sh` |
| `analysis/` | `summary.py` (raw JSON to TSVs and docs tables), `parity.py`, `timeline.py`, `op_breakdown.py`, `plots.py` |
| `results/` | TSVs behind every number, `env.tsv` (git SHA and env vars per result file), raw JSON per run ([README](results/README.md)) |
| `docs/` | `results.md`, `known_issues.md`, `guide.md`, `notes.md` (TPU and framework background), figures |
| `archive/` | the first exploratory runs and their report (`2026-12-01/`); the brief, plan, review ledger and journal of the research loop (`research-post/`) |

Profiler traces and HLO dumps are not committed (hundreds of MB); the scripts write them next to
the raw JSON.

## Development

```bash
uv run python -m unittest discover -s tests   # trace statistics and the FLOP/byte models
```

Figures are drawn with [plotkit](https://github.com/bzantium/plotkit) (pinned in
`pyproject.toml`).

## Acknowledgments

Measured on a Colab Pro TPU v5e-1 runtime. Built on [JAX](https://github.com/jax-ml/jax),
[optax](https://github.com/google-deepmind/optax), [PyTorch](https://pytorch.org) and
[TorchTPU](https://torchtpu.readthedocs.io).

## References

- TorchTPU: [execution model](https://torchtpu.readthedocs.io/en/0.2.0/torchtpu_execution_model/),
  [Introducing TorchTPU](https://pytorch.org/blog/introducing-torchtpu/)
- JAX: [asynchronous dispatch](https://docs.jax.dev/en/latest/async_dispatch.html),
  [just-in-time compilation](https://docs.jax.dev/en/latest/jit-compilation.html),
  [profiling](https://docs.jax.dev/en/latest/profiling.html),
  [Pallas splash attention](https://github.com/jax-ml/jax/tree/main/jax/experimental/pallas/ops/tpu/splash_attention)
- TPU hardware: [How to Scale Your Model](https://jax-ml.github.io/scaling-book/tpus/),
  [Cloud TPU v5e](https://docs.cloud.google.com/tpu/docs/v5e)
- Data: tiny-shakespeare from [karpathy/char-rnn](https://github.com/karpathy/char-rnn), downloaded
  at run time, not stored in this repository.

## License

MIT ([LICENSE](LICENSE)).
