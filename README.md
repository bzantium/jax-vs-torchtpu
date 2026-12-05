# JAX vs TorchTPU on one TPU v5e chip

The same models and inputs, run through JAX 0.12.1 (`jax.jit` and op-by-op eager) and
[TorchTPU](https://torchtpu.readthedocs.io) 0.3.0 on torch 2.15.0 (strict eager, DeferAndFuse,
`torch.compile`, `SingleTraceTrainer`) on one TPU v5e chip, with profiles of what each one launches
on the device. At fp32 both compute the same math (same step-0 loss, gradients within 1e-5); at
bf16 their defaults differ (attention precision, excess precision, the GELU lowering). How fast a
step runs comes down to how many XLA programs it becomes and what goes into them. This is a benchmark and analysis repo, not a library. The
write-up is the post [Same Math, Different Programs](https://bzantium.github.io/posts/jax-vs-torchtpu/).
An earlier run on TorchTPU 0.2.0 is in git history ([`results/raw/2026-12-01-v5e/`](https://github.com/bzantium/jax-vs-torchtpu/tree/e41c617c66f8b2ff864434fbf586a813055cd16b/results/raw/2026-12-01-v5e)).

## Results at a glance

![One transformer-block train step: JAX jit launches one XLA program, torch.compile 5, DeferAndFuse 22 and strict eager 65](docs/figures/timeline_block.png#gh-light-mode-only)
![One transformer-block train step: JAX jit launches one XLA program, torch.compile 5, DeferAndFuse 22 and strict eager 65](docs/figures/timeline_block-dark.png#gh-dark-mode-only)

XLA programs on the TPU over two train steps of one transformer block (B=8, S=512, d=1024, bf16),
from `jax.profiler` and `torch.profiler` traces on a Colab TPU v5e-1.

A char-level GPT (6 layers, d=384, seq 256, batch 64, bf16, AdamW), 1,000 steps from the same
weights and batches on both sides:

| Framework / mode | ms per step | MFU | XLA programs per step | loss, last 100 steps |
|---|---:|---:|---:|---:|
| `jax.jit`, attention written out (scores in bf16) | **10.19** | **58.0%** | 1 | 1.395 |
| `SingleTraceTrainer`, libtpu flash-attention rewrite off | 12.18 | 48.5% | 1 | 1.391 |
| `jax.jit`, `jax.nn.dot_product_attention` (default) | 12.69 | 46.6% | 1 | 1.447 |
| `SingleTraceTrainer` | 14.66 | 40.3% | 1 | 1.451 |
| `torch.compile`, attention written out | 18.37 | 32.2% | 5 | 1.433 |
| DeferAndFuse | 23.43 | 25.2% | 169 | 1.422 |
| strict eager | 39.35 | 15.0% | 444 | 1.550 |
| `torch.compile` | 46.94 | 12.6% | 6 | 1.421 |

Batch order 1; every row also ran with batch order 11 (JAX's default also
with 12), and the orders agreed to within 0.25 ms. TorchTPU batches copied with `.to("tpu", non_blocking=True)` (rows with a plain
`.to("tpu")` are in [docs/results.md](docs/results.md)); "flash-attention rewrite off" is
`LIBTPU_INIT_ARGS=--xla_tpu_enable_flash_attention=false`. MFU against the v5e's 197 bf16 TFLOP/s. JAX's
program count leaves out a 0.001 ms input-staging program (`jit_stage`) that runs next to each step.

What the experiments show:

- **Whole-step programs win.** `jax.jit(train_step)` and `SingleTraceTrainer` (fwd + bwd +
  optimizer traced into one program) are fastest at every size of an MLP train step.
- **On TorchTPU 0.3.0, copy batches with `non_blocking=True`.** A blocking `.to("tpu")` now
  synchronizes the whole stream (see [docs/notes.md](docs/notes.md) for the code), so the host
  can't run ahead: the trainer's GPT step is 17.7 ms with it and 14.7 ms without.
- **The trainer's attention is a custom kernel now.** Its SDPA lowering writes the softmax in the
  form libtpu rewrites into an online-softmax Pallas call (6 per step), with 36 copies tied to it.
  With that rewrite off (`--xla_tpu_enable_flash_attention=false`) the step is 2.5 ms faster at
  sequence 256 and 0.6 ms slower at 1024. With the same written-out attention on both sides, JAX
  stays 22% ahead; 8% with excess precision off in both, 6% with ReLU instead of GELU in both.
- **DeferAndFuse cuts a graph at a deferred tensor shared by separate results** (the rule is
  inferred from the probes, not documented). A forward pass becomes one program (two for the
  block's SDPA forward with the default repeated-op heuristic); a train step becomes many (169 on
  the GPT). The repeated-op heuristic also cuts loops (`TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0`
  turns it off).
- **torch.compile captures a train step as several graphs** (5 programs per block step, 6 per GPT
  step). In the GPT its compiled step ties 72 layout copies to SDPA, and writing attention out
  takes the step's device time from 46.0 to 17.3 ms.
- **The math matches.** At fp32 and precision "highest", the step-0 loss of every TorchTPU mode
  equals JAX's and gradients agree to under 1e-5; `torch.optim.AdamW`,
  `torch.tpu.optimizers.AdamW` and `optax.adamw` agree to under 6e-7.
- **Defaults differ.** XLA's `allow_excess_precision` is on in JAX and off in TorchTPU; flipping it
  on either side moves a fused elementwise chain between 0.36 and 0.71 ms on the device. PyTorch's persistent
  compile cache doesn't key on it, so a warm cache can hide it. TorchTPU lowers the tanh GELU with
  `exp` and a divide.

All numbers, with the file each comes from: [docs/results.md](docs/results.md).


## Reproduce

Needs one TPU chip (the numbers here: a Colab TPU v5e-1) and this exact stack, installed over
whatever the image ships: JAX/jaxlib 0.12.1 with libtpu 0.0.53.2, torch 2.15.0 (CPU build),
torch_tpu 0.3.0, with optax 0.2.8 and Python 3.13 from the image. `scripts/install_tpu.sh`
installs and checks JAX, libtpu, torch and torch_tpu. Every
bench process, JAX included, runs with tcmalloc preloaded (`LD_PRELOAD`, set by `scripts/env_tpu.sh`),
as torch_tpu 0.3.0's import warning asks.
[docs/guide.md](docs/guide.md) shows how to drive a Colab runtime without notebook cells.

```bash
git clone https://github.com/bzantium/jax-vs-torchtpu && cd jax-vs-torchtpu
bash scripts/install_tpu.sh
# pip install "jax[tpu]==0.12.1" jaxlib==0.12.1
# pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
# pip install torch-tpu==0.3.0 torch==2.15.0 --extra-index-url https://download.pytorch.org/whl/cpu
export GIT_SHA=$(git rev-parse --short HEAD)
TAG=v5e-torchtpu030-2026-12-02
# the main experiments, one process per framework and mode
bash scripts/run_all.sh $TAG
# the follow-ups: HLO dumps, attention precision, weight layout and GELU, the checks (graph breaks,
# launch barrier, SDPA copies), GPT defaults, a larger GPT, compiled autograd, the upstream issues,
# the non_blocking copy, libtpu's flash-attention flag and the same-code check
bash scripts/run_followups.sh $TAG
```

Then, on any machine with [uv](https://docs.astral.sh/uv/):

```bash
TAG=v5e-torchtpu030-2026-12-02
uv run python analysis/summary.py results/raw/$TAG        # results/*.tsv and the tables in docs/results.md
uv run python analysis/issue_checks.py results/raw/$TAG   # results/issue_checks.tsv
bash scripts/figures.sh results/raw/$TAG                  # docs/figures, light and dark
```


## What's here

Where each part of the [post](https://bzantium.github.io/posts/jax-vs-torchtpu/) comes from. Every
number is in [docs/results.md](docs/results.md), built from `results/*.tsv` by `analysis/summary.py`;
raw JSON is under `results/raw/v5e-torchtpu030-2026-12-02/` ([results/README.md](results/README.md)).

| Post section | `docs/results.md` section | Scripts | Raw folder |
|---|---|---|---|
| One chip, six execution modes; From 10.2 to 46.9 ms on the same GPT | GPT training | `bench/train_jax.py`, `bench/train_torch.py`, `scripts/run_all.sh` | `train/` |
| One program per operator; One program per function: jax.jit | E1, E6, E7 | `bench/bench_jax.py`, `bench/bench_torch.py`, `analysis/timeline.py` | `bench/` |
| Deferring work: DeferAndFuse | Where DeferAndFuse cuts graphs | `bench/probe_fuse.py`, `bench/probe_fanout.py` | `probe/` |
| Capturing graphs: torch.compile | E5, Checks | `scripts/run_checks.sh`, `scripts/run_investigate.sh`, `scripts/run_compiled_autograd.sh` | `checks/`, `investigate/`, `compiled_autograd/` |
| One program per step: SingleTraceTrainer | MLP sweep, GPT training | `bench/mlp_jax.py`, `bench/mlp_torch.py`, `scripts/run_h2d.sh`, `scripts/run_nonblocking.sh` | `mlp/`, `train/` |
| What is left at one program: attention and defaults | Splash attention, [A larger GPT](docs/results.md#a-larger-gpt-seq-1024), [XLA allow_excess_precision](docs/results.md#xla-allow_excess_precision), Numerical parity | `scripts/run_attn_precision.sh`, `run_scale.sh`, `run_excess.sh`, `run_samecode.sh`, `run_flashflag.sh`, `bench/parity_*.py` | `train_scale/`, `excess/`, `parity/`, `train/` |

Figures: `scripts/figures.sh` runs `analysis/plots.py`, `diagrams.py`, `animations.py` and `cover.py`
into `docs/figures/`. The upstream issues are rechecked by `analysis/issue_checks.py`
(`results/issue_checks.tsv`, [docs/known_issues.md](docs/known_issues.md)).

## Layout

| Path | What |
|---|---|
| `bench/` | everything that runs on the TPU: micro benchmarks (`bench_jax.py`, `bench_torch.py`), MLP sweep, GPT training, numerical parity, DeferAndFuse probes, `trace_stats.py` |
| `scripts/` | `run_all.sh` and the follow-up stages, `colab.py` (file transfer to a Colab runtime), `figures.sh` |
| `analysis/` | `summary.py` (raw JSON to TSVs and docs tables), `issue_checks.py`, HLO counters (`hlo_copies.py`, `hlo_dtypes.py`, `score_dtypes.py`), `parity.py`, `timeline.py`, `plots.py`, `cover.py`, `diagrams.py`, `animations.py` |
| `results/` | TSVs behind every number, `env.tsv` (git SHA and env vars per result file), raw JSON per run ([README](results/README.md)) |
| `docs/` | `results.md`, `known_issues.md`, `guide.md`, `notes.md` (TPU and framework background), figures |
| `archive/research-post/` | the research loop's state (brief, plan, ledger, journal, reviews) and the 0.2.0-to-0.3.0 probe ([INDEX](archive/research-post/INDEX.md)) |

Profiler traces and HLO dumps are not committed (hundreds of MB); the scripts write them next to
the raw JSON.

## Known issues

Surprises, workarounds and the upstream issues filed from them, with their status on 0.3.0:
[docs/known_issues.md](docs/known_issues.md).

## Development

```bash
uv run python -m unittest discover -s tests   # trace statistics, FLOP/byte models, table regeneration, the headline claims
```

No linter is configured for this repo.

Figures are drawn with [plotkit](https://github.com/bzantium/plotkit) (pinned in
`pyproject.toml`).

## Acknowledgments

Measured on a Colab Pro TPU v5e-1 runtime. Built on [JAX](https://github.com/jax-ml/jax),
[optax](https://github.com/google-deepmind/optax), [PyTorch](https://pytorch.org) and
[TorchTPU](https://torchtpu.readthedocs.io).

## References

- TorchTPU: [execution model](https://torchtpu.readthedocs.io/en/latest/torchtpu_execution_model/),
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
