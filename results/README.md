# Results

Every number in [docs/results.md](../docs/results.md), the README and the blog post comes from a
file here. Rebuild the TSVs (and the tables in docs/results.md) from raw JSON with
`python analysis/summary.py results/raw/<run>`.

| File | What |
|---|---|
| `chain.tsv` | E1: 128 elementwise ops, `tensor` (runtime scalars) and `const` (Python scalars), per mode |
| `matmul.tsv` | E2: bf16 matmul TFLOP/s, median/min/max over 3 runs, plus queued-calls throughput |
| `precision.tsv` | E3: fp32 matmul time and error per precision setting |
| `fusion.tsv` | E4: MLP forward, programs per call and device time |
| `layout.tsv` | E4 follow-up: MLP forward device time by activation (GELU forms, ReLU) and weight layout |
| `recompile.tsv` | E5: 24 sequence lengths, first and cached pass |
| `block.tsv` | E6: transformer-block train step, timing and trace statistics |
| `sync.tsv` | E7: a host read every step |
| `fuse_probe.tsv` | DeferAndFuse graph splits: fan-out cases and the E6 block |
| `mlp.tsv` | MLP fwd/train sweep over token counts: latency, throughput, roofline, memory, trace, error |
| `train.tsv` | char-level GPT training runs: step time, MFU, losses, trace statistics |
| `train_scale.tsv` | the GPT at seq 1024 (`scripts/run_scale.sh`): JAX attention variants, the trainer, ReLU |
| `mlp_relu.tsv` | MLP train step with ReLU instead of GELU, JAX jit and the trainer (`run_scale.sh`) |
| `timeline_block.json` | XLA-program timeline of the E6 block step per mode, from `analysis/timeline.py` (for the figure) |
| `train_losses.json` | loss per step for every training run (for the plots) |
| `parity.tsv` | step-0 gradient and AdamW parity of each TorchTPU mode against JAX |
| `excess_precision.tsv` | chain, MLP forward and block step with XLA `allow_excess_precision` flipped on each side |
| `env.tsv` | for every raw JSON: git SHA, time, Python version and the non-default env vars it ran with |
| `raw/<run>/` | the JSON each script wrote (`_meta`: git SHA, Python, env vars), and the logs |

Profiler traces and XLA dumps are not committed (hundreds of MB); `scripts/run_all.sh`
regenerates them next to the JSON. Earlier exploratory runs (single repeats, fp32 training, the
first version of the scripts) are in [archive/2026-12-01](../archive/2026-12-01/).
