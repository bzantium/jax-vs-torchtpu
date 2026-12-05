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
| `issue_checks.tsv` | checks behind each upstream issue in docs/known_issues.md (`analysis/issue_checks.py`) |
| `excess_precision.tsv` | chain, MLP forward and block step with XLA `allow_excess_precision` flipped on each side |
| `env.tsv` | for every raw JSON of the main tag (`raw/v5e-torchtpu030-2026-12-02/`): git SHA, time, Python version and the non-default env vars it ran with |
| `raw/<run>/` | the JSON each script wrote (`_meta`: git SHA, Python, env vars), and the logs |

Profiler traces and XLA dumps are not committed (hundreds of MB); `scripts/run_all.sh`
regenerates them next to the JSON.

Raw runs: `raw/v5e-torchtpu030-2026-12-02/` (TorchTPU 0.3.0, the numbers quoted everywhere),
`raw/v5e-torchtpu030-ptmalloc-2026-12-02/` (a side pass without tcmalloc preloaded). The earlier
TorchTPU 0.2.0 run ([`raw/2026-12-01-v5e/`](https://github.com/bzantium/jax-vs-torchtpu/tree/e41c617c66f8b2ff864434fbf586a813055cd16b/results/raw/2026-12-01-v5e)) and the exploratory runs
before it (single repeats, fp32 training, the first version of the scripts,
[archive/2026-12-01](https://github.com/bzantium/jax-vs-torchtpu/tree/e41c617c66f8b2ff864434fbf586a813055cd16b/archive/2026-12-01)) are in git history. The 0.2.0-to-0.3.0 wheel probe is in
[archive/research-post/probe](../archive/research-post/probe/).

`scripts/run_fixes.sh` and `scripts/run_splash.sh` produced rows of the TorchTPU 0.2.0 run only;
they are in git history ([archive/2026-12-01/scripts](https://github.com/bzantium/jax-vs-torchtpu/tree/e41c617c66f8b2ff864434fbf586a813055cd16b/archive/2026-12-01/scripts)).

Known gaps in the records: the tag ran `run_excess.sh` with a block that has since been removed
(it repeated run_all.sh's trainer `devbatch` run, `bench_jax.py fusion`, `bench_torch.py recompile`
and `recompile64` with the same outputs), so `train/train_torch_trainer_seed1_devbatch.json`, the
JAX fusion and the recompile JSON in `bench/` are from that second pass (logs `fix_*.log`,
`train_trainer_devbatch.log`); the same code now runs them once in run_all.sh.
In the ptmalloc side pass
(`raw/v5e-torchtpu030-ptmalloc-2026-12-02/probe/`), `probe_detect0.json` and
`probe_detectdefault.json` have no `_meta` (they were rerun with it only in the main tag); no
sentence quotes them.

Logs: the tag's `logs/nb_<tag>.log` were named by run tag only, so runs of one tag in several
modes overwrote each other's log (`nb_seed1_h2dnb.log` is the DeferAndFuse run; the torch.compile
seed-1 and trainer seed-1 written-out `h2dnb` logs are gone, their JSON is intact);
`run_nonblocking.sh` now names logs `nb_<mode><tag>.log`. The trainer `seed11_noflash_h2dnb` row
(log `ff_trainer_nb_11.log`, 1924c33) ran by hand right after the nonblocking stage;
`run_flashflag.sh` now runs it.

Ad hoc stages in `raw/v5e-torchtpu030-2026-12-02/logs/progress.txt`: `samecode2` (logs `sc2_*.log`,
`_meta.git_sha` d6c0534) ran the matched-defaults rows and the JAX default dump that
`run_samecode.sh` runs from 093f91b on; `dumps_tagged` reran that script's four dumps and
`run_checks.sh`'s two compile dumps with a RUN_TAG each; `r14_reruns` ran the `*_drift` rows (the
same commands as `run_samecode.sh`, without its `H2D` export, which JAX ignores), the parity stage
of `run_all.sh` and the two `probe_fuse.py` runs, whose JSON replaced the earlier `parity/` and
`probe/` files (parity numbers and program counts unchanged, now with `_meta`; the probe ms moved
by up to 12%, and the earlier probe JSON is in git history at 11f7cf1).
