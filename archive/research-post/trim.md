# Trim after the post is final

The post ([Same Math, Different Programs](https://bzantium.github.io/posts/jax-vs-torchtpu/),
`_posts/2026-12-02-jax-vs-torchtpu.md`) is published and its TorchTPU 0.3.0 revision is merged, so
this repo is cut down to what a reader needs to check and rerun it. Nothing here rewrites history;
deleted files stay in git history (last on main at `e41c617`).

## Reference trace

Links from the post into the repo, all kept: `#reproduce` (README heading), `docs/results.md`,
`docs/results.md#a-larger-gpt-seq-1024`, `docs/results.md#xla-allow_excess_precision`. The
post's figures are copies in the blog (`/img/posts/20261202/`), drawn from `results/*.tsv` and
`results/timeline_block.json` by `scripts/figures.sh`.

Every number in the post and the README is in `docs/results.md`; its AUTO tables come from
`analysis/summary.py results/raw/v5e-torchtpu030-2026-12-02` (TorchTPU 0.3.0). The hand-written
text there also quotes the tcmalloc-off side pass (`results/raw/v5e-torchtpu030-ptmalloc-2026-12-02`)
and cites the TorchTPU 0.2.0 run once, for a run that is not quoted (the GELU form on the GPT,
which diverged).

| Post section | `docs/results.md` | Scripts | Raw (`v5e-torchtpu030-2026-12-02/`) |
|---|---|---|---|
| One chip, six execution modes; From 10.2 to 46.9 ms | GPT training | `bench/train_*.py`, `scripts/run_all.sh` | `train/` |
| One program per operator; jax.jit | E1, E6, E7 | `bench/bench_jax.py`, `bench/bench_torch.py`, `analysis/timeline.py` | `bench/` |
| Deferring work: DeferAndFuse | Where DeferAndFuse cuts graphs | `bench/probe_fuse.py`, `bench/probe_fanout.py` | `probe/` |
| Capturing graphs: torch.compile | E5, Checks | `scripts/run_checks.sh`, `run_investigate.sh`, `run_compiled_autograd.sh` | `checks/`, `investigate/`, `compiled_autograd/` |
| One program per step: SingleTraceTrainer | MLP sweep, GPT training | `bench/mlp_*.py`, `scripts/run_h2d.sh`, `run_nonblocking.sh` | `mlp/`, `train/` |
| What is left at one program | Splash attention, A larger GPT, XLA allow_excess_precision, Numerical parity | `scripts/run_attn_precision.sh`, `run_scale.sh`, `run_excess.sh`, `run_samecode.sh`, `run_flashflag.sh`, `bench/parity_*.py` | `train_scale/`, `excess/`, `parity/`, `train/` |

## Table

| Path | Files | Size | Decision | Reason |
|---|---:|---:|---|---|
| `README.md`, `LICENSE`, `pyproject.toml`, `uv.lock`, `.gitignore` | 5 | | keep | the post links `#reproduce`; README gets a "What's here" map |
| `bench/` | 16 | 91 KB | keep | everything that runs on the TPU for the post's numbers |
| `scripts/` except `probe_torchtpu_diff.sh` | 21 | 38 KB | keep | `run_all.sh`, `run_followups.sh` and the stages they call, install, env, figures, `colab.py` (the guide), `check_secrets.sh` |
| `scripts/probe_torchtpu_diff.sh` | 1 | 3.5 KB | archive | the 0.2.0-to-0.3.0 wheel and changelog probe; for the next version update, not for a rerun |
| `analysis/` | 11 | 71 KB | keep | tables, HLO counters cited in `docs/results.md`, figures, cover |
| `tests/` | 3 | 7.5 KB | keep | pipeline and claim tests |
| `docs/results.md`, `known_issues.md`, `guide.md` | 3 | 90 KB | keep | linked by the post and the README |
| `docs/notes.md` | 1 | 16 KB | keep | the README links it (the `non_blocking` change, TPU background); two links into the deleted folders now point at git history |
| `docs/figures/` post and README figures | 18 | 2.26 MB | keep | used by the post (blog copies) and the README |
| `docs/figures/cover.png` | 1 | 206 KB | keep | the chosen cover (the blog's `cover-programs.png`) |
| `docs/figures/cover_isometric.png` | 1 | 206 KB | delete | byte-identical to `cover.png` |
| `docs/figures/cover_hero_number.png`, `cover_split.png`, `cover_sheet.png` | 3 | 323 KB | delete | unchosen candidates and their contact sheet; `analysis/cover.py` redraws them |
| `results/*.tsv`, `results/*.json`, `results/README.md` | 20 | | keep | the tables and figure data behind `docs/results.md` |
| `results/raw/v5e-torchtpu030-2026-12-02/` | 593 | 3.81 MB | keep | the run every number comes from |
| `results/raw/v5e-torchtpu030-ptmalloc-2026-12-02/` | 239 | 1.10 MB | keep | `docs/results.md` quotes it (the run without tcmalloc) |
| `results/raw/2026-12-01-v5e/` | 544 | 3.44 MB | delete | the TorchTPU 0.2.0 run; no number in the post or README comes from it since the 0.3.0 revision (Gate A: no 0.2.0 comparison). The upstream issues it found carry their own repros, and `issue_checks.tsv` rechecks them on 0.3.0 |
| `results/probe/torchtpu030/` | 3 | 11 KB | archive | the probe's output (upstream changelog, wheel diff, 0.2.0 SDPA lowering) |
| `archive/2026-12-01/` | 226 | 1.10 MB | delete | the first exploratory runs (single repeats, fp32 training, first scripts); superseded, the post links none of it |
| `docs/brief.md`, `plan.md`, `ledger.md`, `journal.md`, `gate_a.md` | 5 | 97 KB | archive | research-post state; the brief takes later Published or Announced updates |
| `docs/reviews/` (R10, R12-R16) | 21 | 38 KB | archive | review records; local `~/project/...` paths in the prompt files are made repo-relative on the move |
| `archive/research-post/README.md` | 1 | | archive | replaced by `archive/research-post/INDEX.md` |
| `docs/trim.md` (this file) | 1 | | archive | moved to `archive/research-post/` once applied |

## Counts

| | Files | Size |
|---|---:|---:|
| Before | 1,736 | 13.82 MB |
| Deleted | 774 | 5.06 MB |
| Moved to `archive/research-post/` | 30 (+ this table) | 0.15 MB |
| After | 963 | 8.77 MB |

Links and mentions fixed: `README.md` (the 0.2.0 run line, the Layout rows), `docs/guide.md`,
`docs/results.md` (the diverged-run citation), `docs/notes.md`, `results/README.md` (raw runs,
the archived scripts, the probe row). Run scripts are left byte-identical, even where a comment
names the 0.2.0 run (`scripts/run_investigate.sh`).

## Verify (on the `trim` branch)

- `uv run python -m unittest discover -s tests`: 13 tests OK.
- `bash scripts/check_secrets.sh`: only the `COLAB_URL` / `COLAB_TOKEN` placeholders in
  `scripts/colab.py` and `docs/guide.md`, as on main. A scan of all history for personal paths,
  tokens and keys found nothing else.
- Reproduce dry-run: `bash -n` on every script in `scripts/`, `py_compile` on `bench/` and
  `analysis/` (the bench scripts need jax and torch_tpu, so `--help` does not run on CPU).
- `analysis/summary.py results/raw/v5e-torchtpu030-2026-12-02` and `analysis/issue_checks.py`
  regenerate `docs/results.md`, the TSVs and `issue_checks.tsv` with no diff.
- Links: every relative link and anchor in the repo's Markdown resolves; the post's `#reproduce`,
  `docs/results.md` and its two anchors exist on the branch.
