# Round 14 (Phase 4 repo review) merged gaps

Lenses: reproduce, readme, provenance, code, publish (research-repo review.js lens texts; the lens
prompts are not kept because they carry absolute local paths). Reviewed at commit d6c0534.

| id | lens | kind | sev | gap |
|---|---|---|---|---|
| R14-1 | publish, readme, code, reproduce | publish | high | absolute local home paths in tracked docs/gate_a.md and docs/reviews/*/ (commits a36d8d1, 4e3de4a, eaa3aff, unpushed); the repo is PUBLIC |
| R14-2 | publish | publish | high | Colab container host names in profiler lines of raw logs (3 hosts; one already on public main from the 0.2.0 run) |
| R14-3 | publish | publish | medium | post's links point at public main and tag v1.0, which hold the 0.2.0 state |
| R14-4 | readme | readme | medium | README bullet "most of torch.compile's device time is layout copies" not measured on 0.3.0 |
| R14-5 | code | code | medium | summary.py wipes every TSV/AUTO table on a wrong or partial run dir and exits 0; plots.py then crashes |
| R14-6 | code | code | medium | dump runs in run_samecode.sh and run_checks.sh overwrite each other's JSON (no RUN_TAG) |
| R14-7 | code, reproduce, provenance | reproduce | medium | run_followups.sh lacks samecode and claims an order that progress.txt doesn't show |
| R14-8 | code | code | medium | run_fixes.sh, run_splash.sh dead on 0.3.0 |
| R14-9 | code | code | medium | tests don't exercise the pipeline or the main claim |
| R14-10 | reproduce | reproduce | medium | laptop block needs $TAG set only in the TPU block |
| R14-11 | reproduce | reproduce | medium | guide.md tar command fails (excludes after operands; 'dumps' vs dumps*) |
| R14-12 | provenance | provenance | medium | no source column per TSV row |
| R14-13 | provenance | provenance | medium | run tag not in _meta/env.tsv; env.tsv covers only the main tag; ptmalloc numbers quoted from raw only |
| R14-14 | provenance | provenance | medium | the tag mixes two runtimes; same-code ratios pair session-2 trainer rows with session-1 JAX rows, no drift row |
| R14-15 | provenance | provenance | medium | parity_summary.json has no _meta and its npz inputs are gitignored |
| R14-16 | provenance | provenance | medium | seq-1024 loss sentence 2.50-2.51 no longer true with seeds 11/12 |
| R14-17 | readme | readme | low | README Layout table doesn't match the tree (working files, analysis scripts) |
| R14-18 | readme, provenance | readme | low | excess-precision bullet mixes device and queued times |
| R14-19 | readme, reproduce, provenance | readme | low | JAX programs per step 1 in README vs 2 in train.tsv, unexplained |
| R14-20 | readme | readme | low | guide.md Knobs and What runs miss H2D, ACT, GPT_*, ATTN values, follow-up stages |
| R14-21 | readme | readme | low | results/README.md misses issue_checks.tsv, probe/, the three raw runs |
| R14-22 | readme | readme | low | no Known issues section |
| R14-23 | readme | publish | low | TORCHINDUCTOR_CACHE_DIR /tmp path recorded in _meta |
| R14-24 | code | code | low | cover message hard-codes 444 |
| R14-25 | reproduce | reproduce | low | README says install_tpu.sh checks optax and Python; it doesn't |
| R14-26 | reproduce | readme | low | results.md cites analysis/*.txt that live under results/raw/<tag>/analysis/ |
| R14-27 | reproduce, provenance | code | low | devbatch trainer run written twice, second overwrites |
| R14-28 | reproduce | code | low | summary.py 'wrote' lists results/ not what it wrote |
| R14-29 | provenance | code | low | probe_fuse.py JSON has no _meta |
| R14-30 | provenance | provenance | low | four post numbers rounded from 2-decimal TSV, 0.1 high |
| R14-31 | provenance | readme | low | DeferAndFuse idle "3.4 ms in every variant" is 3.4-3.9 |
| R14-32 | provenance | provenance | low | 0.2.0 file with _meta.git_sha "rerun-compile-block" |
