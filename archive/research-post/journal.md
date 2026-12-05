# Journal

## Rounds 1-3: experiments and draft, 2026-12-01 (before the skill)

- **Ran:** E1-E16 (docs/plan.md).
- **Compute:** about 6 h on Colab v5e-1.
- **Review:** PR #1 review; three revision passes on the draft; ledger D0-1..6.
- **Decisions:** title, cover A, no dead ends, attention precision included (user).
- **Next:** draft review (stage draft, round 4) with the research-post review workflow.

## Round 4: draft review, 2026-12-01

- **Ran:** review workflow, stage draft (17 gaps kept, 0 refuted: 1 high, 7 medium, 9 low).
- **Decisions:** D4-1..3 run within the cap (E17-E19); D4-6 answered from existing profile data
  rather than a new breakdown run (the post now says the rest is not broken down).

## Round 5: experiments, 2026-12-01

- **Ran:** E17-E19 (`scripts/run_gpt_defaults.sh`, about 6 min of TPU).
- **Compute:** about 0.2 h (total about 6.5 h).
- **Result:** with ReLU on both sides the trainer is 4% faster than JAX (9.88 vs 10.25 ms): the
  1.0 ms gap with scores matched is the GELU lowering. Excess precision matched: either side wins
  depending on the setting. H5 holds in a stronger form; the post's "JAX faster either way" was
  replaced by the one-at-a-time table.
- **Decisions:** the JAX exp/divide-GELU GPT run diverged (NaN from step ~800); not quoted, ReLU
  answers the question. The device-batch slowdown stays a caveat (cause not found) rather than a
  longer investigation: it's off the promise.
- **Next:** draft review round 6.

## Round 6: draft review, 2026-12-01

- **Ran:** review workflow, stage draft (18 gaps kept, 1 dropped: 1 high, 5 medium, 12 low).
- **Decisions:** D6 experiments E20 (size) and E21 (MLP ReLU) pass the "would the post change"
  test: E20 decides whether the 10% bound and the trainer advice hold beyond one size, E21 whether
  "the compiler decides" names the GELU. D6 repeats for close GPT rows answered from existing
  batch-order runs (timings within 0.02 ms) instead of new repeats. Trainer SDPA copies answered
  from the existing dump (analysis/hlo_copies.py), no run.
- **Scope rules adopted mid-run (skill update):** plan gets serves/thread; parked: device-batch
  slowdown, the (out,in) x exp-GELU mechanism, torch.compile written-out breakdown.
- **Compute by thread so far:** T4 about 3.6 h, T5 1.3 h, T2 0.5 h, T1 0.5 h, T3 0.3 h, T6 0.1 h
  (total about 6.6 h incl. E20-E21 estimate). T4 is over 30% of the run's compute: it is the
  promise's own comparison (H5), so it stays.
- **Next:** E20-E21 results; fix D6 text gaps; review round 8 with the scope lens.

## Round 7: experiments, 2026-12-01

- **Ran:** E20 (GPT seq 1024, 7 runs incl. a JAX splash follow-up), E21 (MLP ReLU).
- **Compute:** about 0.25 h (total about 6.9 h; by thread: T4 3.8 h, T5 1.35 h).
- **Result:** E21: the MLP sweep's 9% one-program gap is the GELU (within 1% with ReLU). E20: at
  seq 1024 the attention kernel decides: trainer SDPA 62.1 ms beats JAX default 81.5 and JAX
  written-out 65.5, but JAX splash 46.7 is 25% faster, and splash can't run in the trainer.
- **Decisions:** added the JAX splash run to E20 (second level on the size question, would change
  the guidance); judged it a narrowing of H5, not a contradiction of the promise (the kernel is
  "what goes into each program"), so no stop. TL;DR, defaults section and guidance updated.
- **Next:** draft review round 8 (third and last draft round), with the scope lens.

## Round 8: draft review, 2026-12-01 (third and last draft round)

- **Ran:** review workflow with the scope lens (16 gaps kept, 0 dropped: 0 high, 7 medium, 9 low).
- **Decisions:** D8-6 (same-code attention slower in TorchTPU) parked: a third level of "why"
  under the attention thread; the post states the gap and that it isn't a default. D8-7
  (compiled autograd) run: it would change the torch.compile guidance either way. D8-10 dropped
  as low. Scope trims: GELU section rewritten without the layout dead-end arc, DeferAndFuse
  repeated-op paragraph shortened, device-batch attempt cut, size thread closed and parked.

## Round 9: experiments, 2026-12-01

- **Ran:** E22 (`scripts/run_compiled_autograd.sh`, about 4 min of TPU).
- **Compute:** about 0.1 h (total about 7.0 h; by thread: T4 3.8 h, T5 1.35 h, T3 0.4 h).
- **Result:** compiled autograd changes nothing: autograd.grad() is unsupported inside torch.compile
  with it on; still 4 / 5 programs.
- **Decisions:** no further draft review round (limit of 3 reached; no high gap open). Remaining
  low gaps listed for Gate B.
- **Next:** Phase 4 (README, publish checklist, preview, blog PR and /code-review, LinkedIn draft).

## Phase 4, 2026-12-01

- README updated to the final findings; publish checklist: secret scan clean, no private paths,
  fresh clone (CPU) reproduces every TSV, AUTO table and figure byte for byte. Full fresh-clone
  TPU run (about 2 h) needs approval (over the remaining cap).
- Blog: branch rebased on main, draft PR bzantium/bzantium.github.io#42, /code-review: 2 important
  (FINAL placeholders visible; future date), both pending user decisions; 5 nits, 4 fixed, 1 (MFU
  rounding) checked and left.
- **Next:** Gate B.

## Gate B follow-up, 2026-12-02

- **User:** chose the isometric cover; approved the full fresh-clone run.
- **Ran:** `git clone` of a bundle of experiments/followups at b01bb63 on the Colab runtime (the
  repo is private), then the post's commands as written: run_all.sh my-run and the ten follow-up
  stages. Started 15:01 runtime time.
- **Next:** compare results/raw/my-run against 2026-12-01-v5e and write the post's paragraph.

## Round 10: update to TorchTPU 0.3.0, plan, 2026-12-02

- **Trigger:** user asked whether anything changes on TorchTPU 0.3.0 and to improve the post.
  The post is merged but not announced (user): revise in place. State files moved back from
  archive/research-post/ to docs/; work on branch `update/torchtpu-0.3.0` from main (all earlier
  branches, including `animation`, are merged into main).
- **Ran:** CPU probes only: `scripts/probe_torchtpu_diff.sh` (results/probe/torchtpu030/),
  the upstream changelog, the docs pages, the upstream issue states, Colab read-only calls (Pro
  tier, V5E1 and V6E1 eligible, no runtime running); the docs have /en/0.2.0/ and /en/latest/, /en/0.3.0/ returns 404.
- **Compute:** 0 h of TPU.
- **Found:** bundled XLA commit changed; Kiln is new in 0.3.0; splash still lacks setup_context;
  trainer gradient path unchanged for plain tensors; 0.2.0 trainer SDPA at seq 256 was XLA ops;
  `_meta` records no package versions (C1). The Gate B fresh-clone run (journal, 2026-12-02)
  left no results in the repo: its outcome is unknown, and E25/E26 from a clean checkout replace it.
- **Decisions (before review; the control and cost were revised below):** hold JAX at 0.11.2 so only torch_tpu changes (closer to the question "what did
  0.3.0 change"); rerun the whole pipeline rather than only the changelog-touched rows, because
  the XLA commit changed under every lowering and the cost is about 1.5 h; add a 0.2.0 control on
  the same runtime before and after, so runtime drift isn't read as a release change.
- **Review:** plan review round 10 (5 lenses as subagents, no Workflow tool in this session;
  docs/reviews/R10/): 21 findings merged; skeptics confirmed 17 (3 high, 11 medium, 3 low),
  refuted 1 (S3), 3 low kept unverified. Ledger P10-1..20.
- **Decisions after review:** the 0.2.0 control runs once, after the 0.3.0 runs, and covers every
  TorchTPU row the version table cites (P10-1, P10-18), rather than twice for the GPT only; JAX
  rows are rerun on the new tag, since every ratio needs both sides from one runtime (S3
  refuted); compiled autograd kept (2 min) so no 0.2.0-only number stays in a 0.3.0 post
  (P10-19); torch held at 2.14.1, with torch 2.15 asked at Gate A (P10-8); per-row "moved" rule
  fixed before the runs (P10-2). Revised total 1.8 h, proposed cap 3 h.
- **Note:** the upstream issues #7277-#7280 (filed 2026-12-01) say they were reproduced on
  torch_tpu 0.3.0 with torch 2.15.0 on a v5e-1, but no raw results of those runs are in this repo.
- **Next:** consistency check of the state files against docs/gate_a.md, then Gate A. After
  approval: C1, C6, C2, C3, C5 (code, CPU test), then E23 on a fresh runtime.

## Round 10 (continued): Gate A answers, 2026-12-02

- **Decisions (user):** no 0.2.0-vs-0.3.0 comparison in the post, so E24 and C3 are dropped and
  the post simply moves to 0.3.0 numbers; front matter `date` becomes the revision date. Q5 in
  gate_a.md was flagged as wrong by the user (see below).
- **Q5 check:** the issue bodies (#7277-#7280) each end with "(torch_tpu 0.3.0, torch 2.15.0,
  TPU v5e-1 ...)", and known_issues.md says "reproduced on 0.3.0", but no 0.3.0 run is in
  results/. Waiting for the user on which is wrong.
- **Still open for approval:** torch pin, JAX pin, compute cap, V5E1 fallback.
- **Compute cap (user):** plan for about 3 h on Colab v5e-1; hard ceiling 6 h for the whole
  0.3.0 update. Estimate after dropping E24 is about 1.45 h.
- **JAX version (user):** latest on PyPI, jax/jaxlib 0.12.1 (2026-11-18). `jax[tpu]==0.12.1` pins
  `libtpu==0.0.53.*` (latest 0.0.53.2), which satisfies torch-tpu 0.3.0's `libtpu>=0.0.50`, so the
  libtpu conflict from the probe goes away. JAX rows are remeasured too (the full run_all covers
  both frameworks); JAX 0.12.1's GSPMD removal does not touch single-chip runs.

## Round 11: experiments on the new stack, 2026-12-02

- **Gate A (user, 2026-12-02):** recorded in docs/brief.md (Gate A for the 0.3.0 update): latest
  PyPI stack (jax/jaxlib 0.12.1 + libtpu 0.0.53.2, torch 2.15.0+cpu, torch_tpu 0.3.0); no
  0.2.0-vs-0.3.0 comparison (E24, C3 dropped); C2 on 0.3.0 now; 3 h planned, 6 h ceiling; v5e-1
  only, back off and retry; delete runtimes when idle; post date = revision date.
- **Code (CPU):** C1 (`_meta` records package versions and host; env.tsv columns), C2
  (`scripts/run_issue_checks.sh`, `bench/issue_sgd.py`, `analysis/issue_checks.py`), C5
  (`analysis/hlo_dtypes.py`), C6 (trainer written-out GPT in run_all; investigate, gpt_defaults
  trimmed; E27 dump in run_scale; `scripts/run_followups.sh`), C4 (`scripts/install_tpu.sh`,
  README Reproduce and docs/guide.md pinned). Pipeline test passes.
- **Positive controls from existing 0.2.0 data (no TPU):** `analysis/issue_checks.py` on the
  2026-12-01 dumps finds the exp/divide GELU in strict and fuse MLP dumps (#7277 reproduces on
  0.2.0); `analysis/hlo_dtypes.py` on the 2026-12-01 GPT dumps gives JAX 18 fp32-output matmuls,
  trainer 0 (the post's sentence). So both checks are known to detect the finding.
- **Session 1 (TPU):** create_runtime V5E1: 2 timeouts and 1 UNAVAILABLE from 18:13 KST, then
  allocated at 18:17 KST (runtime r-6a5f84ef). E23: image ships Python 3.13.18, jax 0.11.2,
  torch 2.14.1+cpu, torch_tpu 0.2.0, libtpu 0.0.50, optax 0.2.8; host AMD EPYC 7B13, 24 cores,
  47 GB RAM. `scripts/install_tpu.sh` installed and asserted the pinned stack; a 4096 bf16 matmul
  ran on the TPU. torch_tpu 0.3.0 warns at import that tcmalloc is not preloaded ("host
  performance may be degraded"); the image has `libtcmalloc_minimal.so.4` but no LD_PRELOAD.
- **First pass, no preload:** 18:19 KST, `run_all.sh` (GIT_SHA fd42731) without preloading
  tcmalloc. Stopped at 18:51 KST after the train stage (bench, probe, mlp, train complete;
  parity just started), and retagged `v5e-torchtpu030-ptmalloc-2026-12-02` (its JSON `trace`
  paths still name the old tag). Side check only.
- **Decision (user, via coordinator, 18:50 KST):** torch_tpu's own warning
  (`torch_tpu/_tcmalloc_check.py`) asks for tcmalloc, and research-repo's measure.md says each
  side runs the way its docs recommend, so the headline runs preload
  `libtcmalloc_minimal.so.4` for every bench process, JAX included (`scripts/env_tpu.sh`, sourced
  by every run script; `LD_PRELOAD` in `_meta`). The no-preload pass is a side check: if
  host-bound rows move a lot between the two, the post gets one sentence; otherwise nothing.
  Extra spend: the 32 min first pass.
- **Early observations from the no-preload pass (to re-check on the main run):** block program
  counts torch.compile 5 (post: 4), DeferAndFuse 22 (post: 24), strict 65; GPT trainer 17.7 ms
  (post: 11.2) with 14.6 ms device time and host dispatch about equal to the step (it was 1.9
  ms), trainer with attention written out 15.2 ms; JAX 12.7 ms unchanged; torch.compile 48.8 ms
  (6 programs), DeferAndFuse 26.7 (169), strict 41.4 (444). With batches already on the device
  the trainer's host dispatch drops to 2.2 ms (step 24.3 ms, 2 programs), so in the normal loop
  the host blocks on each step's host-to-device batch copy. DeferAndFuse probe table unchanged
  (U6 holds). MLP sweep close to the post (JAX 182, trainer 167 TFLOP/s at 65,536 tokens).
- **Second pass (main tag), with tcmalloc:** started 18:52 KST, `run_all.sh
  v5e-torchtpu030-2026-12-02` then `run_followups.sh`, GIT_SHA 40d0584.
- **Main tag, first look (with tcmalloc):** GPT trainer 17.66 / 17.61 / 17.65 ms (three batch
  orders) against JAX 12.69 / 12.70 / 12.70 (default attention): U8's first part is false (the
  post says 11.2 against 12.7). Trainer device time 14.57 ms; host dispatch 17.35 ms per step,
  so the host waits on each step. With attention written out the trainer is 15.29 ms (device
  12.38). Parity holds (U5: identical first-step loss 4.905652, worst gradient 6.4e-6). C5 on the
  new dumps: JAX 18 fp32-output matmuls, trainer 0 (U7's mechanism holds). The trainer's 0.3.0
  step now has 6 `tpu_custom_call`s (a Pallas attention kernel; 0.2.0 at seq 256 had none) and
  124 copies, 36 of them tied to `scaled_dot_product_fused_attention_overrideable` (0.2.0: 6).
  tcmalloc against no preload: block and GPT rows within 0-5% (correction, round 12 review: GPT rows the post quotes are within 5%, but the strict block moved 7% and the device-batch trainer 12% the other way, 24.3 without against 27.2 ms with tcmalloc; MLP short rows moved as much in JAX, so noise) (DeferAndFuse GPT 25.4 against
  26.7 ms, the largest), so E28 gives at most one sentence.
- **Judgment (recorded, flagged for Gate B):** the promise's last clause ("with one program on
  both sides, what remains are defaults and the attention kernel") still covers the trainer's
  device-time change: it is the attention kernel 0.3.0 picks at seq 256. The new host wait per
  step is a launch-side cost, the post's first cost. So this is a failed hypothesis (U8, and
  the TL;DR and defaults table that rest on it), which the brief's map says to rewrite, not a
  refuted promise; the run continues. E29 (non_blocking batch copy) decides whether the host
  wait is avoidable in user code.
- **Follow-ups and E29 (main tag):** all stages exit 0. E29: with the batch copy
  `non_blocking=True` the trainer's step is 14.66 ms (device 14.57, host dispatch 1.84 ms, as on
  0.2.0); pinned memory changes nothing more; strict eager 39.4 against 40.7 ms. So on 0.3.0 the
  plain `.to("tpu")` of each batch blocks the host until the device catches up.
- **Defaults table on the new stack (GPT, seq 256):** defaults JAX 12.7 / trainer 17.7 (14.7
  with non_blocking); fp32 scores 12.7 / 18.7-18.8; same written-out code 10.2 / 15.3-15.5;
  bf16 scores (JAX written out, trainer SDPA) 10.2 / 17.7; ReLU 10.2 / 16.2. JAX is ahead in
  every row, by 16-60% (device time alone: 10.16 against 12.38 ms with identical code). The
  post's "matching defaults moves the winner back and forth" and H5's 10% bound do not hold.
  seq 1024: JAX splash 45.7, trainer SDPA 77.9 (0.2.0: 62.1), JAX default 78.6, JAX written out
  65.4, trainer written out 83.6. Program counts: GPT strict 444 (438), DeferAndFuse 169 (154),
  torch.compile 6 (5); block torch.compile 5 (4), DeferAndFuse 22 (24). MLP forward: torch.compile
  0.192 ms device against JAX 0.201 (the post says TorchTPU is 40-55% slower there).
- **Upstream findings (C2, 0.3.0 + torch 2.15.0):** #7277 holds (exp/divide GELU), #7278 holds
  (splash in the trainer: setup_context error), #7280 holds (cold off 0.727, cold on 0.381,
  warm on with the cold-off cache 0.732 ms), Sgd in the trainer still fails; #7279 does not
  reproduce as filed: no cudnn op under torch.compile any more (SDPA is
  `scaled_dot_product_fused_attention_overrideable`), though torch.compile's SDPA step is still
  48.4 ms against 19.3 written out, with 72 copies tied to attention. The exit-time segfault
  (exit 139) is gone (exit 0). No 0.2.0 control was run for #7279: the 2026-12-01 dumps already
  show the cudnn op on 0.2.0 (the positive control comes from existing data).
- **Compute:** session 1, runtime r-6a5f84ef from 18:17 to 20:04 KST (deleted), 1.78 h of v5e-1
  (no-preload pass 0.53 h, main pass and follow-ups 1.15 h, E29 and packing 0.1 h). By thread:
  T7 1.78 h. Total for the update 1.78 h of 3 h planned (6 h ceiling).
- **Decision: stop and ask.** With all rows in, the trainer is behind JAX in every matched row
  and the defaults no longer explain the gap; the post's comparison section, its TL;DR, H5 and
  the GELU section (torch.compile now faster than JAX on the MLP forward) all turn. That is the
  promise's last clause ("what remains are defaults and the attention kernel"), so per the
  skill's exit rule and the user's instruction the run stops before the review, the rewrite and
  the PRs, and asks for the new promise. Supersedes the earlier "run continues" judgment, which
  was made on the first rows only. Trust check in the Gate B report. Runtime deleted; no
  runtime is running.
- **Next:** user decides the promise (docs/gate_b in the report); then the experiments review
  (round 12), the rewrite on `update/torchtpu-0.3.0` in the blog repo, figures, PRs.

## Round 11 (continued): user decision, attribution run, 2026-12-02

- **User (via coordinator):** options 1 and 3 approved (docs/brief.md, "User decision after the
  round 11 stop"). E30 added to the plan: torch 2.14.1 under torch_tpu 0.3.0 on the moved rows,
  with a torch 2.15.0 reference row on the same runtime so runtime drift isn't read as torch.

## Round 12: experiments review (2026-12-02 20:12-20:25 KST)

Five lenses as subagents (no Workflow tool), merged into 20 rows, three skeptic subagents.
Verdicts in `docs/reviews/R12/`, ledger E12-1..20. Real and high: E12-1 (every TorchTPU row but the
default still carries the blocking copy), E12-2 (the same-code gap mixes the excess-precision
default: ~22% with JAX on and TorchTPU off, ~8% with both off), E12-3 (the attention kernel does not
explain the trainer's gap to JAX's default at seq 256; the approved wording "explained by the batch
copy and the new attention kernel" needs narrowing: the copy wait explains ~3 of the 5 ms, the rest
is the same-code gap; the kernel explains how the trainer's own SDPA compares with its written-out
path). E12-3 changes the approved conclusion's wording, so it goes to Gate B as a flagged change.
Fixes: `scripts/run_nonblocking.sh` (every quoted TorchTPU GPT row with H2D=nonblocking, trainer
written-out with excess precision on, two more orders at seq 1024), `scripts/run_gelu_dump.sh`
(torch.compile MLP dump in both layouts for #7277), run_attrib.sh rows aligned (non_blocking,
compile, fuse, JAX drift row; manual32 and relu dropped), issue_checks.py keeps dump-built rows.
Estimated extra compute ~0.35 h, inside the E30 session (total plan ~2.8 h, ceiling 6 h).

## Round 12 (continued): user change, attribution by reading code (20:23-20:40 KST)

Coordinator relayed: drop the torch 2.14.1 run, read the code instead, one-flag check only if the
code points to a switch. No runtime had been allocated (every create since 20:10 failed with
timeout or UNAVAILABLE; `list_runtimes` empty), so nothing to delete; `scripts/run_attrib.sh`
removed. Cloned google-pytorch/torch_tpu (blobless) into `.cache/torch_tpu_git`; no v0.3.0 tag, so
the release branches are compared (the wheels' Python files match them). Findings in
`docs/notes.md`:
- Copy: 0.3.0 made blocking copies synchronize the whole stream (7862132e); 0.2.0 awaited only the
  copy. Confirmed by E29's non_blocking run. No switch restores the old path.
- Attention: SingleTraceTrainer forces OVERRIDEABLE/MATH SDPA in both releases, so the Kiln
  FlashAttention and the new short-sequence routing never apply to it. 3bafaf87 made the StableHLO
  softmax always `exp / sum`, which lets libtpu's MatchSoftmax rewrite it into an online-softmax
  custom call; 0.2.0 kept head_dim < 128 (ours is 64) on `exp * (1/sum)`. The libtpu wheel's
  strings include `xla_tpu_enable_flash_attention`, so E32 tries that flag (one check).
- torch 2.15: no version gate in these paths picks a different branch.
E33 (round 12 reruns) goes in the same session as E32. Expected compute ~0.4 h.

## Allocation attempts 20:10-21:58 KST: mostly the same request IDs

Every v5e-1 `create_runtime` call from 20:10 to 21:58 failed ("operation timed out" or "service is
currently unavailable"), but only five request IDs were used, and the calls are idempotent per ID:
- `d0500689...` 20:10-20:13 (2 timeouts, then unavailable)
- `7e5ee854...` 20:14-20:17 (2 timeouts, 2 unavailable)
- `88f7e91f...` 20:19-20:28 (2 timeouts, 2 unavailable)
- `3f6b1c2e...` 20:29-20:37 (2 timeouts, 5 unavailable)
- `a7c4e2d9...` 20:38-21:58 (2 timeouts, then about 20 unavailable at 5- and later 2-minute steps)

Each new ID first timed out and then returned "unavailable" on every repeat. So after the first
one or two calls per ID, the "unavailable" answers may have been the stored result of that one
failed operation replayed, not fresh capacity answers; from 20:40 to 21:58 effectively only one
real attempt was made. No quota, rate-limit or abuse message appeared. From 22:00 every attempt
uses a fresh request ID, every 2 minutes after the previous one returns (user, via coordinator).

## User change (22:30 KST): keep the runtime through Phase 4

Once a v5e-1 runtime is allocated it stays up after E32/E33, through the rewrite, draft reviews and
Phase 4, so review-requested reruns use the same runtime; it is deleted when the post revision is
done, before Gate B. Idle time counts toward compute (6 h ceiling; 1.78 h used). If the total would
pass 5.5 h before the revision is done: stop and report. Start, idle time, keepalive and any reclaim
by Colab are logged here.

## Session 2 (TPU): runtime r-50315243, allocated 22:47:52 KST

Allocated on the 15th fresh-ID attempt since 22:00 (each timed out; the runtime showed up in
`list_runtimes` after the 22:46 attempt timed out), us-west4, same arguments as session 1. Code
archive of 1924c33 (bench, scripts, analysis); `scripts/install_tpu.sh` passed (torch 2.15.0+cpu,
torch_tpu 0.3.0, JAX 0.12.1, libtpu 0.0.53.2). 22:49 started E32 (`run_flashflag.sh`), then
`run_gelu_dump.sh`, then E33 (`run_nonblocking.sh`) into the main tag. The runtime is kept
through Phase 4 (user); idle time is logged below.

### Session 2 results (22:49-23:06 KST runs)

- **E32 (flag off, `LIBTPU_INIT_ARGS=--xla_tpu_enable_flash_attention=false`):** the trainer's step
  has 0 `tpu_custom_call` (6 with the flag on), 24 copies tied to SDPA (36), 111 bf16 dots (105).
  Device 12.10 ms against 14.57; step 12.18 ms with the non_blocking copy (two batch orders,
  identical) against JAX's 12.69, which the flag doesn't move (12.69). So the flag confirms the
  code reading: libtpu's rewrite of the `exp / sum` softmax costs the trainer 2.5 ms per step at
  seq 256. At seq 1024 the rewrite helps slightly: 74.93 ms on, 75.52 off.
- **E33 (non_blocking everywhere):** trainer default 14.66 (seeds 1, 11), written-out attention
  12.47 (seeds 1, 11), written-out with excess precision on 12.21 (seeds 1, 11), fp32 scores 15.76,
  ReLU 13.28, fp32 22.46, excess on with SDPA 14.54; torch.compile 46.94 (48.35 blocking),
  written-out 18.37 (19.25), DeferAndFuse 23.43 (25.41). Seq 1024: trainer SDPA 74.93 in three
  batch orders, JAX default 78.56-78.57 in three, trainer written-out 80.63.
- **Same-code gap:** 22% with each side's excess-precision default (12.47 vs 10.19), 20% with
  excess on in both (12.21 vs 10.19), 8% with it off in both (12.47 vs 11.51). E12-2's "most of
  it goes away" holds only for off-in-both; with on-in-both the gap stays.
- **GELU under torch.compile:** the exp/divide form is there in both layouts (tanh 0, exp 1,
  divide 1); (out, in) 0.192 ms (= ReLU), (in, out) 0.237.
- One extra row inside E32's check: trainer flag off, batch order 11 (12.18).
- Compute: runtime up since 22:47:52; runs ended 23:06; kept for Phase 4.

### Round 13 (draft review) and E34 (23:13-23:18 KST)

Five draft lenses, two skeptic batches (docs/reviews/R13). 26 of 32 gaps real, no high. The expert
lens found that the "identical code" rows differ in the GELU lowering and in TorchTPU's softmax
upcast; E34 (`run_samecode.sh`, 5 min on the kept runtime) measured both: ReLU in both leaves 6%
(10.85 vs 10.19 ms), the bf16-written softmax makes the trainer slower (13.10), and both compiled
steps compute exp in fp32. So the same-code gap is mostly excess precision and the GELU; the
post now says so and keeps the excess-precision asymmetry (JAX 1.3 ms, trainer 0.3) as open.
The cover got its message line ("The same training step: 1 program or 444") and the subtitle
lost the counts. Runtime idle since 23:18 (kept for Phase 4).

### Phase 4, round 14 publish lens (report only)

The publish lens found `gh repo view` reports bzantium/jax-vs-torchtpu as PUBLIC (brief.md says
private until the user says otherwise; I did not change visibility). The unpushed branch carries
absolute local paths in docs/reviews/*/common.txt and lens files and docs/gate_a.md, and Colab
container host names in profiler lines of raw logs (also already on public main for the 0.2.0
run). Since publish gaps are reported, not fixed, and a fix for the unpushed commits would rewrite
history, the companion branch is not pushed; the user decides at Gate B.

### Round 14 (23:20-23:33 KST)

Draft facts recheck (D14, 3 gaps) and the Phase 4 repo review (R14, 5 lenses). Reruns on the kept
runtime: matched-defaults rows (ReLU and excess precision matched: JAX 10.78 vs trainer 10.85 with
it off in both, 10.19 vs 10.61 with it on in both), JAX drift rows (10.19, 10.19, as in session 1),
tagged dump reruns (each dump now has its own JSON), JAX default dump (0 Pallas calls), and parity
and probe_fuse again with `_meta` (same numbers and program counts; probe ms moved by up to 0.9 ms,
not quoted anywhere). The samecode2 rows ran from an ad hoc cell at 093f91b's predecessor
d6c0534 (their `_meta.git_sha`); `run_samecode.sh` at 093f91b runs the same commands.
Blog PR: https://github.com/bzantium/bzantium.github.io/pull/62. The companion branch is not
pushed (publish lens, see above).

## R16 and close (23:58 KST)

R16 (code, reproduce, readme, provenance; third repo round, loop stops): 2 medium, 9 low, all
fixed (2b1d763, ef65514, 9f88b01). The medium provenance gap changed one post sentence: on batch
order 11 torch.compile ends at loss 1.50 against 1.40 for JAX and the trainer (one run each).

Runtime r-50315243 deleted at 23:57:57 KST (up 1 h 10 min from 22:47:52). Busy about 40 min
(22:49-23:06 E32/E33, 23:12-23:18 E34, reruns for R14/R15 after 23:20), idle about 30 min, kept
alive by a light cell in a second session; Colab did not reclaim it. Compute: 1.78 h (session 1)
+ 1.17 h = 2.95 h, against 3 h planned and the 6 h ceiling.

## History rewrite (2026-12-05)

History was rewritten on 2026-12-05 to remove personal emails from commit metadata (author and committer now the GitHub noreply address); `commit-map-2026-12-05.txt` maps old commit SHAs (as in raw `_meta.git_sha` and older notes) to new ones. Links to old SHAs in the docs were remapped.
