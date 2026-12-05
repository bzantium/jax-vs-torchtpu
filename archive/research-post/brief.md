# Brief

Written after the fact: this run started before the research-post skill existed. The decisions
below were made with the user during the session (2026-12-01) and are recorded here so the
review workflow and a resumed session can read them.

- **Topic:** What JAX and TorchTPU turn one training step into on a TPU, and why the speed differs
  when the math is the same.
- **Environment:** Colab TPU v5e-1 runtime (Colab MCP), JAX 0.11.2, torch 2.14.1, torch_tpu 0.2.0,
  libtpu 0.0.50.
- **Reader:** An ML engineer who writes PyTorch (probably on GPUs) and is deciding whether and how
  to run on TPU. Has heard of JAX and XLA, has not looked at what a TPU actually runs per training
  step.
- **Promise:** On a TPU, speed is decided by how many XLA programs one training step becomes and
  what goes into each. JAX and TorchTPU compute the same math, but only `jax.jit(train_step)` and
  TorchTPU's `SingleTraceTrainer` turn a step into one program; with one program on both sides,
  what remains are defaults (attention precision, excess precision, how GELU is lowered).
- **Main question:** Both frameworks hand XLA the same model on the same chip. Why is one training
  step 1 program in JAX and 438 in TorchTPU's default mode, and why don't the fusing modes get to 1?
- **Narrative style:** 4. Comparison (+ explainer for "what a TPU runs"), because the material is
  the same task done several ways on one machine, and the reader's decision is which way to use.
- **Hypotheses:**
  - H1: The arithmetic matches (parity at fp32/highest), so speed differences are not numerics.
  - H2: Per-operator dispatch costs about the same in both frameworks' eager modes.
  - H3: Programs per step predicts the ranking of modes on a train step.
  - H4: DeferAndFuse cuts a train step at deferred tensors shared by several results.
  - H5: With one program per step on both sides, JAX and TorchTPU are within ~10%; the rest is
    defaults, not the compiler. (Round 5: holds; with attention and activation matched the
    trainer is 4% ahead.)
- **Structure:**

  | part | section | job | words |
  |---|---|---|---:|
  | hook | intro, TL;DR | the expectation and the gap | 300 |
  | model | What a TPU runs | launch cost and lost fusion, one diagram | 350 |
  | setup | The setup | modes table, workloads, parity | 400 |
  | compare | eager, jax.jit, DeferAndFuse, torch.compile, SingleTraceTrainer | how each splits a step, one experiment each | 1,500 |
  | defaults | Where they really differ | attention precision, excess precision, GELU and layout, fp32 default | 600 |
  | ending | Side by side, and what to take away (with "What's left") | GPT table, lessons, guidance, what's left | 500 |

- **One post or a series:** one post.
- **Title candidates:** "Same Math, Different Programs: JAX and TorchTPU on a TPU" (approved).
- **Cover idea:** one program against many. Candidates A (four cards with program blocks), C
  (shatter), D (graph cut), E (1 vs 438). The user chose A.
- **Out of scope:** Colab logistics and costs, the review rounds, dead ends and trial and error
  (user decision), a program/sprint line (user decision), v6e and multi-chip.
- **Companion repo:** bzantium/jax-vs-torchtpu (private until the user says otherwise).
- **Published:** https://bzantium.github.io/posts/jax-vs-torchtpu/ (`_posts/2026-12-02-jax-vs-torchtpu.md`, on main); **Announced:** not yet (user, 2026-12-02: no LinkedIn post yet, treat it as unpublished). So the 0.3.0 update revises the post in place, and 0.3.0 may become the headline version.

## Gate A

- **Approved:** 2026-12-01, in conversation: repo private, review with Claude then the user,
  title as above, no dead ends, no program line, attention-precision story included, bf16
  comparisons, follow-up checks 1-5.
- **Compute cap:** Colab TPU v5e-1 only. No hour cap was set explicitly; the runs so far used
  about 6 h. Further runs stay small (under 2 h) without asking. (Superseded for the 0.3.0
  update: see the Update section's cap line.)
- **Gate B (2026-12-02):** cover isometric chosen; the full fresh-clone run of "Try it yourself"
  (about 2 h, over the remaining cap) approved by the user.
- **Gate A for the TorchTPU 0.3.0 update (approved 2026-12-02, in conversation):**
  - **Versions:** latest on PyPI, not the Colab-preinstalled ones: jax/jaxlib 0.12.1 via
    `jax[tpu]==0.12.1` (libtpu 0.0.53.*), torch 2.15.0 CPU build from the PyTorch CPU index (not
    the CUDA wheel), torch-tpu 0.3.0. Pinned exactly in the install commands and the README's
    Reproduce. This replaces "hold JAX 0.11.2 and torch 2.14.1 fixed" below: the update measures
    the current stack, not torch_tpu alone.
  - **No 0.2.0-vs-0.3.0 comparison in the post:** E24 and C3 dropped. The post is revised in
    place to the new versions and numbers (Announced: not yet). The only 0.2.0 run allowed is
    C2's positive control, and only for an upstream finding that does not reproduce on 0.3.0.
  - **Q5:** assume no earlier 0.3.0 runs exist; measure the upstream findings (#7277-#7280) on
    0.3.0 + torch 2.15.0 now (C2). A finding that does not hold is reported at Gate B; the
    upstream issues are not commented on or edited.
  - **Compute cap:** plan about 3 h of Colab TPU v5e-1; hard ceiling 6 h for the whole update.
    Spend tracked in the journal per session.
  - **Hardware:** Colab TPU v5e-1 only. If it can't be allocated, wait and retry with back-off;
    no v6e or other hardware. Every runtime is deleted as soon as a stage ends or it would sit
    idle.
  - **Post date:** front matter `date` is the revision date (2026-12-02 KST; changed only if the
    revision lands on a later day). URL and slug stay.

## Update: TorchTPU 0.3.0 (started 2026-12-02)

The post measured TorchTPU 0.2.0. TorchTPU 0.3.0 was uploaded to PyPI on 2026-11-13 (changelog
dated 2026-11-10). The user asked whether anything in the post changes on 0.3.0, and to improve
the post with research-post. The post is not announced, so it is revised in place; the slug and
URL stay.

- **Question:** which of the post's claims and numbers still hold on the current stack
  (TorchTPU 0.3.0, torch 2.15.0, JAX 0.12.1, libtpu 0.0.53.*), on the same chip? (Gate A: the
  whole stack moves to the latest PyPI versions; the post does not attribute changes to one
  package.)
- **Promise (the original one, with "the attention kernel" added after the seq-1024 runs of round 7; kept unless the runs refute it):** speed on a TPU is decided by how many XLA
  programs one step becomes and what goes into each; only `jax.jit(train_step)` and
  `SingleTraceTrainer` make one program per step; with one program on both sides, what remains are
  defaults and the attention kernel.
- **What changed upstream (sources):** `results/probe/torchtpu030/CHANGELOG_upstream_2026-12-02.md`
  (FlashAttention moved to Kiln; Flash/Splash VMEM tiling heuristics updated and short single-tile
  sequences routed through XLA SDPA; exact-GELU CDF via `erfc` fixed; native `aten::einsum`
  lowering; SimpleFSDP in SingleTraceTrainer; libtpu>=0.0.50; torch>=2.11). Nothing on
  DeferAndFuse, strict eager or graph breaks. The four upstream issues the post links
  (#7277-#7280) and the two PRs (#7281, #7282) are still open (checked 2026-12-02).
- **Probe results (CPU only, `scripts/probe_torchtpu_diff.sh`):**
  `results/probe/torchtpu030/wheel_diff.txt`: the bundled XLA commit changed
  (82e6c31 -> ce10752), so every lowering and compile can move; splash's `autograd.Function`
  still has no `setup_context` (so splash inside the trainer should still fail, #7278); the
  trainer's gradient path for plain tensors is unchanged (`func.grad_and_value`), the new code
  is only for tensor subclasses (DTensor); 813 Kiln strings in the 0.3.0 glue library against 1
  in 0.2.0; the Python `allow_excess_precision` wrapper is unchanged; GELU and SDPA lowerings are in
  C++ and can't be read from the wheel. `results/probe/torchtpu030/sdpa_lowering_020_seq256.txt`:
  in 0.2.0 the trainer's SDPA at sequence 256 was already plain XLA ops (no Pallas custom call),
  so the new "short sequences through XLA SDPA" routing should not change the small GPT; the
  sequence-1024 GPT has no 0.2.0 dump, so whether its SDPA was a Pallas kernel is unknown. The
  docs have no 0.3.0 page (0.2.0 and latest only); the execution-model page differs from 0.2.0
  by one clause about cross-stream dependencies. The benchmarks' `_meta` records no package
  versions (code gap C1).
- **Hypotheses for the update** (no 0.2.0 control after Gate A: each is judged on the new run
  against the claim the post makes, not against old numbers):
  - U1: program counts per step are unchanged (GPT 1 / 5 / 154 / 438; block 1 / 4 / 24 / 65; MLP
    forward 12 in strict eager, 1 in the others). False if any count differs.
  - U2: the per-mode rankings the eager, DeferAndFuse and torch.compile sections state still
    hold (strict slowest, DeferAndFuse and torch.compile between, one-program modes fastest on
    the GPT and block; the MLP sweep's crossovers as the post describes them). False if any
    stated ordering flips. (Was "no row moves against a 0.2.0 control"; the control is dropped.)
  - U3: at sequence 1024 the order JAX splash < trainer SDPA < JAX default holds. False if the
    trainer's SDPA (now possibly Kiln FlashAttention or new tiling) beats JAX splash or falls
    behind JAX's default attention.
  - U4: the four upstream findings persist: TorchTPU lowers tanh-GELU with `exp` and a divide;
    splash fails inside SingleTraceTrainer; torch.compile's SDPA goes through the cudnn op with
    most copies tied to it; a warm compile cache ignores `allow_excess_precision`. Each is false
    if its check (C2 on 0.3.0 + torch 2.15.0) shows it fixed; a 0.2.0 positive control runs
    only for a finding that does not reproduce, to tell "fixed" from "the check is broken".
  - U5: fp32 parity still holds (identical first-step loss, worst gradient error under 1e-5).
  - U6: the DeferAndFuse probe table (split at a deferred tensor shared by several results) is
    unchanged.
  - U7: the defaults table keeps its direction: with bf16 scores and ReLU the trainer is ahead,
    with identical attention code JAX is ahead; and its mechanism holds (trainer scores stored in
    bf16, JAX's step has 18 fp32-output matmuls where the trainer has none, counted by C5 on the
    new dumps).
  - U8: the headline one-program claims hold: with default attention the trainer is faster than
    `jax.jit` at sequence 256 (11.2 against 12.7 ms in the current post), and with bf16 scores and its own
    SDPA it stays within 10% of JAX in either direction (H5's bound); torch.compile with SDPA
    still spends most of its GPT step in copies tied to attention. False for each part if the
    0.3.0 number crosses it.
- **Which post sentences each hypothesis backs** (a failed hypothesis rewrites these, not only
  its section): U1: subtitle, cover, `image_alt`, timeline figure, every program count, the
  "count the programs" lesson. U2: the eager, DeferAndFuse and torch.compile sections, the MLP
  sweep figure and its paragraph, the guidance's per-call times (0.62 / 0.82 / 1.14 ms; 0.22 against
  0.31 ms). U3: the sequence-1024 paragraph and table, the TL;DR's last bullet, the "trace the
  whole step" lesson, the JAX advice to try splash. U4: the torch.compile copies paragraph, the
  splash sentence in the trainer section, the GELU paragraph, the excess-precision caution,
  "What's left" and its issue links, docs/known_issues.md. U5: the parity paragraph. U6: the
  DeferAndFuse table, figure and rule. U7 and U8: the TL;DR's first and last bullets, the
  attention part and its table, "Check the defaults" and "Trace the whole step", "My take".
- **Where every number comes from:** both frameworks' numbers, and so every JAX/TorchTPU ratio,
  come from the new tag `v5e-torchtpu030-<date>` (same runtime image, one install). The
  2026-12-01 tag stays in results/raw/ untouched; no post sentence quotes it after the update.
- **How the post changes:** every number becomes a number from the new run (the version line,
  TL;DR header, setup, tables, figures, subtitle and cover if a count moves). No 0.2.0-to-0.3.0
  comparison table or sentence (Gate A). Sentences whose hypothesis fails are rewritten (map
  above). The 0.2.0 docs link
  becomes /en/latest/ where 0.3.0 matters. Title stays unless the promise changes.
- **Out of scope for the update:** new workloads, v6e, multi-chip, SimpleFSDP, flex_attention,
  float8; any 0.2.0-vs-0.3.0 comparison (Gate A); runs no post sentence uses (TorchTPU splash timings in the
  other modes, the parked device-batch cause, JAX's divergent exp-GELU GPT); E7 still runs inside
  bench "all" (seconds) but no sentence uses it.
- **Compute for the update:** estimate about 1.45 h of TPU including installs after dropping
  E24 (docs/plan.md); planned 3 h, hard ceiling 6 h on Colab v5e-1 (Gate A).

### Outcomes on the new stack (round 11, 2026-12-02; tag v5e-torchtpu030-2026-12-02)

- U1 false: GPT 1 / 6 / 169 / 444 (jit / compile / fuse / strict), block 1 / 5 / 22 / 65.
- U2 holds in order on the GPT (strict 40.7 > compile 48.4 is now reversed for SDPA: compile is
  the slowest), so the stated ordering partly flips; MLP sweep groups hold.
- U3 holds barely: JAX splash 45.7 < trainer SDPA 77.9 < JAX default 78.6 ms.
- U4: #7277, #7278, #7280 hold; #7279 not as filed (no cudnn op; copies remain).
- U5 holds. U6 holds. U7: direction false (JAX ahead in every row), mechanism holds (18 vs 0).
- U8 false: trainer 17.7 ms against JAX 12.7 (14.7 with a non_blocking batch copy).
- Promise: last clause in question; stopped for the user's decision (journal round 11).

### User decision after the round 11 stop (2026-12-02)

- **Option 1 approved:** the narrowed promise stays (speed is decided by how many XLA programs a
  step becomes and what goes into each; only `jax.jit(train_step)` and SingleTraceTrainer make one
  program per step). The conclusion changes: on the 0.3.0 stack the trainer is slower than JAX
  even at one program, explained by the per-step batch-copy wait (`non_blocking=True` removes it)
  and the new attention kernel; the remaining same-code device gap (about 22%) is stated as
  unexplained.
- **Option 3 approved (partly revises Gate A's "no 0.2.0 comparison"):** attribute the regression
  with torch 2.14.1+cpu under torch_tpu 0.3.0 (JAX 0.12.1, libtpu 0.0.53.2, tcmalloc) on the rows
  that moved (E30). The post may say which package moved the numbers in one or two sentences; no
  version table.
- **Compute:** about 0.6 h more expected; still 3 h planned, 6 h ceiling, v5e-1 only.
- **Upstream:** no comments or edits; Gate B lists what in the issue bodies no longer matches.

## User change after round 12 (2026-12-02, partial revision of Gate A)

- **Option 3 replaced:** no torch 2.14.1 run. The regression is attributed by reading the
  torch_tpu code (`release/0.2.0`..`release/0.3.0`) for the host-to-device copy path and the SDPA
  path in SingleTraceTrainer, and torch 2.14 to 2.15 only where torch_tpu calls into it. Findings
  in `docs/notes.md` with file:line and commit links.
- **One check allowed:** only if the code points to a switch a single-flag run can confirm, run it
  on the existing stack within the cap (E32: the libtpu flag that disables the softmax rewrite).
- **Post:** state the cause from the code with links, and say which parts are confirmed by
  measurement and which only by reading the code.
- **Wording change for Gate B (E12-3):** at seq 256 the trainer's attention costs about what JAX's
  default attention costs over each side's written-out path, so the gap to JAX's default after the
  copy wait is the same-code gap, not the attention kernel. The kernel explains why the trainer's
  own SDPA got slower than its written-out attention.

## Outcome of E32/E33 (2026-12-02, session 2)

- With the non_blocking copy the trainer's GPT step is 14.7 ms against JAX's 12.7. With libtpu's
  softmax rewrite off (one flag) it is 12.2 ms, 4% ahead of JAX; the flag doesn't move JAX. At seq
  1024 the rewrite helps slightly (74.9 on, 75.5 off).
- Same written-out attention code: JAX ahead by 22% (each default), 20% (excess on in both), 8%
  (off in both); unexplained.
- So the post's conclusion reads: at one program, what the trainer's attention compiles to decides
  the order against JAX's default; with identical code JAX stays ahead. This replaces the
  "unexplained 22% device gap" wording; flagged for Gate B.
