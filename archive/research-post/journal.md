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
- **Ran:** `git clone` of a bundle of experiments/followups at 0a28864 on the Colab runtime (the
  repo is private), then the post's commands as written: run_all.sh my-run and the ten follow-up
  stages. Started 15:01 runtime time.
- **Next:** compare results/raw/my-run against 2026-12-01-v5e and write the post's paragraph.
