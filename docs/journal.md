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
