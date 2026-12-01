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
