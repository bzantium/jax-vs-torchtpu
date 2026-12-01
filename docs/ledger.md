# Review ledger

Gaps found before this file existed (PR #1 review, three revision passes) are closed in the git
history; the ones from the draft's pass 3 are listed for the reviewers' "known" list.

| id | stage | kind | sev | claim | action | status |
|---|---|---|---|---|---|---|
| D0-1 | draft | text | high | graph-break causes not in the material | ran TORCH_LOGS=graph_breaks (E16), restored with evidence | done (0a3a2ac) |
| D0-2 | draft | experiment | medium | launch-barrier flag differs between sides | flipped on each side (E16): <1% | done (0a3a2ac) |
| D0-3 | draft | code | medium | weight-layout runs have no script | scripts/run_layout.sh (E15) | done (6a8850c) |
| D0-4 | draft | text | medium | layout cause "not established" | traced to GELU lowering (E15) | done (0a3a2ac) |
| D0-5 | draft | text | medium | SDPA copies cause "probably" | HLO op_name attribution (E16) | done (0a3a2ac) |
| D0-6 | draft | text | medium | "4x", "within 10%", medians, MFU definition overstated or loose | softened / defined | done (post 2c73950) |
