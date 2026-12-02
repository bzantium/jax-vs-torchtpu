# Round 13 (draft) merged gaps

| id | lens | kind | sev | gap (short) |
|---|---|---|---|---|
| D13-1 | reader | text | medium | intro credits the 4.6x to program count, but the slowest row (torch.compile) has 6 programs |
| D13-2 | reader | text | medium | TL;DR "attention decides the rest" conflicts with the 8-22% same-code gap in the same bullet |
| D13-3 | reader | text | medium | TL;DR/intro numbers mix blocking (17.7, 25-48, 19.3) and non_blocking (table) runs |
| D13-4 | reader | text | medium | "TorchTPU's FlashAttention never runs" then "6 Pallas custom calls": libtpu's own kernel not explained; custom call / MatchSoftmax undefined |
| D13-5 | reader | text | medium | why JAX's attention isn't rewritten (flag doesn't move it) is not said |
| D13-6 | reader | experiment | medium | JAX optimizer moment dtype vs trainer's bf16 moments not stated |
| D13-7 | reader | experiment | medium | compile / first-step cost per mode not given |
| D13-8 | reader | text | medium | MFU used in seq-1024 table before it is defined |
| D13-9 | reader | scope | medium | SingleTraceTrainer's limits scattered; no single list next to the recommendation |
| D13-10 | reader | figure | low | MLP train-step program counts (12/5/29) only in alt text |
| D13-11 | reader+facts | text | medium | percent conventions mixed ("39% faster" is a time cut; others are ratios; MLP 8% vs 9%) |
| D13-12 | reader | text | low | "rows with two batch orders matched to 0.01 ms" does not name the rows |
| D13-13 | reader | text | low | "My take" ending is general, weaker than the recommendation |
| D13-14 | reader | scope | low | no GPU reference point / out-of-scope note |
| D13-15 | craft | figure | medium | cover has no message line (pk.cover_message) |
| D13-16 | craft | figure | medium | cover repeats the subtitle's 1 / 444 |
| D13-17 | craft | text | medium | heading "Side by side, and what to take away" names a role |
| D13-18 | craft | text | medium | ending copies the Gemma post's three-imperatives + bold "What's left" move; comparison should end on a decision guide |
| D13-19 | craft | text | low | repo link should go to #reproduce, at the end after My take |
| D13-20 | scope | scope | medium | #7279 cuDNN / 9d8cd69a detail is a 0.2.0-vs-0.3.0 comparison; belongs in known_issues and Gate B |
| D13-21 | scope | scope | low | trainer section carries cross-mode MLP figures and the block timeline |
| D13-22 | scope | scope | low | constant-folding paragraph in jax.jit section is an aside |
| D13-23 | scope | scope | low | ending repeats numbers; second blocking-row list after the table |
| D13-24 | expert | text | medium | "identical code" ignores the GELU lowering difference, which accounts for ~1.4 ms of the 2.3 ms same-code gap; run trainer manual+relu |
| D13-25 | expert | experiment | medium | TorchTPU's aten softmax upcasts bf16 to fp32 (softmax.cc L92-126); JAX's stays bf16; not ruled out in the same-code gap |
| D13-26 | expert | text | low | libtpu also changed (0.0.50 to 0.0.53.2); the lowering change is the code-read cause, not ruled out as sole cause |
| D13-27 | facts | text | medium | TL;DR "most of its GPT step copying tensors" not measured on 0.3.0 (no per-op split) |
| D13-28 | facts | text | medium | DeferAndFuse "nothing launched before synchronize" contradicts 0.3.0 timeline (one small program first, 2.2 ms gap) |
| D13-29 | facts | text | low | eager 8.0 / 8.8 ms are the const-scalar variant; tensor variant reverses order |
| D13-30 | facts | text | low | excess-precision chain numbers mix device (0.36) and queued (0.73/0.72/0.38) times |
| D13-31 | facts | text | low | "1.3-3.0 ms" misses compile written-out (0.88); restore 0.9-3.0 |
| D13-32 | facts | text | low | "jnp.asarray copy is asynchronous already" not measured |

Full lens outputs (claim, evidence, action) are in the subagent reports summarized here; evidence pointers are repeated in verdicts.md.
