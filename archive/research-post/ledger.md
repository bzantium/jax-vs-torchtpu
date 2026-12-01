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
| D4-1 | draft | experiment | high | GPT gap with attention matched (10.2 vs 11.2 ms) not shown to be defaults; GELU untested on GPT | E17: GELU form and ReLU on the GPT | done: E17, ReLU closes the gap (b818194 runs) |
| D4-2 | draft | experiment | medium | GPT "precision matched" matches attention only; trainer excess1 run predates cold cache | E18: excess precision matched on GPT, cold cache | done: E18 cold runs; table in post |
| D4-3 | draft | experiment | medium | trainer with device-resident batches doubles step time, unmentioned | E19: index_select variant; caveat in post | done: E19 caveat in post; cause open |
| D4-4 | draft | code | medium | summary.py reads unscripted bench/layout_* instead of run_layout.sh output | point summary at raw/layout, AUTO table for act x layout | done (b88ef56) |
| D4-5 | draft | text | medium | JAX bf16-score run is written-out attention; rows 1-2 share it; 4.3x vs default 3.4x | label rows, say how bf16 scores were obtained | done (post 609ddd0) |
| D4-6 | draft | text | medium | torch.compile written-out 21.4 ms (5 programs) unexplained vs 10.2 | account from profile or state unexplained; soften "almost all" | done: device-bound, 5.8 ms copies, rest not broken down |
| D4-7 | draft | text | medium | program count doesn't order fuse vs compile on MLP sweep | narrow the lesson | done |
| D4-8 | draft | text | medium | strict eager's -O1 cost unmentioned (O2 GPT 38.1 ms, lone matmul 11% slower) | add | done |
| D4-9 | draft | text | low | GPT loop's sync/read pattern unstated | state it | done |
| D4-10 | draft | text | low | TL;DR "33-44 ms" omits 21.4 ms | fix | done |
| D4-11 | draft | text | low | final GPT table not ordered | regroup | done |
| D4-12 | draft | code | low | probe rows p/r/t missing from fuse_probe.tsv | summary reads investigate/probe | done (b88ef56) |
| D4-13 | draft | code | low | README Reproduce omits newer scripts; GIT_SHA not exported for the loop | fix README and post | done (b88ef56) |
| D4-14 | draft | text | low | "one program per primitive" vs 26 primitives / 21 programs | "about one" | done |
| D4-15 | draft | text | low | chain 0.10 vs 0.36 ms variants unexplained | name the variant | done |
| D4-16 | draft | text | low | MLP train step 7 programs (probe) vs 12 (figure) | explain | done |
| D4-17 | draft | text | low | "14-16 ms" vs 13.7-15.6 | fix | done |
| D6-1 | draft | code | high | post's Try-it loop omits gpt_defaults | add it, export GIT_SHA | done |
| D6-2 | draft | text | medium | "up to 10% either way" contradicted by default (13%) and fp32 (20%) rows | state the spread | done |
| D6-3 | draft | text | medium | fuse beats compile only at 16k+ queued; strict not separated on GPT | name the condition | done |
| D6-4 | draft | text | medium | JAX eager host time "before the TPU had anything to run" contradicts overlap | reword | done |
| D6-5 | draft | text | medium | MLP sweep one-program gap (8-9%) unexplained | E21 | done: E21, GELU (within 1% with ReLU) |
| D6-6 | draft | experiment | medium | SDPA copies only in torch.compile, not trainer: mechanism | trainer HLO from existing dump (hlo_copies.py) | done: trainer uses fused_attention_overrideable (hlo_copies.py) |
| D6-7 | draft | experiment | medium | one GPT size only | E20 | done: E20 + JAX splash; order depends on attention kernel |
| D6-8 | draft | text | low | "20% to 2x" range cherry-picks | per setting | done |
| D6-9 | draft | experiment | low | no timing spread for close GPT rows | batch-order spread from existing runs | done: batch-order spread <=0.02 ms stated |
| D6-10 | draft | text | low | "all of it" in second-matmul fusion | "most of it" | done |
| D6-11 | draft | text | low | (in,out) advice rests on MLP microbench | soften | done |
| D6-12 | draft | text | low | what flushes DeferAndFuse each GPT step | say it wasn't identified | done: stated as not identified |
| D6-13 | draft | text | low | memory by mode unmentioned | one sentence | done |
| D6-14 | draft | text | low | "transfer to any model" overgeneralizes | soften | done |
| D6-15 | draft | code | low | GIT_SHA only on run_all in post | export | done |
| D6-16 | draft | code | low | timeline figure not regenerated by pipeline | figures.sh runs timeline.py | done |
| D6-17 | draft | text | low | device-batch run is 2-3 programs | add clause | done |
| D6-18 | draft | text | low | 178 vs 178.6; bold convention | 179; note bold per row | done |
| D8-1 | draft | text | medium | small-GPT bound pairs written-out JAX with trainer SDPA; same-code row (10.2 vs 12.1) omitted | added row; bound restated; same-code gap stated as unexplained | done |
| D8-2 | draft | text | medium | "recording ends once per step" unmeasured (profiles sync every step) | cut; setup says profiles sync | done |
| D8-3 | draft | text | medium | DeferAndFuse "for inference" unmeasured | guidance gives forward per-call times | done |
| D8-4 | draft | text | medium | why excess precision is faster; asymmetric effect | reduce-precision sentence; asymmetry stated unknown | done |
| D8-5 | draft | text | medium | seq-1024 model under-described; same-code gap; TorchTPU splash elsewhere | layers, batch, MFU; stated | done |
| D8-6 | draft | experiment | medium | same attention code lowers slower in TorchTPU (1.9 ms at 256, 13.1 ms at 1024) | parked (third level); stated unexplained in post | parked |
| D8-7 | draft | experiment | medium | compiled autograd not tried for torch.compile | E22: no change (autograd.grad unsupported with compiled autograd) | done |
| D8-8 | draft | scope | low | GELU/layout section too deep, dead-end arc | rewritten around GELU, table cut to 3 rows | done |
| D8-9 | draft | text | low | single-run excess rows | named | done |
| D8-10 | draft | text | low | -O1 implied as matmul cause | left: sentence states level, numbers per call (low) | dropped |
| D8-11 | draft | text | low | 11% vs 12% convention | 12% | done |
| D8-12 | draft | text | low | 240 FLOPs/B unused; Pallas undefined | Pallas glossed; intro reworded | done |
| D8-13 | draft | text | low | splash slower at seq 256 not said | added | done |
| D8-14 | draft | scope | low | index_select attempt on parked thread | cut | done |
| D8-15 | draft | scope | low | repeated-op paragraph, recording aside | shortened, cut | done |
| D8-16 | draft | scope | low | close the size thread | closed; parked splash-in-trainer | done |
