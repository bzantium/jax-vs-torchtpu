# Review ledger

Gaps found before this file existed (PR #1 review, three revision passes) are closed in the git
history; the ones from the draft's pass 3 are listed for the reviewers' "known" list.

| id | stage | kind | sev | claim | action | status |
|---|---|---|---|---|---|---|
| D0-1 | draft | text | high | graph-break causes not in the material | ran TORCH_LOGS=graph_breaks (E16), restored with evidence | done (f31ec91) |
| D0-2 | draft | experiment | medium | launch-barrier flag differs between sides | flipped on each side (E16): <1% | done (f31ec91) |
| D0-3 | draft | code | medium | weight-layout runs have no script | scripts/run_layout.sh (E15) | done (f5ffed5) |
| D0-4 | draft | text | medium | layout cause "not established" | traced to GELU lowering (E15) | done (f31ec91) |
| D0-5 | draft | text | medium | SDPA copies cause "probably" | HLO op_name attribution (E16) | done (f31ec91) |
| D0-6 | draft | text | medium | "4x", "within 10%", medians, MFU definition overstated or loose | softened / defined | done (post 2c73950) |
| D4-1 | draft | experiment | high | GPT gap with attention matched (10.2 vs 11.2 ms) not shown to be defaults; GELU untested on GPT | E17: GELU form and ReLU on the GPT | done: E17, ReLU closes the gap (4ac5be2 runs) |
| D4-2 | draft | experiment | medium | GPT "precision matched" matches attention only; trainer excess1 run predates cold cache | E18: excess precision matched on GPT, cold cache | done: E18 cold runs; table in post |
| D4-3 | draft | experiment | medium | trainer with device-resident batches doubles step time, unmentioned | E19: index_select variant; caveat in post | done: E19 caveat in post; cause open |
| D4-4 | draft | code | medium | summary.py reads unscripted bench/layout_* instead of run_layout.sh output | point summary at raw/layout, AUTO table for act x layout | done (b337803) |
| D4-5 | draft | text | medium | JAX bf16-score run is written-out attention; rows 1-2 share it; 4.3x vs default 3.4x | label rows, say how bf16 scores were obtained | done (post 609ddd0) |
| D4-6 | draft | text | medium | torch.compile written-out 21.4 ms (5 programs) unexplained vs 10.2 | account from profile or state unexplained; soften "almost all" | done: device-bound, 5.8 ms copies, rest not broken down |
| D4-7 | draft | text | medium | program count doesn't order fuse vs compile on MLP sweep | narrow the lesson | done |
| D4-8 | draft | text | medium | strict eager's -O1 cost unmentioned (O2 GPT 38.1 ms, lone matmul 11% slower) | add | done |
| D4-9 | draft | text | low | GPT loop's sync/read pattern unstated | state it | done |
| D4-10 | draft | text | low | TL;DR "33-44 ms" omits 21.4 ms | fix | done |
| D4-11 | draft | text | low | final GPT table not ordered | regroup | done |
| D4-12 | draft | code | low | probe rows p/r/t missing from fuse_probe.tsv | summary reads investigate/probe | done (b337803) |
| D4-13 | draft | code | low | README Reproduce omits newer scripts; GIT_SHA not exported for the loop | fix README and post | done (b337803) |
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

## Update to TorchTPU 0.3.0 (round 10 on)

Findings and verdicts: docs/reviews/R10/ (merged.md, verdicts.md). One finding refuted (S3: reuse
2026-12-01 JAX rows), not listed.

| id | stage | kind | sev | claim | verified | action | status |
|---|---|---|---|---|---|---|---|
| P10-1 | plan | experiment | high | 0.2.0 control on the same runtime covered only the GPT train stage; block, MLP, trainer written-out and seq-1024 rows uncontrolled; no host CPU recorded | yes | E24 widened to every TorchTPU row the post cites; JAX rows of the new tag as drift column; lscpu/nproc in _meta (C1) | done (plan) |
| P10-2 | plan | experiment | medium | flat 5% band tighter than measured spread on short rows | yes | per-row rule in C3: moved if change > max(5%, 2x spread); rows under 1 ms need non-overlapping p10-p90 | done (plan) |
| P10-3 | plan | experiment | medium | #7280 check names no workload with an effect and no positive control | yes | C2 uses the torch.compile chain: cold off, cold on (~2x expected), warm-on sharing cold-off's cache | done (plan) |
| P10-4 | plan | experiment | medium | no falsifiable prediction for the headline SDPA rows and H5's 10% bound | yes | U8 added | done (plan) |
| P10-5 | plan | experiment | low | seq-1024 trainer kernel identity conditional | yes | E27 made unconditional, dumps in E24 and E26 | done (plan) |
| P10-6 | plan | experiment | medium | strict eager and DeferAndFuse call SDPA too; U2 mislabelled them | yes | U2 restated; SDPA device time split with analysis/op_breakdown.py | done (plan) |
| P10-7 | plan | experiment | medium | 18-vs-0 fp32-output matmul count read by hand, not re-derived | yes | C5: analysis/hlo_dtypes.py on gpt_jax/gpt_trainer dumps of both versions | done (plan) |
| P10-8 | plan | experiment | low | torch 2.15 not measured, fresh installs get it | yes | setup clause (pinned 2.14.1, 2.15 not measured); question at Gate A | done (plan) |
| P10-9 | plan | code | high | cold_compile_cache() disables FX/AOT caches, so the #7280 check can't be warm | yes | C2 sets TORCHINDUCTOR_FX_GRAPH_CACHE=1, TORCHINDUCTOR_AUTOGRAD_CACHE=1 and a shared dir; the same check on 0.2.0 (in the E24 pass) is the positive control, and a 0.3.0 "fixed" is accepted only if 0.2.0 reproduces the bug | done (plan) |
| P10-10 | plan | code | medium | before/after control under one tag overwrite; no control script | yes | one 0.2.0 pass (P10-18) via scripts/run_control.sh, own tag | done (plan) |
| P10-11 | plan | code | medium | pinned install commands don't resolve (jax[tpu] 0.11.2 pins libtpu 0.0.48; torch 2.14.1 on PyPI is CUDA) | yes | exact commands in E23 and C4 | done (plan) |
| P10-12 | plan | code | medium | plan doesn't say JAX numbers and ratios come from the new tag | yes | stated in brief; C3 drift column | done (plan) |
| P10-13 | plan | text | low | no U-to-sentence map for non-number text; table placement | yes | map in brief; table in the setup next to the version line | done (plan) |
| P10-14 | plan | text | low | changelog's "gelu CDF via erfc" fix is the exact form, not tanh | unverified | one clause in the GELU paragraph if C2 shows exp/divide persists | open (draft) |
| P10-15 | plan | text | low | known_issues says "reproduced on 0.3.0" with no 0.3.0 run in the repo (the upstream issues cite torch_tpu 0.3.0 with torch 2.15.0) | unverified | replace with C2's result per finding | open (draft) |
| P10-16 | plan | scope | medium | E26 duplicates stages E25 runs (excess, fixes, investigate 5/7, splash) | yes | trainer written-out line moved into run_all; those stages dropped | done (plan) |
| P10-17 | plan | scope | high | runs no post sentence uses (TorchTPU splash timings, device-batch cause runs, JAX gelusig, E7) | yes | cut from E26 (trainer splash failure stays in C2); E7 stays in bench "all" (seconds), only its sentence is out of scope | done (plan) |
| P10-18 | plan | scope | medium | 0.2.0 control run twice | yes | one pass after the 0.3.0 runs, scoped per P10-1 | done (plan) |
| P10-19 | plan | scope | low | compiled autograd rerun can't change the sentence | unverified | kept: 2 min, and a 0.2.0-only number would otherwise remain in a 0.3.0 post | dropped (kept the run) |
| P10-20 | plan | scope | medium | plan over the old "under 2 h without asking" | yes | trims applied; new cap asked at Gate A | done (plan) |

Round 11 (experiments, found by the session before any review; the review workflow has not run
on these results yet):

| id | stage | kind | sev | claim | verified | action | status |
|---|---|---|---|---|---|---|---|
| E11-1 | experiments | text | high | post's headline (trainer 11.2 ahead of jax.jit 12.7; within 10% with bf16 scores) is false on the new stack: 17.7 against 12.7, JAX ahead in every matched row | unverified | rewrite after the user picks the promise | needs approval |
| E11-2 | experiments | experiment | medium | host blocks on the per-step `.to("tpu")` batch copy on 0.3.0 | unverified | E29 run: non_blocking gives 14.66 ms | done (E29) |
| E11-3 | experiments | text | high | program counts in subtitle, cover, image_alt, timeline, TL;DR changed (GPT 6 / 169 / 444; block 5 / 22) | unverified | regenerate cover and figures; rewrite counts | open (draft) |
| E11-4 | experiments | text | medium | GELU section: torch.compile MLP forward now 0.192 ms against JAX 0.201 although the exp/divide GELU persists | unverified | rewrite the GELU paragraph and table | open (draft) |
| E11-5 | experiments | text | medium | #7279 no longer reproduces as filed (no cudnn op); known_issues and "What's left" say it does | unverified | report at Gate B; text per user | open (draft) |
| E11-6 | experiments | experiment | medium | the trainer's SDPA now runs a Pallas custom call (6 per step) with 36 copies tied to it; device 11.0 to 14.6 ms at seq 256, 62 to 75 at 1024 | unverified | mechanism stated from dumps; deeper cause would be a third level | open |

Round 12 (experiments review: method, coverage, repro, anomaly, scope; skeptic verdicts in
`docs/reviews/R12/`):

| id | stage | kind | sev | claim | verified | action | status |
|---|---|---|---|---|---|---|---|
| E12-1 | experiments | experiment | high | every TorchTPU GPT row except the default carries the ~3 ms blocking-copy wait while JAX's copy is async; defaults table, seq-1024 order and E30 compare unlike loops | real | `scripts/run_nonblocking.sh` reruns every quoted row with H2D=nonblocking; E30 uses it too | fixed (session 2: all quoted trainer, compile and fuse rows rerun with non_blocking; post uses them) |
| E12-2 | experiments | experiment | high | the same-code 22% gap mixes the excess-precision default (JAX on, TorchTPU off); both off it is ~8% | real | trainer ATTN=manual with excess precision on (2 orders) in run_nonblocking.sh; state the gap per match | fixed (excess on in both: 20%; off in both: 8%; each default: 22%; post states all three) |
| E12-3 | experiments | text | high | at seq 256 the attention kernel does not explain the trainer's gap to JAX's default (each side's attention costs ~2.2-2.5 ms over its written-out path); after the copy wait the rest equals the same-code gap | real | reword the approved conclusion; flag the change at Gate B | open (draft) |
| E12-4 | experiments | experiment | low | seq-1024 order rests on one run each, 0.8% margin | real | two more orders per side in run_nonblocking.sh, or call it a tie | fixed (three orders each, 0.01 ms spread; trainer 74.93 vs JAX 78.56 with non_blocking) |
| E12-5 | experiments | experiment | medium | E30 covered trainer rows only, no JAX drift row | real | run_attrib.sh now adds compile, fuse and a JAX row (4e3de4a) | done (script) |
| E12-6 | experiments | experiment | low | no per-op ms breakdown on the new stack; the post's 24 ms / 5.8 ms copy figures are 0.2.0 | real | drop the ms figures; keep copy counts and step times | open (draft) |
| E12-7 | experiments | text | medium | "count the programs" lesson broken | not real | the post already says the count does not order the middle modes | rejected |
| E12-8 | experiments | text | medium | layout flipped under torch.compile ((out,in) now faster, GELU at ReLU speed); #7277 never checked on a compile dump | real | `scripts/run_gelu_dump.sh`; rescope the layout advice to DeferAndFuse | fixed (compile dumps: exp + divide, no tanh, both layouts; post says every mode dumped) |
| E12-9 | experiments | text | medium | block DeferAndFuse 22 is with the repeated-op heuristic (24 off); idle moved into the step | real | reword the DeferAndFuse section and timeline caption | open (draft) |
| E12-10 | experiments | text | medium | 18-vs-0 fp32 matmuls: 6 trainer matmuls moved into Pallas custom calls; "the other 111 were the same" false; Pallas at seq 256 despite the changelog's routing | real | reword; note at Gate B | open (draft) |
| E12-11 | experiments | text | low | tcmalloc "0-5%" is wrong for some rows (strict block 7%, devbatch 12%); MLP short rows are noise | real | journal corrected; post gets at most a clause | open (draft) |
| E12-12 | experiments | text | medium | #7279 "cudnn op gone" holds only for torch.compile at seq 256; strict, fuse and the seq-1024 trainer still trace a cudnn-named module | real | scope known_issues and post wording; list at Gate B | open (draft) |
| E12-13 | experiments | code | medium | issue_checks.py off the TPU host overwrites dump rows with "?" | real | keeps the dump-built row (4e3de4a) | done |
| E12-14 | experiments | code | medium | README Reproduce omits run_h2d.sh | real | run_followups.sh now runs h2d, gelu_dump, nonblocking | done |
| E12-15 | experiments | code | low | README summary still 0.2.0 | real | rewrite with the post | open (draft) |
| E12-16 | experiments | scope | medium | defaults section ~20% of the post and argues a dropped clause | real | cut to ~450 words around why the trainer trails at one program | open (draft) |
| E12-17 | experiments | scope | medium | E30 manual32 / relu rows | not real | already removed (4e3de4a) | rejected |
| E12-18 | experiments | scope | medium | close E28 | not real | already closed | rejected |
| E12-19 | experiments | code | low | analysis/*.txt lack the generating command | unverified | header lines + results/README.md entry | open |
| E12-20 | experiments | scope | low | seq-1024 ReLU pair and warm excess1 runs used by no sentence | unverified | keep (cheap, in results.md) | parked |

## Round 13 (draft)

| id | stage | kind | sev | gap | verdict | action | status |
|---|---|---|---|---|---|---|---|
| D13-1 | draft | text | low | intro credits 4.6x to program count only | real | intro: two questions, count and contents | fixed |
| D13-2 | draft | text | medium | TL;DR 'attention decides the rest' vs same-code gap | real | split into two bullets | fixed |
| D13-3 | draft | text | medium | TL;DR mixes blocking and non_blocking numbers | real | TL;DR uses non_blocking (table) numbers | fixed |
| D13-4 | draft | text | medium | libtpu's kernel vs TorchTPU's FlashAttention; custom call undefined | real | sentence on MatchSoftmax in libtpu and custom_call | fixed |
| D13-5 | draft | text | low | why JAX's attention isn't rewritten | real | E34: no custom call in either written-out step; post says so | fixed |
| D13-6 | draft | text | low | JAX moment dtype unstated | real | comment in the trainer code block | fixed |
| D13-7 | draft | experiment | low | compile / first-step cost per mode | real | left: outside the step-speed promise; in docs/results.md E7 | parked |
| D13-8 | draft | text | low | MFU used before defined | real | defined at seq-1024 table | fixed |
| D13-9 | draft | scope | low | trainer limits scattered | real | guide points to the trainer section | fixed |
| D13-10 | draft | figure | low | MLP counts only in alt text | not real | - | - |
| D13-11 | draft | text | medium | percent conventions mixed | real | ratios throughout: splash 1.64x, MLP 9% | fixed |
| D13-12 | draft | text | low | rows with two orders not named | real | named in the same-code paragraph | fixed |
| D13-13 | draft | text | low | ending on My take after the link | real | repo #reproduce line last | fixed |
| D13-14 | draft | scope | low | no GPU reference | not real | - | - |
| D13-15 | draft | figure | medium | cover without message | not real (redrawn before verdict) | - | - |
| D13-16 | draft | figure | low | cover repeats subtitle's 1/444 | real | subtitle no longer has the counts | fixed |
| D13-17 | draft | text | medium | role heading 'Side by side...' | real | 'From 10.2 to 46.9 ms on the same GPT' | fixed |
| D13-18 | draft | text | low | ending copies Gemma post's imperatives + What's left | real | ending is a decision guide (three bullets), open questions as prose | fixed |
| D13-19 | draft | text | low | repo link not to #reproduce | real | fixed, last line | fixed |
| D13-20 | draft | scope | low | #7279 0.2.0-vs-0.3.0 detail in post | real | cut; stays in known_issues and Gate B | fixed |
| D13-21 | draft | scope | low | cross-mode figures in trainer section | real | left: the MLP sweep paragraph there discusses them | left |
| D13-22 | draft | scope | low | constant-folding aside | not real | - | - |
| D13-23 | draft | scope | low | ending repeats numbers | real | blocking list after the table cut; lessons shortened | fixed |
| D13-24 | draft | text | medium | 'identical code' ignores the GELU lowering | real | E34: ReLU in both 6% (10.85 vs 10.19); post decomposes the gap | fixed |
| D13-25 | draft | experiment | medium | TorchTPU softmax upcasts bf16 to fp32 | real | E34: bf16 softmax slower (13.10); both steps compute exp in fp32; post says it didn't explain the gap | fixed |
| D13-26 | draft | text | low | libtpu change as co-cause | not real | - | - |
| D13-27 | draft | text | medium | TL;DR 'most of its step copying' unmeasured | real | TL;DR states copies count and 46.9->18.4 | fixed |
| D13-28 | draft | text | low | DeferAndFuse launch description from 0.2.0 | real | 0.3.0 timeline wording | fixed |
| D13-29 | draft | text | low | eager chain variant unnamed | real | both variants, 7.4-9.8 ms | fixed |
| D13-30 | draft | text | low | device vs queued times mixed | real | device times 0.36/0.71/0.71/0.36 | fixed |
| D13-31 | draft | text | low | 1.3-3.0 range | real | 0.9-3.0 | fixed |
| D13-32 | draft | text | low | asarray async unmeasured | not real | - | - |

## Round 14 (draft, facts recheck)

| id | stage | kind | sev | gap | verdict | action | status |
|---|---|---|---|---|---|---|---|
| D14-1 | draft | text | medium | 'two defaults' shares overlap; 6% has excess unmatched | real (checked against train.tsv) | ran both-defaults-matched rows: level with excess off in both (10.78 vs 10.85), 4% with on in both; post rewritten | fixed |
| D14-2 | draft | text | medium | DeferAndFuse host-materializing cause from 0.2.0 profile, unlabeled | real | labeled as seen on the earlier release, not re-profiled | fixed |
| D14-3 | draft | text | low | 'custom call' vs tpu_custom_call; JAX default not dumped | real | wording tpu_custom_call/Pallas call; JAX default dumped, 0 Pallas calls | fixed |

## Round 14 (Phase 4 repo review)

| id | stage | kind | sev | gap | action | status |
|---|---|---|---|---|---|---|
| R14-1 | repo | publish | high | absolute local paths in docs/gate_a.md, docs/reviews/*; repo is public | reported; companion branch not pushed; history rewrite of unpushed commits is the user's call | open (user) |
| R14-2 | repo | publish | medium | Colab container host names in raw log profiler lines (one on public main) | reported; scrub and log filter are the user's call | open (user) |
| R14-3 | repo | publish | medium | post links public main / v1.0 (0.2.0 state) | reported; merge and a new tag after the user approves | open (user) |
| R14-4 | repo | readme | medium | README 'most of compile's device time is copies' | reworded to the copy count and 46.0 to 17.3 ms | fixed (093f91b, 80d4736, be2a2b1) |
| R14-5 | repo | code | medium | summary.py wipes tables on a bad dir | exits 1 on a non-run dir; an empty table never replaces a non-empty one; prints what it wrote | fixed (093f91b, 80d4736, be2a2b1) |
| R14-6 | repo | code | low | dump JSONs overwrite each other | RUN_TAG per dump; dumps rerun | fixed (093f91b, 80d4736, be2a2b1) |
| R14-7 | repo | reproduce | medium | run_followups lacks samecode, wrong order claim | samecode added; comment corrected | fixed (093f91b, 80d4736, be2a2b1) |
| R14-8 | repo | code | low | dead 0.2.0 scripts | moved to archive/2026-12-01/scripts, noted in results/README | fixed (093f91b, 80d4736, be2a2b1) |
| R14-9 | repo | code | medium | no pipeline or claim test | tests/test_pipeline.py: regeneration, refusal, program counts and order | fixed (093f91b, 80d4736, be2a2b1) |
| R14-10 | repo | reproduce | medium | laptop block lacks TAG | TAG set in that block | fixed (093f91b, 80d4736, be2a2b1) |
| R14-11 | repo | reproduce | medium | guide tar command | excludes first, dumps* | fixed (093f91b, 80d4736, be2a2b1) |
| R14-12 | repo | provenance | low | no source column | not done: AUTO tables name sources per section | left (low) |
| R14-13 | repo | provenance | low | env.tsv main tag only | results/README says so | fixed (wording) |
| R14-14 | repo | provenance | low | two runtimes undisclosed | setup names both sessions; JAX drift rows 10.19, 10.19 | fixed (093f91b, 80d4736, be2a2b1) |
| R14-15 | repo | provenance | medium | parity summary without _meta | parity rerun with per-input _meta; same numbers | fixed (093f91b, 80d4736, be2a2b1) |
| R14-16 | repo | provenance | low | seq-1024 loss band | 2.50-2.53 with per-order step 0 | fixed (093f91b, 80d4736, be2a2b1) |
| R14-17..32 | repo | readme/code/provenance | low | layout table, excess units, JAX staging note, guide knobs, results README, Known issues, cover from data, install claim, citation paths, summary output, probe_fuse _meta, post rounding, idle range | fixed; left: TORCHINDUCTOR_CACHE_DIR /tmp path in _meta (R14-23), devbatch duplicate and the 0.2.0 rerun SHA noted in results/README (R14-27, 32) | fixed / noted |

## Round 15 (Phase 4 repo review, round 2)

| id | stage | kind | sev | gap | action | status |
|---|---|---|---|---|---|---|
| R15-1 | repo | code | low | run_excess.sh duplicate block | removed; results/README says which committed JSON came from it | fixed (58164e7) |
| R15-2 | repo | provenance | medium | tcmalloc '5% or less' scope | results.md and post scoped to the default-setting rows the side pass ran, device-batch 12% named | fixed (88d511a, blog ad4c9e7+) |
| R15-3 | repo | provenance | low | ad hoc stages | results/README lists them with their SHAs | fixed (58164e7) |
| R15-4 | repo | code | low | op_breakdown.py orphan | archived | fixed (58164e7) |
| R15-5 | repo | code | low | plots.py crash on short sweep | skips the figure | fixed (58164e7) |
| R15-6 | repo | code | low | ALT texts typed by hand | left: they match the TSVs today | left (low) |
| R15-7 | repo | code | low | no pytest dev group | added | fixed (58164e7) |
| R15-8 | repo | provenance | low | session list | names the session-1 h2dnb rows; env.tsv has every SHA | fixed (88d511a) |
| R15-9 | repo | provenance | low | launch barrier JAX +2.4% | named | fixed (88d511a) |
| R15-10 | repo | provenance | low | probe ms moved | results/README says up to 12%, history commit | fixed (88d511a) |
| R15-11 | repo | provenance | low | timeline path / no _meta | path fixed; _meta left | fixed / left |
| R15-12 | repo | provenance | low | single-run headline rows | seed 11 rows run (within 0.25 ms); README and post say so | fixed (88d511a) |
| R16-1 | repo | code | medium | logs overwritten across modes | mode in log names; lost logs listed | fixed (2b1d763) |
| R16-2 | repo | reproduce | low | seed-11 flag row by hand | in run_flashflag.sh | fixed (2b1d763) |
| R16-3 | repo | code | low | partial run drops env rows | merge old rows | fixed (2b1d763) |
| R16-4 | repo | readme | low | 'same math' unqualified | qualified | fixed (ef65514) |
| R16-5 | repo | readme | low | known_issues layout item | 0.3.0 rows, scope | fixed (ef65514) |
| R16-6 | repo | readme | low | notes.md 0.2.0 sections | marked | fixed (ef65514) |
| R16-7 | repo | reproduce | low | figures.sh partial | all figures | fixed (ef65514) |
| R16-8 | repo+post | provenance | medium | loss band order 1 only | per-order comparison; torch.compile order 11 1.50 stated | fixed |
| R16-9 | repo | provenance | low | MLP ranking column | queued named, per-call exception | fixed |
| R16-10 | repo | provenance | low | excess 'don't change' | 'on the device' | fixed |
| R16-11 | repo | provenance | low | ptmalloc probe _meta | listed in known gaps | fixed |
