# Round 12 (experiments): merged findings

Lenses: method (M), coverage (C), repro (R), anomaly (A), scope (S). Duplicates merged.

| # | kind | sev | claim (short) | lenses |
|---|---|---|---|---|
| 1 | experiment | high | every trainer row except the default still carries the ~3 ms blocking-copy wait; JAX's copy is async; defaults table, seq-1024 order and E30 compare unlike loops | M, C, A |
| 2 | experiment | high | same-code 22% gap mixes the excess-precision default (JAX on, TorchTPU off); with both off it is ~8%; trainer written-out with excess on unmeasured | M, A |
| 3 | text | high | at seq 256 the attention kernel does not explain the trainer's gap to JAX: trainer SDPA costs 2.2 ms over its written-out path, JAX's default 2.5 ms over its own; after the copy wait the remaining device gap equals the same-code gap; "explained by the new attention kernel" overstates | C, M |
| 4 | experiment | medium | seq-1024 order (trainer 77.9 vs JAX default 78.6) rests on one run each, 0.8% margin, and includes the copy wait | M, R, A |
| 5 | experiment | medium | E30 covers trainer rows only; compile and DeferAndFuse also moved; drift control is one trainer row and no JAX row | M |
| 6 | experiment | medium | no per-op device breakdown on the new stack for torch.compile copies (48.4 vs 19.3) and the trainer's SDPA; the post's 24 ms / 5.8 ms copy figures are 0.2.0 | C |
| 7 | text | medium | "count the programs" lesson and multi-program ordering no longer hold on the GPT (6-program compile slowest; strict device-bound) | C |
| 8 | text/experiment | medium | layout/GELU flipped under torch.compile ((out,in) now faster; GELU at ReLU speed); #7277 never checked on a torch.compile dump; post's (in,out) advice and "What's left" layout question contradicted | A |
| 9 | text | medium | block DeferAndFuse 22 is with the repeated-op heuristic (24 off); the 3.4 ms idle moved from between steps into the step | A |
| 10 | text | medium | 18-vs-0 fp32 matmul mechanism: 6 trainer matmuls moved into Pallas custom calls, score dtype no longer visible; drop "the other 111 were the same"; seq 256 gets Pallas despite the changelog's short-sequence routing | A |
| 11 | text | medium | tcmalloc effect is not "0-5%": strict block 7%, trainer devbatch 12% the other way, MLP strict at 1,024 tokens 33% and an ordering flip | R, A, M |
| 12 | text | medium | #7279 "cudnn op gone" checked at seq 256 only; the seq-1024 trainer dump still has a tt_jit_scaled_dot_product_cudnn_attention module | M, R |
| 13 | code | medium | `analysis/issue_checks.py` off the TPU host overwrites the dump-based rows with "?" | R |
| 14 | code | medium | README Reproduce omits run_h2d.sh (and the coming run_attrib.sh) | R |
| 15 | code | medium | README summary still 0.2.0 with no staleness flag | R |
| 16 | scope | high | defaults section is ~22% of the post and argues a clause the promise dropped; cut to ~450 words around "why the trainer is slower at one program" | S |
| 17 | scope | medium | E30's manual32 and relu rows can't change the attribution sentence | S |
| 18 | scope | medium | close E28 (tcmalloc); at most a half-clause | S |
| 19 | code | low | analysis/*.txt have no generating command; results/README.md lists neither | R |
| 20 | scope | low | run_scale ReLU pair and warm-cache excess1 GPT runs used by no sentence | S |
