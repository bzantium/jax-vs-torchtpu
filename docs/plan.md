# Experiment plan

Threads: T1 eager dispatch and constants, T2 DeferAndFuse splits, T3 torch.compile breaks and
copies, T4 the one-program comparison and its defaults (attention, excess precision, GELU),
T5 throughput across sizes, T6 numerics. Retroactive for E1-E16 (they ran before the skill).

| id | question (hypothesis) | serves | thread | setup | metric | repeats | est. h | status |
|---|---|---|---|---|---|---:|---:|---|
| E1 | H2, constant folding | eager modes; jax.jit (tracing) | T1 | 128 elementwise ops, small/large, runtime and Python scalars | ms, programs, device ms | 3 | 0.2 | done (E1) |
| E2 | matmul throughput | strict eager -O1 paragraph | T5 | bf16 matmul sizes | TFLOP/s | 3 | 0.3 | done (E2) |
| E3 | fp32 precision defaults | "one default the two share" | T4 | 4096 fp32 matmul per precision | ms, rel. error | 3 | 0.1 | done (E3) |
| E4 | H3 fusion | eager modes; jax.jit; DeferAndFuse; GELU and layout | T1 | MLP forward 2048 tokens | programs, device ms | 3 | 0.1 | done (E4) |
| E5 | recompiles | jax.jit (compile per shape) | T1 | 24 sequence lengths | first/cached pass | 1 | 0.2 | done (E5) |
| E6 | H3, H4 | DeferAndFuse launch; timeline figure | T2 | transformer block train step | ms, programs, timeline | 3 | 0.2 | done (E6) |
| E7 | host reads | (not in the post) | T2 | a read every step | ms | 3 | 0.1 | done (E7); results.md only |
| E8 | H4 | DeferAndFuse probe table and rule | T2 | probe cases | programs per call | 1 | 0.2 | done (fuse probes) |
| E9 | H3 at sizes | SingleTraceTrainer (sweep figure) | T5 | MLP train/fwd sweep 256-65,536 tokens | latency, TFLOP/s, memory | 3 | 1.0 | done (MLP sweep) |
| E10 | H5 | Where it ended up (GPT table, losses) | T4 | char GPT bf16, 1,000 steps, all modes, 2-3 batch orders | ms/step, MFU, loss | 2-3 | 2.0 | done (GPT) |
| E11 | H1 | The setup (parity) | T6 | fp32 parity, AdamW parity | loss, grad error | 1 | 0.1 | done (parity) |
| E12 | defaults | excess precision paragraph | T4 | allow_excess_precision flipped both sides | device ms | 1 | 0.3 | done (excess) |
| E13 | H5 | attention precision table | T4 | attention precision matched both ways | ms/step | 2 | 0.5 | done (GPT, matched) |
| E14 | splash on both sides | SingleTraceTrainer (splash not traceable) | T4 | Pallas splash in GPT and block | ms | 1 | 0.3 | done (splash) |
| E15 | layout cause | GELU and layout paragraph and table | T4 | (out,in)/(in,out) both sides, ReLU, exp-GELU in JAX, HLO dumps | device ms | 1 | 0.2 | done (E4) |
| E16 | checks | torch.compile breaks and copies; setup (launch barrier) | T3 | graph breaks, launch barrier, SDPA copies | logs, ms, HLO | 1 | 0.3 | done (Checks) |
| E17 | H5 on the GPT: is the remaining gap the GELU? | attention/defaults table, TL;DR | T4 | GPT bf16 scores, ReLU both sides; JAX exp/divide GELU | ms/step, loss | 2 | 0.2 | done; gelusig diverged |
| E18 | H5: excess precision matched on the GPT | attention/defaults table | T4 | trainer and compile excess on (cold), JAX off | ms/step | 1 | 0.1 | done |
| E19 | device-resident batches in the trainer | SingleTraceTrainer caveat | T4 | DEVICE_BATCHES=index | ms/step, device ms | 1 | 0.05 | done; cause parked |
| E20 | H5 at another size: does the one-program ranking and the 10% bound hold? | defaults table bound; guidance | T4 | GPT seq 1024, d 768, batch 16, 300 steps: JAX default, bf16, trainer SDPA, written-out, ReLU pair | ms/step | 1 | 0.3 | done (A larger GPT); + JAX splash |
| E21 | is the MLP sweep's one-program gap the GELU? | "At large sizes the compiler decides" | T5 | MLP train 16,384 and 65,536 tokens, ReLU, JAX jit and trainer | ms, ms_pipe | 1 | 0.1 | done (MLP sweep train) |
| E22 | does compiled autograd bring torch.compile's step to fewer programs? | torch.compile section (breaks) | T3 | block and GPT with COMPILED_AUTOGRAD=1 | programs, ms | 1 | 0.1 | done (Checks): no change |
