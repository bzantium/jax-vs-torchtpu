# Experiment plan

Retroactive: every experiment below has run; numbers are in docs/results.md.

| id | question (hypothesis) | setup | metric | repeats | est. h | status |
|---|---|---|---|---:|---:|---|
| E1 | H2, constant folding | 128 elementwise ops, small/large, runtime and Python scalars | ms, programs, device ms | 3 | 0.2 | done (E1) |
| E2 | matmul throughput | bf16 matmul sizes | TFLOP/s | 3 | 0.3 | done (E2) |
| E3 | fp32 precision defaults | 4096 fp32 matmul per precision | ms, rel. error | 3 | 0.1 | done (E3) |
| E4 | H3 fusion | MLP forward 2048 tokens | programs, device ms | 3 | 0.1 | done (E4) |
| E5 | recompiles | 24 sequence lengths | first/cached pass | 1 | 0.2 | done (E5) |
| E6 | H3, H4 | transformer block train step | ms, programs, timeline | 3 | 0.2 | done (E6) |
| E7 | host reads | a read every step | ms | 3 | 0.1 | done (E7) |
| E8 | H4 | DeferAndFuse probe cases | programs per call | 1 | 0.2 | done (fuse probes) |
| E9 | H3 at sizes | MLP train/fwd sweep 256-65,536 tokens | latency, TFLOP/s, memory | 3 | 1.0 | done (MLP sweep) |
| E10 | H5 | char GPT bf16, 1,000 steps, all modes, 2-3 batch orders | ms/step, MFU, loss | 2-3 | 2.0 | done (GPT) |
| E11 | H1 | fp32 parity, AdamW parity | loss, grad error | 1 | 0.1 | done (parity) |
| E12 | defaults | allow_excess_precision flipped both sides | device ms | 1 | 0.3 | done (excess) |
| E13 | H5 | attention precision matched both ways | ms/step | 2 | 0.5 | done (GPT, matched) |
| E14 | splash on both sides | Pallas splash in GPT and block | ms | 1 | 0.3 | done (splash) |
| E15 | layout cause | (out,in)/(in,out) both sides, ReLU, exp-GELU in JAX, HLO dumps | device ms | 1 | 0.2 | done (E4) |
| E16 | checks | graph breaks, launch barrier, SDPA copies | logs, ms, HLO | 1 | 0.3 | done (Checks) |
| E17 | H5 on the GPT: is the remaining gap the GELU? | GPT bf16 scores, ReLU both sides; JAX exp/divide GELU | ms/step, loss | 2 | 0.2 | done (GPT, other defaults); gelusig diverged |
| E18 | H5: excess precision matched on the GPT | trainer and compile excess on (cold), JAX off | ms/step | 1 | 0.1 | done (GPT, other defaults) |
| E19 | device-resident batches in the trainer | DEVICE_BATCHES=index | ms/step, device ms | 1 | 0.05 | done; cause open |
