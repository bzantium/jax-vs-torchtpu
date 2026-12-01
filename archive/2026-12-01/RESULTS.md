# Results: v5e-1 on Colab, 2026-12-01

Raw data: `runs/v5e-2026-12-01/` (results/*.json, logs/, XProf traces in results/trace_*).
Stack: jax 0.11.2, torch 2.14.1, torch_tpu (system Python 3.13 on the Colab TPU image).
One run each, median of 10-30 timed iterations. Transparent hugepages were off (JAX warns).
All numbers in ms unless noted. "strict" / "fuse" / "compile" are the TorchTPU modes.

## E1 chain: 128 tiny elementwise ops (bf16)

| | JAX eager | JAX jit | torch strict | torch fuse | torch compile |
|---|---|---|---|---|---|
| small (8x128) | 30.7 | **0.14** | 6.7 | 6.9 | 0.32 |
| large (4096x4096) | 31.3 | **0.25** | 13.8 | 10.6 | 0.48 |
| first call | – | 41 / 130 | 336 / 74 | 345 / 205 | 1648 / 460 |

- Per-op cost: JAX eager ~240 us/op, torch strict ~53 us/op (matches the "~50 us per PjRt
  enqueue" claim). Torch's eager path is ~4.5x cheaper per op than JAX's `disable_jit`.
- One fused program wins by 25-200x in both frameworks. JAX jit is ~2x faster than
  torch.compile here (dispatch + sync overhead around a trivially small program).
- **DeferAndFuse did not help this chain** (6.9 vs 6.7 ms). Not yet explained. One guess
  to test: the "repeated op sequence" detector cuts the loop into tiny mul+add blocks.

## E2 matmul: bf16 TFLOP/s (v5e peak 197)

| n | JAX | strict | fuse | compile |
|---|---|---|---|---|
| 1024 | 15.2 | 6.4 | 6.9 | 6.3 |
| 2048 | 71.4 | 38.0 | 47.4 | 41.3 |
| 4096 | 146.9 | 117.5 | 137.3 | 128.9 |
| 8192 | **179.2** (91%) | 156.7 | 174.8 | 173.4 |
| 1000 | 14.5 | 5.6 | 6.6 | 6.2 |
| 2000 | 72.5 | 36.0 | 43.2 | 42.4 |
| 4000 | 141.3 | 111.7 | 126.1 | 127.2 |
| 4100 | 138.3 | 107.3 | 126.4 | 126.2 |
| 8000 | 177.5 | 149.1 | 173.0 | 146.8 |
| 8200 | 173.7 | 145.6 | 168.8 | 143.0 |

- At large sizes both reach ~175 TFLOP/s; same XLA backend, as expected. Strict eager
  (-O1) trails by ~10%.
- Small sizes are overhead-bound: a call+sync costs ~0.14 ms in JAX vs ~0.31-0.34 ms in torch.
- Misalignment to 128 costs little here (4100: -6% in JAX, 8200: -3%); XLA pads.
- torch compile at 8000/8200 (147/143) is below fuse (173/169). Single run; recheck before quoting.

## E3 fp32 matmul precision (4096, error = max|err| / max|ref| vs float64)

| | JAX default | JAX high | JAX highest | torch medium | torch high | torch highest |
|---|---|---|---|---|---|---|
| rel err | 2.35e-3 | 1.30e-5 | 5.7e-7 | 2.35e-3 | 1.30e-5 | 5.7e-7 (fuse) / 6.5e-7 |
| ms (JAX / strict / fuse / compile) | 0.93 | 2.42 | 4.70 | 1.99 / 1.05 / 1.96 | 2.76 / 2.56 / 2.71 | 5.08 / 4.80 / 5.07 |

- The defaults match: JAX `default` and torch `medium` give bit-identical error, so both
  use one bf16 pass for fp32 matmul. Anyone porting from CUDA (default "highest") gets
  ~4000x more error by default.
- torch strict/compile at `medium` take 2x as long as JAX or fuse (1.96 vs 0.93 ms) at the
  same error. Not explained yet.

## E4 fusion: one MLP block (2048x1024, bf16, forward)

| | JAX eager | JAX jit | strict | fuse | compile |
|---|---|---|---|---|---|
| ms | 3.97 | **0.40** | 1.00 | 0.75 | 0.54 |

- JAX: 26 jaxpr primitives -> 1 executable with 8 fusions + 2 dots.
- XLA dump: JAX wrote 39 modules (the eager pass compiles each primitive as its own module).
  **The TorchTPU dumps failed**: libtpu rejects `--xla_dump_to` in LIBTPU_INIT_ARGS
  ("Unknown command line flag 'xla_dump_to'. Did you mean: xla_jf_dump_to ?"), so there
  are no torch module counts yet.

## E5 recompile: 24 sequence lengths through the MLP

| | JAX jit | strict | fuse | compile |
|---|---|---|---|---|
| first pass (24 new shapes) | 11520 | 7032 | 12262 | 8751 |
| second pass (cached) | **4.8** | 18.4 | 13.5 | 16.7 |

- JAX compiles ~480 ms per new shape and then reuses it (cache_size reports 25).
- torch.compile hit `recompile_limit (8)` and fell back to eager for the remaining shapes.
  Its numbers mix compiled and eager runs. That is why its cached pass looks like strict.
- Strict eager also pays per shape (~290 ms) because its per-op cache key includes dims.

## E6 transformer block train step (B=8, S=512, d=1024, fwd+bwd+SGD)

| | JAX jit | strict | fuse | compile |
|---|---|---|---|---|
| step | **2.36** | 5.16 | 5.38 | 3.95 |
| first step | 2794 | 830 | 3320 | 5090 |

- ~325 GFLOP per step, so JAX runs at ~137 TFLOP/s (~70% of peak). torch.compile reaches
  ~82 TFLOP/s and strict ~63.
- Fuse was *slower* than strict here, as in E1: DeferAndFuse showed no gain on this
  workload. The traces (`results/trace_torch_*_block`) are where to look next.
- All four profiler traces were written (trace_ok=true). The Kineto warning about
  `PJRT_LoadedExecutable_Execute` events showed up in every torch mode.

## E7 sync: 10 steps of the 4096² chain, with and without a host read each step

| | JAX jit | strict | fuse | compile |
|---|---|---|---|---|
| no read | 1.20 | 134.9 | 103.8 | 1.28 |
| `.item()` each step | 4.79 | 140.8 | 107.6 | 6.35 |

- In compiled modes a host read costs ~0.35-0.5 ms per step (a device->host round trip
  plus lost overlap), so it is a 4-5x slowdown.
- In strict/fuse the per-op dispatch dominates, so the extra read is noise.


---

# Follow-up runs (same runtime, same day)

Raw data: `runs/v5e-2026-12-01-followup/` (results_followup/, logs_followup/). Scripts:
`followup.sh`, `train_extra.sh`, `train_*.py`, `trace_stats.py` (reads the "XLA Modules"
device timeline of a trace: modules per step, device busy time, idle gaps).

## What the traces show for E6 (block train step, bf16)

| | modules/step | device ms/step | span ms/step | device busy | idle gaps ms/step |
|---|---|---|---|---|---|
| JAX jit | 1 | 2.04 | 2.05 | 99.7% | 0.01 |
| strict | 35 | 4.51 | 5.13 | 87.8% | 0.63 |
| fuse | 18 | 3.00 | 5.36 | 55.9% | 2.36 |
| compile | 4 | 3.14 | 3.81 | 82.3% | 0.67 |

- Fuse cuts device time by a third against strict (3.0 vs 4.5 ms), but the TPU idles 44%
  of the time while the host builds and looks up graphs, so the wall time does not improve.
- torch.compile still launches 4 programs per step (forward, backward, optimizer and one
  more), not 1. Module names come from the first op of each region, so they don't say
  what is inside.

## DeferAndFuse: why no gain on the chain (E1)

| chain 4096², 128 ops | modules/call | device ms/call | wall ms (E1) |
|---|---|---|---|
| strict | 128 | 13.3 | 13.8 |
| fuse (default) | **64** | 10.0 | 10.6 |
| fuse, `TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0` | **1** | 0.71 | 2.6 |
| compile | 1 | 0.10 | 0.48 |
| JAX jit / eager | 1 / 256 | 0.10 / 13.2 | 0.25 / 31.3 |

- The repeated-op detector sees the loop body (mul, add) repeat and cuts a graph at each
  repeat: 64 graphs of 2 ops. Turning it off gives one graph and a 4x speedup (small: 6.9 -> 1.9 ms).
- Even as one graph, fuse's program takes 0.71 ms on the device against 0.10 ms for
  torch.compile/JAX on the same math. Not explained yet.
- With detection off, E6 (block) does not change (still 18 modules, 5.18 ms), so the block
  is split for a different reason.
- E7 with detection off: 74 ms without host reads and 37 ms with a read each step. Reads
  make it *faster*, probably because without them the deferred region grows across steps.
  Not verified.

## E2/E3 repeated 3x (fresh process each)

- The large-size numbers repeat within ~1-2%. The torch.compile dip at 8000/8200 is real
  (148/146 TFLOP/s against 173/170 for fuse, in all 3 runs), and so is strict's ~10% gap.
- Small sizes (1000-2048) vary by 10-30% between runs. They are overhead-bound; don't
  quote them as precise.
- The 2x `medium` fp32 gap is real: strict/compile take 1.90/1.92 ms, fuse 1.04, JAX 0.94,
  with the same error. Cause unknown.

## E4 XLA dump for TorchTPU: works through an env var

- `TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=DIR"` dumps HLO. Everything after the
  first `=` is taken as the path, so pass only that one flag.
- Strict MLP forward: one module per ATen op (ones, pow, mean, rsqrt, mul, add, mul,
  linear, gelu, linear, add). JAX: 1 module with 8 fusions + 2 dots.
- `torch.tpu.compiler.custom_compiler_options({"xla_dump_to": ...})` fails on
  `xla_dump_hlo_as_text='true'` ("not a valid bool"). Not retried with another spelling.
- `LIBTPU_INIT_ARGS=--xla_jf_dump_to` dumps TPU backend (LLO) passes, 3553 files.

## E5 with a higher Dynamo recompile limit

- `recompile_limit=64`: torch.compile first pass 12.2 s (~510 ms per shape), cached pass
  10.2 ms. That puts it in the same compile-per-shape regime as JAX (11.5 s / 4.8 ms).

## Training comparison: char-level GPT, same model in JAX and TorchTPU

Setup (`train_common.py`): tiny-shakespeare, vocab 65 padded to 128, 6 layers, d=384,
6 heads, seq 256, batch 64, AdamW (lr 1e-3, betas 0.9/0.95, wd 0.1, constant lr), 1000 steps.
Both start from the same numpy weights and see the same batches in the same order. fp32
params, default matmul precision (one bf16 pass in both, checked in E3). A host read every
50 steps.

| | step ms | TFLOP/s | MFU | first step | host ms/step | val loss | modules/step | device busy |
|---|---|---|---|---|---|---|---|---|
| JAX jit | **17.5** | 66.7 | 33.9% | 5.4 s | 11.9* | 1.656 | 2 | 96.5% |
| torch trainer (SingleTraceTrainer) | 18.7 | 62.4 | 31.7% | 2.7 s | 1.9 | 1.614 | 1 | 87.1% |
| torch.compile | 70.9 | 16.4 | 8.3% | 11.6 s | 27.5 | 1.660 | 5 | 94.9% |
| torch.compile, hand-written attention | 33.1 | 35.2 | 17.9% | 12.3 s | 10.8 | 1.624 | 5 | 91.4% |
| fuse | 53.3 | 21.9 | 11.1% | 6.4 s | 16.6 | 1.615 | 154 | 90.2% |
| fuse, hand-written attention | 47.7 | 24.4 | 12.4% | 3.3 s | 22.0 | 1.638 | 267 | 85.6% |
| strict | 71.5 | 16.3 | 8.3% | 1.1 s | 21.2 | 1.679 | 436 | 96.4% |
| strict, hand-written attention | 75.8 | 15.4 | 7.8% | 1.1 s | 27.9 | 1.614 | 484 | 96.7% |

\* host ms = time inside the step call. JAX's 11.9 ms most likely includes waiting for the
device (the device is 96.5% busy), not pure dispatch cost. Not verified.

**Speed**
- `SingleTraceTrainer` is TorchTPU's counterpart of `jax.jit(train_step)`. It traces
  fwd+bwd+AdamW with make_fx into **one** program, and comes within 7% of JAX.
- All other torch modes are **device-bound** (85-97% busy), so they lose on device time,
  not dispatch. Unfused per-op programs round-trip HBM for every elementwise op.
- Attention matters for torch.compile: replacing `F.scaled_dot_product_attention` with
  matmul + softmax halves the step (70.9 -> 33.1 ms). In strict it doesn't help (71.5 -> 75.8).
  This fits the SDPA op being an opaque unit that XLA can't fuse into the rest of the graph,
  but that is not verified. (SingleTraceTrainer forces `sdpa_kernel([OVERRIDEABLE, MATH])`.)
- torch.compile still splits the step into 5 programs and is 1.8x slower than trainer even
  with hand-written attention. Not explained yet.
- `torch.optim.AdamW` + torch.compile needs `capturable=True`. Otherwise the step counter
  stays on the CPU and the compiled graph fails ("expected tensor to be on tpu, got cpu").
- `torch.tpu.optimizers.Sgd` doesn't work in SingleTraceTrainer here (`aten._fused_sgd_` is
  not functional for aot_autograd). `ReferenceSgd` and `AdamW` do.

**Loss: same math, no systematic difference**
- All runs agree to within 1e-3 for the first ~28 steps (step 0: 4.9056 everywhere), then
  drift apart. Different XLA programs round differently, and a loss spike around steps 35-60
  (constant lr 1e-3, no warmup) amplifies the difference.
- Noise band: JAX with 4 data orders ends at 1.352-1.478 (mean of the last 100 steps).
  Every torch run (1.40-1.50) falls inside it. Same data order across frameworks
  (seed 11) gives JAX 1.363 vs trainer 1.514, and seed 1 gives JAX 1.478 vs trainer 1.403:
  the sign flips, so neither framework trains better.
- SingleTraceTrainer is deterministic: a rerun gives bit-identical losses.
- JAX with `highest` matmul precision: 48.9 ms/step (2.8x slower), final loss 1.396. Also
  inside the band, so here precision doesn't visibly change training.

## Open items

1. Fuse's one-graph chain is 7x slower on the device than compile/JAX (0.71 vs 0.10 ms).
2. What splits the block step into 18 fuse graphs and 4-5 torch.compile programs.
3. The 2x fp32 `medium` matmul time in strict/compile, and the compile dip at 8000/8200.
4. Train in bf16 (closer to real use); add lr warmup so the curves stay together longer.

---

# MLP deep dive

Raw data: `runs/v5e-2026-12-01-mlp/` (all tables: `mlp_tables.md`). Scripts: `mlp_common.py`,
`mlp_jax.py`, `mlp_torch.py`, `mlp_all.sh`, `mlp_report.py`.

One bf16 MLP block, d=1024 -> 4096 -> 1024 (RMSNorm, tanh GELU, residual), N = 256-65536
tokens. Two workloads:
- fwd: forward only.
- train: fwd + bwd of mean(y²) + SGD.

Torch train uses torch.optim.SGD. trainer uses SingleTraceTrainer + ReferenceSgd.
Roofline: v5e 197 TFLOP/s, 819 GB/s, ridge 240 FLOP/B. This MLP has an intensity of
720-820 FLOP/B, so it is compute-bound at any N once overheads are gone.
"% roofline" = ideal time / measured time.

**train step, ms (TFLOP/s, % roofline)**

| N | JAX jit | torch trainer | torch.compile | fuse | strict | JAX eager |
|---|---|---|---|---|---|---|
| 256 | **0.39** (33, 18%) | 0.58 (22, 12%) | 1.22 (11, 6%) | 2.28 (6, 3%) | 2.37 (5, 3%) | 28.2 |
| 1024 | **0.62** (84, 42%) | 0.85 (60, 31%) | 1.21 (43, 22%) | 2.22 (23, 12%) | 2.48 (21, 11%) | 31.0 |
| 4096 | **1.47** (140, 71%) | 1.83 (113, 57%) | 2.37 (87, 44%) | 3.16 (65, 33%) | 3.23 (64, 32%) | 28.2 |
| 16384 | **4.82** (171, 87%) | 5.58 (148, 75%) | 6.97 (118, 60%) | 7.43 (111, 56%) | 9.89 (83, 42%) | 28.4 |
| 65536 | **18.4** (179, 91%) | 20.5 (161, 82%) | 26.3 (125, 64%) | 24.6 (134, 68%) | 37.7 (88, 44%) | 91.4 |

**fwd, ms (TFLOP/s)**

| N | JAX jit | torch.compile | fuse | strict | JAX eager |
|---|---|---|---|---|---|
| 256 | **0.17** (26) | 0.31 (14) | 0.63 (7) | 0.99 (4) | 4.28 |
| 4096 | **0.61** (113) | 0.80 (86) | 1.10 (63) | 1.42 (49) | 3.96 |
| 65536 | **6.42** (171) | 7.15 (154) | 8.04 (137) | 12.8 (86) | 25.5 |

**From the traces** (5 steps each; device ms = TPU busy time per step)

| train | N=1024: modules / device ms / busy | N=16384: modules / device ms / busy |
|---|---|---|
| JAX jit | 1 / 0.32 / 51% | 1 / 4.50 / 94% |
| torch trainer | 1 / 0.34 / 39% | 1 / 4.89 / 89% |
| torch.compile | 5 / 0.52 / 43% | 5 / 6.20 / 90% |
| fuse | 12 / 0.54 / 23% | 12 / 5.93 / 80% |
| strict | 29 / 0.70 / 23% | 29 / 9.42 / 96% |
| JAX eager | 92 / 1.74 / 3% | 88 / 22.6 / 47% |

What the MLP shows:
- **Two regimes.** At small N (≤1024) every mode leaves the TPU idle most of the time
  (busy 23-51%). Wall time there is host overhead plus sync round trips; what matters is how
  few calls are launched and how cheap each one is. At large N, device time decides, and it
  depends on how much is fused into one program.
- **Host time per call** (time until the call returns): JAX jit 0.07-0.12 ms, trainer
  0.24-0.35, compile/fuse ~1.0, strict 1.1-1.4, JAX eager 28-91 ms. Every JAX eager op is
  dispatched synchronously from Python: host time equals wall time.
- **One program per step wins, and the order holds at every N:** JAX jit > trainer >
  compile ≈ fuse > strict.
  - At N=16384 a single program on the device takes 4.5 ms for JAX and 4.9 for trainer.
  - compile's 5 programs take 6.2 ms, fuse's 12 take 5.9 ms, and strict's 29 take 9.4 ms.
    Unfused gelu/norm/residual ops each round-trip HBM.
- **Forward:** fuse and torch.compile both reach a single program, but the torch programs run
  10-30% longer on the device than JAX's. At N=1024: 0.142 / 0.155 ms vs 0.107.
- **Memory** (torch peak, reset per config, N=65536 train): trainer 820 MiB, compile/fuse
  2.9 GiB, strict 5.4 GiB. The single traced program frees and reuses intermediates; per-op
  execution keeps them all alive. The JAX column in `mlp_tables.md` is a running peak for
  the whole process (`memory_stats` has no reset), so it isn't comparable.
- **Compile cost:** strict compiles small per-op programs (first call ~0.35 s and a cache
  that reuses across shapes). Everything else spends 1-3.7 s on a first call per shape.
- **Numerics** (fwd, N=1024, max error vs float64 from the same bf16 inputs): JAX jit
  3.2e-3, all torch modes 4.0e-3, JAX eager 4.3e-3. JAX jit is the most accurate, probably
  because fusion keeps intermediates in fp32 instead of rounding to bf16 between ops.
  Not verified.
