# JAX vs TorchTPU on TPU: research notes and plan

Goal: a blog post, "How differently do JAX and TorchTPU work on TPU?" Explain the TPU
hardware, then show with experiments how each framework turns Python into TPU work.

## Status (2026-12-01)

> This section and "Experiments" below are the state of the first run (TorchTPU 0.2.0); the paths
> they name (RESULTS.md, runs/...) are in git history under [archive/2026-12-01/](https://github.com/bzantium/jax-vs-torchtpu/tree/e41c617c66f8b2ff864434fbf586a813055cd16b/archive/2026-12-01), and
> the scripts are `scripts/run_all.sh` with outputs in `results/raw/<run>/`. The TorchTPU 0.3.0
> findings read from the code are in "What changed in torch_tpu 0.2.0 to 0.3.0" further down.

- Research done (below). All experiments ran on a Colab v5e-1 on 2026-12-01 (TPU came up
  after ~20 create_runtime retries). Results summary: RESULTS.md; raw: runs/v5e-2026-12-01/.
  Follow-ups (traces, DeferAndFuse, repeats, GPT training comparison, MLP deep dive) ran the
  same day: runs/v5e-2026-12-01-followup/ and runs/v5e-2026-12-01-mlp/. Open items: RESULTS.md.
- Target hardware: a single v5e-1 (or v6e-1) on Colab. Colab had no TPU capacity on
  2026-12-01 afternoon (15+ create_runtime attempts timed out or returned UNAVAILABLE;
  CPU runtimes worked). Evening retry, same day: 14 more create_runtime calls (7x V6E1,
  7x V5E1, both listed as eligible) all timed out; list_runtimes stayed empty. No GCP fallback: the credits on
  torchtpu-sprint-2026 are used up, so Colab is the only option.
- Colab TPU image already ships torch 2.14 + torch_tpu 0.2.0 + jax + libtpu 0.0.50 in
  system Python. The verl work used a Python 3.12 venv with jax 0.12.0.1 and torch 2.13.
  On Colab, `UV_SYSTEM_PYTHON=1` makes uv ignore the venv: pass `--python <venv>/bin/python`.

## TPU hardware (v5e unless noted)

- One TensorCore per chip: 4 MXUs (128x128 systolic arrays, bf16 in, fp32 accumulate),
  a VPU (8 sublanes x 128 lanes; one vreg = 8x128 fp32), a scalar core that issues all
  instructions and DMAs. v6e: 256x256 MXUs, VPU does packed bf16.
- Memory: HBM 16 GiB at 819 GB/s (v6e: 32 GiB, 1.6 TB/s) -> VMEM (on-chip scratchpad,
  compiler/programmer managed) -> vregs -> MXU/VPU. DMAs overlap with compute.
- Roofline: 197 TFLOP/s bf16 / 819 GB/s = ~240 FLOP/byte on v5e (~575 on v6e).
- Pad matmul dims to multiples of 128 (256 on v6e); bf16 tiles are 16x128.
- Host link: PCIe ~16 GB/s per chip, ~100x slower than HBM.
- The TPU runs compiled XLA programs; there are no per-op CUDA-style kernel launches,
  so how much work goes into one program matters.

## JAX

- Async dispatch: ops return futures; Python runs ahead; block_until_ready() to time.
- Eager (op by op): every primitive is its own small compiled program; no fusion across ops.
- jax.jit: traces the whole function once to a jaxpr, compiles one XLA program, caches
  it per input shape/dtype (and static args); a new shape means a new compile.
- One process per host. Sharding through Shardy/SPMD.
- Profiling: jax.profiler.trace(dir), view with `xprof --port 8791 <dir>`.
- Default matmul precision on TPU: bf16 single pass.

## TorchTPU (0.2.0)

- A C++ backend on the PyTorch dispatcher (PrivateUse1). Device "tpu". No JAX dependency.
- Every ATen op creates a DeferredOp (a StableHLO builder plus output shape/dtype), pushed
  to the current stream; Python returns immediately.
- A background materialization worker cuts the stream into blocks, looks them up in a
  compile cache (key = shapeless graph + dims + compile options), compiles misses on a
  thread pool, and enqueues executables on PjRt.
- Modes (read once at import):
  - Strict eager (default): one op at a time, compiled at -O1, very reusable cache.
  - DeferAndFuse: TORCH_TPU_DEFER_AND_FUSE=1 (or torch.tpu.set_eager_mode(...)). Ops stay
    deferred until a device-to-host read (.item(), .cpu(), print), a synchronize, a
    data-dependent branch, or a detected repeated op sequence; then the live region is
    compiled at -O2 as one graph. Dead tensors are skipped. Claims up to ~50% over strict.
  - torch.compile(backend="tpu"): Dynamo FX graph -> one StableHLO program -> XLA -O2;
    calls skip DeferredOp creation. dynamic=False is forced for now.
  - Debug: TORCH_TPU_LAUNCH_BLOCKING=1 syncs every op.
- Dispatch: a PjRt enqueue costs ~50 us or less; small ops in strict eager can leave the
  TPU idle ("microbubbles").
- torch.empty allocates no HBM until read. Views are decomposed (StableHLO has no strides).
- Precision: torch.set_float32_matmul_precision medium/high/highest = 1/3/6 bf16 passes;
  default medium (CUDA default is highest).
- One process per device; collectives lowered to StableHLO; backend "tpu_dist".
- Profiling: torch.profiler with ProfilerActivity CPU+TPU and a TpuProfilerConfig; view in xprof.

## What changed in torch_tpu 0.2.0 to 0.3.0, read from the code (round 12)

Source: the upstream repo at the tips of the release branches, `release/0.2.0` (8db05a52) and
`release/0.3.0` (68fdc954); there is no v0.3.0 tag. The wheels in `.cache/src/` match these
branches for the Python files compared. libtpu 0.0.53.2 is closed source; only its strings were
read (`strings libtpu.so`).

### Why `.to("tpu")` now blocks the host every step

- 0.2.0: a blocking host-to-device copy awaited only that copy's own buffer
  ([csrc/pjrt/pjrt_transfer.cc:294-305](https://github.com/google-pytorch/torch_tpu/blob/8db05a526945a58fa23885339572d07c485adff4/csrc/pjrt/pjrt_transfer.cc#L294-L305): `future.Await()` on the new buffer). Work already
  queued on the stream (the previous step) kept running while Python went on to the next step.
- 0.3.0: [a5d6af14](https://github.com/google-pytorch/torch_tpu/commit/a5d6af1402572a7405c769eebc3a2dfa1758481b) (Define TransferSyncMode enum) and
  [7862132e](https://github.com/google-pytorch/torch_tpu/commit/7862132e494be3f7aba40760227f651344d745cd) (Define and apply eager blocking semantics) make a
  blocking copy "fully synchronize the stream it takes place on", as CUDA does.
  [csrc/ops/copy_from/copy_common.h:41-54](https://github.com/google-pytorch/torch_tpu/blob/68fdc954ae6a0f3c3becacc31d5bbd1bd30fce5a/csrc/ops/copy_from/copy_common.h#L41-L54) defines `kEagerBlocking`;
  [csrc/ops/copy_from/copy_common.cc:206-216](https://github.com/google-pytorch/torch_tpu/blob/68fdc954ae6a0f3c3becacc31d5bbd1bd30fce5a/csrc/ops/copy_from/copy_common.cc#L206-L216) picks it whenever `non_blocking=False`;
  [csrc/ops/copy_from/cpu_to_tpu.cc:165-177](https://github.com/google-pytorch/torch_tpu/blob/68fdc954ae6a0f3c3becacc31d5bbd1bd30fce5a/csrc/ops/copy_from/cpu_to_tpu.cc#L165-L177) then calls
  `MaterializeCurrentStream(kCpuTransfer)` and `Synchronize()`, so the host waits for every
  program queued before the copy, including the previous train step.
- `non_blocking=True` takes `kEagerNonBlocking`: the copy is recorded on the stream and the call
  returns; the source is first copied into pinned memory if it is not pinned
  ([csrc/ops/copy_from/cpu_to_tpu.cc:122-125](https://github.com/google-pytorch/torch_tpu/blob/68fdc954ae6a0f3c3becacc31d5bbd1bd30fce5a/csrc/ops/copy_from/cpu_to_tpu.cc#L122-L125),
  [ab218d63](https://github.com/google-pytorch/torch_tpu/commit/ab218d6367d61140d0de9a46c2682b83d233dbed) (Replicate CUDA pinning behavior for non-blocking transfers)).
- There is no switch that restores the 0.2.0 behaviour for blocking copies (the only other mode,
  `kIsolated`, is used internally while tracing an FX graph). The measurement that confirms it is
  E29: with `non_blocking=True` the trainer step goes from 17.66 to 14.66 ms and host dispatch from
  17.35 to 1.84 ms; pinning the batch first gives the same.
- torch 2.15: the only torch-version gate in these files is `TT_TORCH_VERSION_GE(2, 14)` in
  `copy_common.cc:145`, true for both 2.14 and 2.15, so the torch version does not pick a different
  path here.

### Why the trainer's attention now runs a custom kernel

- SingleTraceTrainer restricts SDPA to the OVERRIDEABLE and MATH backends while it traces, in both
  releases ([src/torch_tpu/_internal/optimizers/single_trace_trainer.py:102-105](https://github.com/google-pytorch/torch_tpu/blob/68fdc954ae6a0f3c3becacc31d5bbd1bd30fce5a/src/torch_tpu/_internal/optimizers/single_trace_trainer.py#L102-L105)). So
  the trainer never takes TorchTPU's FlashAttention (Kiln) kernel, and the new short-sequence
  routing ([9d8cd69a](https://github.com/google-pytorch/torch_tpu/commit/9d8cd69a8a0a5844ce13b2905aeb2c1450ce7789) (Route single-tile and memory-bounded sub-tile SDPA to SHLO),
  `ShouldPreferShloSdpa` at [csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_aten_kernels.cc:114-165](https://github.com/google-pytorch/torch_tpu/blob/68fdc954ae6a0f3c3becacc31d5bbd1bd30fce5a/csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_aten_kernels.cc#L114-L165))
  does not apply to it at any sequence length. Both dumps agree: the step's attention is
  `scaled_dot_product_fused_attention_overrideable`, the StableHLO lowering, at seq 256 in 0.2.0
  and 0.3.0 and at seq 1024 in 0.3.0.
- What changed is how that StableHLO lowering writes the softmax. 0.2.0 wrote
  `exp * (1 / sum)` for sequences aligned to 128 when the head dimension is below 128
  ([csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_shlo.cc:176-190](https://github.com/google-pytorch/torch_tpu/blob/8db05a526945a58fa23885339572d07c485adff4/csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_shlo.cc#L176-L190),
  `CanUseXlaOnlineSoftmax`, and its use at
  [csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_shlo.cc:521-528](https://github.com/google-pytorch/torch_tpu/blob/8db05a526945a58fa23885339572d07c485adff4/csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_shlo.cc#L521-L528)).
  Its own comment says the `exp / sum` form is what lets XLA's `MatchSoftmax` rewriter replace the
  attention with a "VMEM-tiled online-softmax custom call", and the code kept head_dim < 128 off
  that path. Our GPT has head_dim 64 (d 384, 6 heads; 768 / 12 at seq 1024).
- [3bafaf87](https://github.com/google-pytorch/torch_tpu/commit/3bafaf878f9d931c9ccb5539cdc6cef1844c9cff) (Revert shape-gated SDPA overrideable routing and softmax heuristics)
  removed that gate: the lowering now "unconditionally emit[s] canonical `Div(exp_val, sum_exp_broadcasted)`
  across all tensor shapes, enabling XLA's `MatchSoftmax` (`online-softmax`) fusion"
  ([csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_shlo.cc:479-484](https://github.com/google-pytorch/torch_tpu/blob/68fdc954ae6a0f3c3becacc31d5bbd1bd30fce5a/csrc/ops/scaled_dot_product_attention/scaled_dot_product_attention_shlo.cc#L479-L484)).
  `MatchSoftmax` and `online-softmax` are symbols in libtpu 0.0.53.2.
- Measured on 0.3.0: 6 `tpu_custom_call` in the trainer's step at seq 256 and at 1024 (one per
  layer), none in the 0.2.0 step; the attention's device cost over the written-out path is
  2.2 ms (14.57 against 12.38 ms). Copies tied to the SDPA in the step: 6 in 0.2.0, 36 in 0.3.0
  (24 `as_strided`, 12 `as_strided_inverse`; `analysis/hlo_copies.py`). That the copies are layout
  changes for the custom call's operands is an inference: the rewrite happens inside libtpu.
- The one-flag check (E32, `scripts/run_flashflag.sh`) turns the rewrite off with the libtpu flag
  `xla_tpu_enable_flash_attention=false` (a string in libtpu.so; its effect is what the run
  measures) and counts the custom calls again.
- Not the cause in the trainer: the Kiln FlashAttention migration
  ([d7be622f](https://github.com/google-pytorch/torch_tpu/commit/d7be622f20d60dc1172798758c153b0636433fae) (Migrate FlashAttention kernels to Kiln)) and the
  new tiling heuristics, because the trainer never selects that backend. They do apply to eager,
  DeferAndFuse and torch.compile SDPA above 256 tokens.

## Experiments (scripts in this folder)

| Exp | What it shows |
|---|---|
| chain | 128 tiny elementwise ops: per-op dispatch cost vs fusion (JAX eager/jit, torch strict/fuse/compile) |
| matmul | bf16 TFLOP/s for sizes aligned and not aligned to 128 (same XLA backend, so both should match) |
| precision | fp32 matmul default precision: speed and error vs float64 |
| fusion | one MLP block: jaxpr primitives vs XLA fusions; HLO modules dumped per mode |
| recompile | 24 sequence lengths: compile cost per shape (also torch.compile's recompile limit) |
| block | transformer block train step time + XProf trace per framework/mode |
| sync | a .item() every step: how a host read breaks deferral/fusion |

Run: `bash run_all.sh` on the TPU host; results land in results/ and logs/.

## Sources

- https://torchtpu.readthedocs.io/en/0.2.0/torchtpu_execution_model/
- https://arxiv.org/html/2610.24161v2
- https://pytorch.org/blog/introducing-torchtpu/
- https://dev.to/gde/torchtpu-performance-execution-modes-xprof-and-pallas-kernels-5995
- https://jax-ml.github.io/scaling-book/tpus/
- https://docs.cloud.google.com/tpu/docs/v5e
- https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm
- https://docs.jax.dev/en/latest/async_dispatch.html
- https://docs.jax.dev/en/latest/jit-compilation.html
- https://docs.jax.dev/en/latest/profiling.html


## Parked threads

### Why SingleTraceTrainer idles with batches already on the device

- **Seen so far:** train.tsv `devbatch` 22.67 ms, `devbatchidx` 23.50 ms against 11.2 ms; device
  time 11.07 ms; host 8.0-8.2 ms per step; 2-3 programs per step instead of 1. JAX unaffected.
- **Next experiment:** a profile of the devbatch run (host and device timelines) to find the wait.
- **Why parked:** the post's runs copy batches from the host; this is a caveat, not the comparison.
- **Own post?** Part of a "TorchTPU input pipelines" note, for people moving data loaders to TPU.

### Why the (out, in) layout makes a fused exp GELU dearer than a tanh one

- **Seen so far:** layout.tsv: the (out, in) cost is 1 us with ReLU, 10 us with tanh GELU, 47 us
  with exp/divide GELU; the HLO has the same fusions and dim_labels.
- **Next experiment:** the TPU per-op schedule (XProf op profile / LLO dump) of the two fusions.
- **Why parked:** a third level of "why" under the layout surprise; the post only needs that the
  GELU, not the layout, is the cost.
- **Own post?** An XLA-on-TPU fusion deep dive, for compiler-minded readers.

### Where torch.compile's written-out GPT step spends its device time

- **Seen so far:** 21.4 ms step, 19.8 ms device, 99.8% busy, 5.8 ms copies; JAX 10.2 ms.
- **Next experiment:** an op breakdown of that profile ([op_breakdown.py](https://github.com/bzantium/jax-vs-torchtpu/blob/e41c617c66f8b2ff864434fbf586a813055cd16b/archive/2026-12-01/scripts/op_breakdown.py), in git history).
- **Why parked:** the post's guidance for training is SingleTraceTrainer; torch.compile's step is
  context, not the comparison.
- **Own post?** No, a line in known_issues.md once broken down.

### Why the same attention code runs slower in TorchTPU than in JAX

- **Seen so far:** written-out bf16 attention on both sides: JAX 10.23 ms against the trainer's
  12.09 at seq 256 (train.tsv `manualattn`), 65.45 against 78.64 at seq 1024 (train_scale.tsv);
  GELU explains about 1-1.7 ms of it. The trainer's SDPA lowering is faster than its written-out
  attention at both sizes.
- **Next experiment:** optimized-HLO dumps of the trainer `manualattn` and JAX `bf16attn` steps at
  seq 1024, diffed with analysis/hlo_copies.py; trainer `manualattn` with ACT=relu and excess on.
- **Why parked:** a third level under the attention-precision thread; the post states the gap and
  that it isn't a default.
- **Own post?** Yes, with the layout/GELU thread: "how TorchTPU lowers attention and activations".

### Splash attention inside SingleTraceTrainer, and longer sequences

- **Seen so far:** JAX splash 46.7 ms against trainer SDPA 62.1 at seq 1024 (train_scale.tsv);
  splash slower than XLA attention at seq 256 (14.4 against 12.7 ms). torch.tpu.ops.splash_sdpa's
  autograd function has no setup_context, so make_fx can't trace it.
- **Next experiment:** a setup_context patch for splash_sdpa, then the seq-1024 GPT in the trainer;
  sequences 512, 2048, 4096 on both sides.
- **Why parked:** the size question reached its second level; the post's guidance is set.
- **Own post?** Possibly, "long-context training on TPU from PyTorch".
