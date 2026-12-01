# Known issues

Things that broke or behaved unexpectedly while building these benchmarks, with the workaround
used. Versions: TorchTPU 0.2.0 (torch 2.14.1), JAX 0.11.2, libtpu 0.0.50, Colab TPU v5e-1 image of
2026-12-01.

## TorchTPU

- **`torch.optim.AdamW` under `torch.compile`**: with the default `capturable=False` the step
  counter stays on the CPU and the compiled graph fails with
  `failed to get buffer from argument tensor ... expected tensor to be on tpu, got cpu`.
  Workaround: `torch.optim.AdamW(..., capturable=True)` (`bench/train_torch.py`).
- **`torch.tpu.optimizers.Sgd` in `SingleTraceTrainer`**: lowers to `aten._fused_sgd_`, which
  aot_autograd rejects (`expected to have an entirely functional graph`). `ReferenceSgd`
  (`torch_tpu._internal.optimizers.sgd`) and `torch.tpu.optimizers.AdamW` work
  (`bench/mlp_torch.py`).
- **Segfault at interpreter exit after `SingleTraceTrainer`**: a SIGSEGV in
  `PjRtCApiLoadedExecutable::~PjRtCApiLoadedExecutable` during the final garbage collection
  (`Py_RunMain -> PyGC_Collect`). It happens after the script has saved its results, so the data is
  fine, but the exit code is 139.
- **PyTorch's compile cache ignores `set_float32_matmul_precision`**: with a warm cache,
  torch.compile reused programs compiled at another precision, so `high` and `highest` gave the
  one-pass error (2.35e-3), even with one setting per fresh process (`bench/precision_per_process`
  in the raw results). With a cold cache (`TORCHINDUCTOR_CACHE_DIR` set to a new directory) it
  honors the setting.
- **Indexing a device tensor with a Python int compiles a program per index**: with all batches
  uploaded up front, `batches[i]` (a view, then `.clone()`) produced a new XLA program for every
  `i`: 45 compilations in 12 steps, 1,032 in 1,000 (no Dynamo recompiles in `TORCH_LOGS=recompiles`).
  The view's storage offset is baked into the program as a constant, probably because StableHLO has
  no strided views. Without `.clone()`, `SingleTraceTrainer` failed with
  `FailOnRecompileLimitHit`. Index with a device tensor (`torch.index_select(batches, 0, idx)`)
  instead; the benchmarks upload each batch from the host.
- **`torch.compile` first-call times can be warm across processes**: PyTorch's own compile caches
  (FX graph / AOT autograd, under `/tmp/torchinductor_<user>`) persist between processes, so a
  repeated `torch.compile` run can compile faster (E5 with `recompile_limit=64`: 12.2 s in an
  earlier run, 2.2 s when rerun after the same shapes had been compiled). TorchTPU's own compile
  cache does not persist by default (each repeat recompiled the same 33 programs), and JAX's
  persistent cache is off. Clear `/tmp/torchinductor_*` for cold numbers.
- **`allow_excess_precision` on TorchTPU and warm compile caches**: with a warm PyTorch compile
  cache, `torch.tpu.allow_excess_precision = True` seemed to do nothing, because cached programs
  compiled without it were reused. With a cold cache it makes torch.compile's fused elementwise
  chain as fast as JAX's.
- **`torch.tpu.ops.splash_sdpa` (Pallas splash attention) can't be used in `SingleTraceTrainer`**:
  its `autograd.Function` has no `setup_context`, which the functorch transform the trainer uses
  requires (`RuntimeError: In order to use an autograd.Function with functorch transforms ...`).
  It works in strict eager and DeferAndFuse. Under torch.compile the backend fails on the reshape
  after it (`view(): cannot create a view of shape [8, 512, 1024] from the input tensor of shape
  [8, 512, 8, 128] and strides [524288, 128, 65536, 1]`), also with `.contiguous()` before the
  reshape.
- **`nn.Linear`'s (out, in) weight layout costs time in the second matmul of an MLP**: 182 us
  against 98 us for the same matmul with an (in, out) weight in DeferAndFuse (E4 in
  `docs/results.md`). JAX barely notices the layout.
- **XLA dumps**: `LIBTPU_INIT_ARGS=--xla_dump_to` is rejected (`Unknown command line flag
  'xla_dump_to'`). `TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=DIR"` works, but takes a single
  flag: everything after the first `=` becomes the path (a comma-separated second flag ends up in
  the directory name). `torch.tpu.compiler.custom_compiler_options({"xla_dump_hlo_as_text": "true"})`
  fails with `'true' is not a valid bool value`. In one early run a small `torch.compile` chain
  program did not show up in the dump directory; SingleTraceTrainer's whole-step program does.
- **`torch.tpu.synchronize()`** is internal; call `torch.accelerator.synchronize()`.
- **Profiler**: `torch.profiler` with `ProfilerActivity.TPU` records the device "XLA Modules" and
  "XLA Ops" timelines; each run logs a harmless Kineto warning about
  `PJRT_LoadedExecutable_Execute` events. `TpuProfilerConfig` lives at
  `torch.tpu.profiler.TpuProfilerConfig` (not `torch_tpu.profiler`); it is not needed for the
  numbers here.
- **Python scalars are runtime arguments**: in eager and DeferAndFuse, `x * 1.0001` passes
  `1.0001` to the compiled graph as an `f64[]` parameter, so XLA can't fold it. JAX and
  torch.compile bake Python scalars in as constants. See E1 in `docs/results.md`.

## JAX

- `jax.disable_jit()` is a debugging mode, not JAX's eager mode: it inlines every inner `@jit`.
  JAX's op-by-op mode is calling the function without `jax.jit`; the benchmarks use that
  (`EAGER_STYLE=plain`) and keep `disable_jit` only as a reference row.
- `jax.devices()[0].memory_stats()["peak_bytes_in_use"]` has no reset, so peak memory is
  measured one configuration per process.

## Colab

- TPU runtimes (v5e-1, v6e-1) were often unavailable: `create_runtime` timed out about 30 times
  before a v5e-1 came up. The runtime has no idle protection when driven through the API, so a
  heartbeat (a small `execute_code` call every 20 minutes) kept it alive.
- Transparent hugepages are off on the image (JAX warns at startup); it affects startup time only.

## Filed upstream (google-pytorch/torch_tpu, reproduced on 0.3.0)

- tanh GELU lowered as `x / (1 + exp(-2z))`: [#7277](https://github.com/google-pytorch/torch_tpu/issues/7277)
- `splash_sdpa` has no `setup_context` (no SingleTraceTrainer, no `torch.func`):
  [#7278](https://github.com/google-pytorch/torch_tpu/issues/7278), fix in
  [#7281](https://github.com/google-pytorch/torch_tpu/pull/7281)
- SDPA under torch.compile goes through `_scaled_dot_product_cudnn_attention` and copies:
  [#7279](https://github.com/google-pytorch/torch_tpu/issues/7279)
- the compile cache ignores `allow_excess_precision`:
  [#7280](https://github.com/google-pytorch/torch_tpu/issues/7280), fix in
  [#7282](https://github.com/google-pytorch/torch_tpu/pull/7282) (the `set_float32_matmul_precision`
  half is already fixed on main after 0.3.0)
