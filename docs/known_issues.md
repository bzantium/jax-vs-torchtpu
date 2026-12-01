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
- **`set_float32_matmul_precision` has no effect under `torch.compile`**: compiled fp32 matmuls
  always ran as one bf16 pass (error 2.35e-3, the "medium" result), even with `high` or `highest`
  set before the first compile in a fresh process (`bench/precision_per_process` in the raw
  results). Strict eager and DeferAndFuse honor the setting. JAX's `precision=` argument works
  under jit.
- **Views as compiled inputs recompile every step**: passing `batches_on_device[i]` (a view whose
  storage offset changes each step) to `SingleTraceTrainer`'s step makes Dynamo recompile until
  `FailOnRecompileLimitHit: Hard failure due to fullgraph=True`. Pass `batches_on_device[i].clone()`.
- **XLA dumps**: `LIBTPU_INIT_ARGS=--xla_dump_to` is rejected (`Unknown command line flag
  'xla_dump_to'`). `TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=DIR"` works, but takes a single
  flag: everything after the first `=` becomes the path (a comma-separated second flag ends up in
  the directory name). `torch.tpu.compiler.custom_compiler_options({"xla_dump_hlo_as_text": "true"})`
  fails with `'true' is not a valid bool value`. Dumps from compiled (`torch.compile`) programs
  did not appear in the eager dump directory.
- **`torch.tpu.synchronize()`** is internal; call `torch.accelerator.synchronize()`.
- **Profiler**: `torch.profiler` with `ProfilerActivity.TPU` records the device "XLA Modules" and
  "XLA Ops" timelines; each run logs a harmless Kineto warning about
  `PJRT_LoadedExecutable_Execute` events. `TpuProfilerConfig` lives at
  `torch.tpu.profiler.TpuProfilerConfig` (not `torch_tpu.profiler`); it is not needed for the
  numbers here.
- **Python scalars are runtime arguments**: in eager and DeferAndFuse, `x * 1.0001` passes
  `1.0001` to the compiled graph as an `f64[]` parameter, so XLA can't fold it. JAX bakes Python
  scalars in as constants of the array's dtype. See E1 in `docs/results.md`.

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
