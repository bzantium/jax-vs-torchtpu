"""Shared helpers: timing, results, experiment sizes. Framework-free."""
import json
import os
import platform
import statistics
import time

OUT = os.environ.get("BENCH_OUT", "results")

# E1: a chain of cheap elementwise ops, small and large. Two variants:
#   const : x = x * 1.0001 + 0.0001 with Python scalars. JAX bakes them in as bf16 constants
#           (1.0001 rounds to 1.0, so XLA can drop the multiply and fold the adds); TorchTPU passes
#           them as runtime f64 arguments, so all 128 ops run. Kept to show that difference.
#   tensor: x = x * a + b with a, b 0-d bf16 device arrays passed as inputs, so neither compiler
#           can fold anything: the fair comparison of dispatch and fusion.
CHAIN_STEPS = 64            # each step is a mul and an add -> 128 ops
CHAIN_SHAPES = {"small": (8, 128), "large": (4096, 4096)}

# E2: square bf16 matmuls, aligned and not aligned to the 128x128 MXU.
MATMUL_SIZES = [int(n) for n in os.environ.get(
    "MATMUL_SIZES", "1024,2048,4096,8192,1000,2000,4000,4100,8000,8200").split(",")]

# E4: one MLP block over sequences of changing length.
RECOMPILE_LENGTHS = [64 + 8 * i for i in range(24)]   # 24 distinct shapes
D_MODEL = 1024

# E5: one transformer block, forward + backward + SGD.
BLOCK = dict(batch=8, seq=512, d=1024, heads=8, ffn=4096)

PIPELINE_K = int(os.environ.get("PIPELINE_K", 20))


def timeit(fn, sync, warmup=3, iters=20):
    """Median wall time of fn() in ms, synchronizing after each call (latency of one call)."""
    for _ in range(warmup):
        fn()
        sync()
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        fn()
        sync()
        times.append((time.perf_counter() - t) * 1e3)
    return statistics.median(times)


def timeit_pipelined(fn, sync, k=PIPELINE_K, reps=5, warmup=3, keep=None):
    """ms per call when k calls are issued back to back with one sync at the end (throughput).
    Median over reps. This is how a training loop that doesn't read results every step runs.
    keep() returns the call's result; every queued result is held until after the sync, because
    DeferAndFuse skips work whose result is dropped (a later call overwriting out[0] would do that)."""
    for _ in range(warmup):
        fn()
    sync()
    per = []
    for _ in range(reps):
        held = []
        t = time.perf_counter()
        for _ in range(k):
            fn()
            if keep is not None:
                held.append(keep())
        sync()
        per.append((time.perf_counter() - t) * 1e3 / k)
        del held
    return statistics.median(per)


def cold_compile_cache():
    """Point PyTorch's on-disk compile caches (Inductor/FX graph, AOT autograd) at a fresh directory
    so torch.compile first-call times are cold in every process (they persist across processes
    otherwise). Call before importing torch."""
    import tempfile
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", tempfile.mkdtemp(prefix="inductor_"))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "0")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "0")


def first_call(fn, sync):
    """Wall time of a first call in ms (includes tracing and compilation)."""
    t = time.perf_counter()
    fn()
    sync()
    return (time.perf_counter() - t) * 1e3


def meta(extra=None):
    """Provenance stored next to every result: code version, host, relevant env vars."""
    env = {k: v for k, v in os.environ.items()
           if k.startswith(("TORCH_TPU_", "XLA_", "LIBTPU_", "JAX_", "GPT_", "MLP_")) or k in
           ("MODE", "LD_PRELOAD", "H2D", "H2D_PIN", "DTYPE", "ATTN", "WEIGHT_LAYOUT", "ACT", "COMPILED_AUTOGRAD", "DEVICE_BATCHES", "STEPS",
            "ADAMW_FUSED", "EAGER_OPT_LEVEL", "PRECISIONS", "TORCH_LOGS", "ALLOW_EXCESS_PRECISION", "TORCHINDUCTOR_CACHE_DIR", "EAGER_STYLE", "RECOMPILE_LIMIT", "PIPELINE_K", "DATA_SEED", "RUN_TAG")}
    m = {"git_sha": os.environ.get("GIT_SHA", "unknown"), "python": platform.python_version(),
         "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "env": env,
         "versions": versions(), "host": host()}
    m.update(extra or {})
    return m


VERSIONED = ("jax", "jaxlib", "libtpu", "torch", "torch-tpu", "optax", "numpy")


def versions():
    """Installed versions of the packages a result depends on (None if not installed)."""
    from importlib import metadata
    out = {}
    for p in VERSIONED:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def host():
    """CPU model and core count of the host (the TPU's host CPU runs dispatch and Python)."""
    model = platform.processor() or ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": model, "cores": os.cpu_count()}


def save(name, data, extra_meta=None):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".json")
    if isinstance(data, dict):
        data = dict(data, _meta=meta(extra_meta))
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    print("saved", path)
    print(json.dumps(data, indent=1)[:3000])
