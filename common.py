"""Shared helpers: timing, results, experiment sizes. Framework-free."""
import json
import os
import statistics
import time

OUT = os.environ.get("BENCH_OUT", "results")

# E1: a chain of cheap elementwise ops, small and large.
CHAIN_STEPS = 64            # each step is a mul and an add -> 128 ops
CHAIN_SHAPES = {"small": (8, 128), "large": (4096, 4096)}

# E2: square bf16 matmuls, aligned and not aligned to the 128x128 MXU.
MATMUL_SIZES = [int(n) for n in os.environ.get("MATMUL_SIZES", "1024,2048,4096,8192,1000,2000,4000,4100,8000,8200").split(",")]

# E4: one MLP block over sequences of changing length.
RECOMPILE_LENGTHS = [64 + 8 * i for i in range(24)]   # 24 distinct shapes
D_MODEL = 1024

# E5: one transformer block, forward + backward + SGD.
BLOCK = dict(batch=8, seq=512, d=1024, heads=8, ffn=4096)


def timeit(fn, sync, warmup=3, iters=20):
    """Median wall time of fn() in ms, synchronizing after each call."""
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


def first_call(fn, sync):
    """Wall time of a first call in ms (includes tracing and compilation)."""
    t = time.perf_counter()
    fn()
    sync()
    return (time.perf_counter() - t) * 1e3


def save(name, data):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".json")
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    print("saved", path)
    print(json.dumps(data, indent=1)[:3000])
