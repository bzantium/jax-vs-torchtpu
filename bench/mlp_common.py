"""MLP deep dive, shared parts. Framework-free.

One MLP block, bf16:  y = x + W2 @ gelu(W1 @ rmsnorm(x) * g)   (d -> 4d -> d, no biases)
Two workloads per framework/mode, over a sweep of token counts N:
  fwd   : forward only
  train : forward + backward of mean(y^2) + SGD update of W1, W2, g

Metrics per (workload, N):
  ms (median, p10, p90), host_ms (time until the call returns, before sync),
  first_ms (first call: trace + compile), TFLOP/s and % of peak,
  GB/s against a minimum-traffic model, arithmetic intensity vs the roofline ridge,
  peak device memory where the framework exposes it (the driver runs one config per process, since
  JAX's memory_stats has no reset and torch's reset can't free what the previous config still holds),
  ms_pipe: PIPELINE_K calls back to back with one sync (throughput).
Intensity = flops / min_bytes, where min_bytes is a lower bound on HBM traffic (perfect fusion), so
the intensity is an upper bound; JAX also reports XLA's own "bytes accessed".
Plus: profile traces at a small and a large N (modules/step, device busy, idle gaps),
and the fwd output error against a float64 reference.
"""
import json
import os
import statistics
import time

OUT = os.environ.get("BENCH_OUT", "results_mlp")
D = 1024
F = 4 * D
TOKENS = [int(t) for t in os.environ.get("MLP_TOKENS", "256,1024,4096,16384,65536").split(",")]
PROFILE_TOKENS = [1024, 16384]
ERR_TOKENS = 1024
LR = 1e-3
PEAK_FLOPS = float(os.environ.get("PEAK_FLOPS", 197e12))   # v5e bf16
PEAK_BW = float(os.environ.get("PEAK_BW", 819e9))          # v5e HBM


def flops(n, workload):
    f = 2 * n * D * F * 2               # two matmuls
    return f if workload == "fwd" else 3 * f   # bwd = 2x fwd (dX and dW per matmul)


def min_bytes(n, workload):
    """Lower bound on HBM traffic (bf16): weights once, activations once, perfect fusion.
    fwd: read x, W1, W2, write y. train adds: read W1, W2 again for backward,
    keep h = gelu(.) (n x F) for backward (write + read), write the updated weights."""
    w = 2 * D * F * 2
    x = n * D * 2
    if workload == "fwd":
        return w + 2 * x
    return 3 * w + 2 * x + 2 * n * F * 2


PIPELINE_K = int(os.environ.get("PIPELINE_K", 20))


def time_calls(fn, sync, warmup=3, iters=20, k=PIPELINE_K, before_pipe=None, keep=None):
    """Per-call latency (sync after each call: ms, p10, p90, host_ms = time until the call returns)
    and throughput (k calls back to back, one sync: ms_pipe)."""
    for _ in range(warmup):
        fn()
        sync()
    tot, host = [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        sync()
        t2 = time.perf_counter()
        tot.append((t2 - t0) * 1e3)
        host.append((t1 - t0) * 1e3)
    q = statistics.quantiles(tot, n=10)
    # Peak memory is read here, after one-call-at-a-time runs: the queued calls below keep up to
    # k outputs in flight, which would inflate it.
    peak = before_pipe() if before_pipe else None
    pipe = []
    for _ in range(3):
        held = []   # keep every queued result: DeferAndFuse skips work whose result is dropped
        t0 = time.perf_counter()
        for _ in range(k):
            fn()
            if keep is not None:
                held.append(keep())
        sync()
        pipe.append((time.perf_counter() - t0) * 1e3 / k)
        del held
    return {"ms": statistics.median(tot), "p10": q[0], "p90": q[-1], "host_ms": statistics.median(host),
            "ms_pipe": statistics.median(pipe), "peak_mem_bytes": peak}


def derive(r, n, workload):
    r["tflops_pipe"] = flops(n, workload) / (r["ms_pipe"] * 1e-3) / 1e12
    s = r["ms"] * 1e-3
    fl, by = flops(n, workload), min_bytes(n, workload)
    r.update(tflops=fl / s / 1e12, pct_peak_flops=100 * fl / s / PEAK_FLOPS,
             min_gbps=by / s / 1e9, pct_peak_bw=100 * by / s / PEAK_BW,
             intensity=fl / by, ridge=PEAK_FLOPS / PEAK_BW,
             roofline_ms=max(fl / PEAK_FLOPS, by / PEAK_BW) * 1e3)
    r["pct_of_roofline"] = 100 * r["roofline_ms"] / r["ms"]
    return r


def save(name, data):
    from common import meta
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name + ".json")
    json.dump(dict(data, _meta=meta()), open(path, "w"), indent=1)
    print("saved", path, flush=True)


def tag():
    """File-name suffix for one process's configs (the driver runs one config per process)."""
    return "_".join(os.environ.get(k, "all").replace(",", "+") for k in ("MLP_WLS", "MLP_TOKENS"))


def trace_summary(trace_dir, steps):
    try:
        from trace_stats import find_trace, stats
        f = find_trace(trace_dir)
        return stats(f, steps) if f else {"error": "no trace file"}
    except Exception as e:
        return {"error": repr(e)[:300]}


def init_np(n, seed=0):
    """float32 numpy inputs; each framework casts them to bf16 (round to nearest even)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    return {"x": rng.standard_normal((n, D)).astype(np.float32),
            "w1": (rng.standard_normal((D, F)) * 0.02).astype(np.float32),
            "w2": (rng.standard_normal((F, D)) * 0.02).astype(np.float32),
            "g": np.ones(D, np.float32)}


def reference_fwd(x, w1, w2, g):
    """float64 forward from the (bf16-rounded) inputs, tanh GELU like both implementations."""
    import numpy as np
    x, w1, w2, g = (a.astype(np.float64) for a in (x, w1, w2, g))
    h = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * g
    u = h @ w1
    u = 0.5 * u * (1 + np.tanh(np.sqrt(2 / np.pi) * (u + 0.044715 * u ** 3)))
    return x + u @ w2


def rel_err(y, ref):
    import numpy as np
    return float(np.abs(y.astype(np.float64) - ref).max() / np.abs(ref).max())
