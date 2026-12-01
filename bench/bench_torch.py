"""TorchTPU side. Usage: MODE=strict|fuse|compile python bench_torch.py EXP [EXP ...]

The eager mode is read once at import, so each mode runs in its own process:
  strict  : default strict eager (one op at a time, -O1)
  fuse    : TORCH_TPU_DEFER_AND_FUSE=1 (defer ops until a sync, -O2)
  compile : torch.compile(backend="tpu") on top of strict eager
Model math matches bench_jax.py: tanh GELU, RMSNorm computed in fp32 and cast back.
Timing (ms / ms_pipe) and profiles (a sync after each step) are the same as on the JAX side.
"""
import os
import sys
import time

MODE = os.environ.get("MODE", "strict")
if MODE == "fuse":
    os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"

from common import cold_compile_cache  # noqa: E402  (before torch is imported)
cold_compile_cache()
import numpy as np
import torch
import torch.nn.functional as F

from common import (BLOCK, CHAIN_SHAPES, CHAIN_STEPS, D_MODEL, MATMUL_SIZES, OUT,
                    RECOMPILE_LENGTHS, first_call, save, timeit, timeit_pipelined)
import trace_stats

if os.environ.get("RECOMPILE_LIMIT"):
    torch._dynamo.config.recompile_limit = int(os.environ["RECOMPILE_LIMIT"])
ATTN = os.environ.get("ATTN", "sdpa")   # block attention: sdpa (F.scaled_dot_product_attention) | manual

DEV = torch.device("tpu")
torch.manual_seed(0)


def sync():
    torch.accelerator.synchronize()


def profile(run, trace_dir, n=5):
    """n calls of run() under torch.profiler (CPU + TPU activities), a sync after each.
    Returns trace_stats for the device timeline, or {"error": ...}."""
    try:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if hasattr(torch.profiler.ProfilerActivity, "TPU"):
            acts.append(torch.profiler.ProfilerActivity.TPU)
        with torch.profiler.profile(activities=acts,
                                    on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir)) as prof:
            for _ in range(n):
                run()
                sync()
                prof.step()
    except Exception as e:
        return {"error": f"profiler failed: {e!r}"[:300]}
    f = trace_stats.find_trace(trace_dir)
    return trace_stats.stats(f, n) if f else {"error": "no trace file"}


def set_excess_precision():
    """ALLOW_EXCESS_PRECISION=1|0 sets torch.tpu.allow_excess_precision (TorchTPU default: False,
    while XLA/JAX default to True). Returns the effective value."""
    import torch_tpu  # noqa: F401
    v = os.environ.get("ALLOW_EXCESS_PRECISION")
    if v is not None:
        torch.tpu.allow_excess_precision = v == "1"
    try:
        return bool(torch.tpu.allow_excess_precision)
    except Exception as e:
        return repr(e)[:100]


def maybe_compile(fn):
    if MODE == "compile" and os.environ.get("COMPILED_AUTOGRAD") == "1":
        torch._dynamo.config.compiled_autograd = True   # trace loss.backward() into the graph too
    return torch.compile(fn, backend="tpu") if MODE == "compile" else fn


def rms(x, g, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * g


# ---------------------------------------------------------------- E1 chain
def chain_const(x):
    for _ in range(CHAIN_STEPS):
        x = x * 1.0001 + 0.0001
    return x


def chain_tensor(x, a, b):
    for _ in range(CHAIN_STEPS):
        x = x * a + b
    return x


def exp_chain():
    res = {}
    a = torch.tensor(1.0001, dtype=torch.bfloat16, device=DEV)
    b = torch.tensor(0.0001, dtype=torch.bfloat16, device=DEV)
    for variant in ["tensor", "const"]:
        args = (a, b) if variant == "tensor" else ()
        for name, shape in CHAIN_SHAPES.items():
            # a fresh compile per shape, like JAX's per-shape jit (no recompile from the small shape)
            if MODE == "compile":
                torch._dynamo.reset()
            f = maybe_compile(chain_tensor if variant == "tensor" else chain_const)
            x = torch.ones(shape, dtype=torch.bfloat16, device=DEV)
            out = [x]
            def run():
                out[0] = f(x, *args)
            r = {"first_ms": first_call(run, sync), "ms": timeit(run, sync), "ms_pipe": timeit_pipelined(run, sync, keep=lambda: out[0])}
            if name == "large":
                r["trace"] = profile(run, os.path.join(OUT, f"trace_torch_{MODE}_chain_{variant}"), 3)
            res[f"{variant}/{name}"] = r
    save(f"torch_{MODE}_chain", res)


# ---------------------------------------------------------------- E2 matmul
def exp_matmul():
    res = {}
    for n in MATMUL_SIZES:
        # a fresh compile per size: one compiled function over 10 shapes hits Dynamo's
        # recompile_limit (8) and runs the last sizes in eager mode
        if MODE == "compile":
            torch._dynamo.reset()
        f = maybe_compile(lambda a, b: a @ b)
        a = torch.randn(n, n, dtype=torch.bfloat16, device=DEV)
        b = torch.randn(n, n, dtype=torch.bfloat16, device=DEV)
        out = [None]
        def run():
            out[0] = f(a, b)
        ms = timeit(run, sync, iters=30)
        mp = timeit_pipelined(run, sync, keep=lambda: out[0])
        res[n] = {"ms": ms, "ms_pipe": mp, "tflops": 2 * n**3 / (ms * 1e-3) / 1e12,
                  "tflops_pipe": 2 * n**3 / (mp * 1e-3) / 1e12}
    save(f"torch_{MODE}_matmul", res)


# ---------------------------------------------------------------- E3 precision
def exp_precision():
    n = 4096
    rng = np.random.default_rng(0)
    a64, b64 = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    ref = a64 @ b64
    a = torch.tensor(a64, dtype=torch.float32).to(DEV)
    b = torch.tensor(b64, dtype=torch.float32).to(DEV)
    res = {}
    # PRECISIONS=highest runs one setting per process: under torch.compile a later
    # set_float32_matmul_precision() change may not reach an already compiled matmul.
    for prec in os.environ.get("PRECISIONS", "medium,high,highest").split(","):
        torch.set_float32_matmul_precision(prec)
        f = maybe_compile(lambda a, b: a @ b)
        out = [None]
        def run():
            out[0] = f(a, b)
        ms = timeit(run, sync)
        err = float(np.abs(out[0].cpu().double().numpy() - ref).max() / np.abs(ref).max())
        res[prec] = {"ms": ms, "ms_pipe": timeit_pipelined(run, sync, keep=lambda: out[0]), "rel_max_err": err}
        if MODE == "compile":
            torch._dynamo.reset()   # precision is read at trace time
    torch.set_float32_matmul_precision("medium")
    save(f"torch_{MODE}_precision" + ("_" + os.environ["PRECISIONS"] if os.environ.get("PRECISIONS") else ""), res)


# ---------------------------------------------------------------- E4 fusion (MLP forward)
# WEIGHT_LAYOUT=in_out stores the MLP weights as (in, out) and computes x @ W, like the JAX side;
# the default is nn.Linear's (out, in) with x @ W.T.
WEIGHT_LAYOUT = os.environ.get("WEIGHT_LAYOUT", "out_in")
# ACT=relu swaps the MLP's GELU for ReLU (run_layout.sh: does the layout cost depend on the
# elementwise work XLA fuses into the second matmul?)
ACT = os.environ.get("ACT", "gelu")


def act(h):
    return torch.relu(h) if ACT == "relu" else F.gelu(h, approximate="tanh")


class MLP(torch.nn.Module):
    def __init__(self, d=D_MODEL, f=4 * D_MODEL):
        super().__init__()
        self.g = torch.nn.Parameter(torch.ones(d))
        self.fc1 = torch.nn.Linear(d, f)
        self.fc2 = torch.nn.Linear(f, d)
        if WEIGHT_LAYOUT == "in_out":
            self.w1 = torch.nn.Parameter(self.fc1.weight.detach().t().contiguous())
            self.w2 = torch.nn.Parameter(self.fc2.weight.detach().t().contiguous())

    def forward(self, x):
        if WEIGHT_LAYOUT == "in_out":
            h = act(rms(x, self.g) @ self.w1 + self.fc1.bias)
            return x + h @ self.w2 + self.fc2.bias
        return x + self.fc2(act(self.fc1(rms(x, self.g))))


def exp_fusion():
    m = MLP().to(DEV, torch.bfloat16)
    f = maybe_compile(m)
    x = torch.ones(2048, D_MODEL, dtype=torch.bfloat16, device=DEV)
    out = [None]
    def run():
        with torch.no_grad():
            out[0] = f(x)
    save(f"torch_{MODE}_fusion", {"first_ms": first_call(run, sync), "ms": timeit(run, sync),
                                  "ms_pipe": timeit_pipelined(run, sync, keep=lambda: out[0]),
                                  "trace": profile(run, os.path.join(OUT, f"trace_torch_{MODE}_fusion"))})


# ---------------------------------------------------------------- E5 recompile
def exp_recompile():
    m = MLP().to(DEV, torch.bfloat16)
    f = maybe_compile(m)
    xs = [torch.ones(L, D_MODEL, dtype=torch.bfloat16, device=DEV) for L in RECOMPILE_LENGTHS]
    sync()
    passes = []
    for _ in range(2):
        t = time.perf_counter()
        with torch.no_grad():
            for x in xs:
                y = f(x)   # keep the output: DeferAndFuse skips work whose result is never used
                sync()
                del y
        passes.append((time.perf_counter() - t) * 1e3)
    save(f"torch_{MODE}_recompile", {"shapes": len(xs), "first_pass_ms": passes[0], "second_pass_ms": passes[1],
                                     "recompile_limit": torch._dynamo.config.recompile_limit})


# ---------------------------------------------------------------- E6 block train step
class Block(torch.nn.Module):
    def __init__(self, d=BLOCK["d"], h=BLOCK["heads"], f=BLOCK["ffn"]):
        super().__init__()
        self.h = h
        self.g1, self.g2 = torch.nn.Parameter(torch.ones(d)), torch.nn.Parameter(torch.ones(d))
        self.wqkv = torch.nn.Linear(d, 3 * d, bias=False)
        self.wo = torch.nn.Linear(d, d, bias=False)
        self.w1 = torch.nn.Linear(d, f, bias=False)
        self.w2 = torch.nn.Linear(f, d, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.wqkv(rms(x, self.g1)).chunk(3, -1)
        q, k, v = (t.reshape(B, S, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        if ATTN == "manual":
            s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
            s = s.masked_fill(~torch.ones(S, S, dtype=torch.bool, device=s.device).tril(), float("-inf"))
            a = s.softmax(-1) @ v
        elif ATTN == "splash":
            a = torch.tpu.ops.splash_sdpa(q, k, v, is_causal=True, scale=q.shape[-1] ** -0.5)
            # splash's real output strides differ from what it reports to Dynamo, so a reshape after a
            # transpose fails under torch.compile; make the transposed tensor contiguous first
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2)
        x = x + self.wo((a.contiguous() if ATTN == "splash" else a).reshape(B, S, D))
        return x + self.w2(F.gelu(self.w1(rms(x, self.g2)), approximate="tanh"))


def exp_block():
    m = Block().to(DEV, torch.bfloat16)
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    x = torch.randn(BLOCK["batch"], BLOCK["seq"], BLOCK["d"], dtype=torch.bfloat16, device=DEV)

    def step():
        opt.zero_grad(set_to_none=True)
        loss = m(x).float().pow(2).mean()
        loss.backward()
        opt.step()
        return loss
    step_fn = maybe_compile(step)
    out = [None]
    def run():
        out[0] = step_fn()
    first = first_call(run, sync)
    ms = timeit(run, sync, iters=20)
    mp = timeit_pipelined(run, sync, keep=lambda: out[0])
    st = profile(run, os.path.join(OUT, f"trace_torch_{MODE}_block{'_' + ATTN + 'attn' if ATTN != 'sdpa' else ''}"))
    save(f"torch_{MODE}_block{'_' + ATTN + 'attn' if ATTN != 'sdpa' else ''}",
         {"first_ms": first, "step_ms": ms, "step_ms_pipe": mp, "attn": ATTN, "trace": st})


# ---------------------------------------------------------------- E7 host read every step
def exp_sync():
    x = torch.ones(4096, 4096, dtype=torch.bfloat16, device=DEV)
    a = torch.tensor(1.0001, dtype=torch.bfloat16, device=DEV)
    b = torch.tensor(0.0001, dtype=torch.bfloat16, device=DEV)
    f = maybe_compile(chain_tensor)
    out = [x]
    def no_read():
        for _ in range(10):
            out[0] = f(out[0], a, b)
    def read():
        for _ in range(10):
            out[0] = f(out[0], a, b)
            out[0][0, 0].item()
    save(f"torch_{MODE}_sync", {"10_steps_no_read_ms": timeit(no_read, sync, iters=10),
                                "10_steps_read_each_ms": timeit(read, sync, iters=10)})


# ---------------------------------------------------------------- XLA dump of the MLP forward
def exp_dump():
    """MLP forward with TORCH_TPU_INTERNAL_XLA_OPTIONS="xla_dump_to=DIR" set by the caller
    (that env var takes exactly one flag: the rest of the string becomes part of the path)."""
    m = MLP().to(DEV, torch.bfloat16)
    f = maybe_compile(m)
    x = torch.ones(2048, D_MODEL, dtype=torch.bfloat16, device=DEV)
    with torch.no_grad():
        for _ in range(2):
            f(x).cpu()
    d = os.environ.get("TORCH_TPU_INTERNAL_XLA_OPTIONS", "").partition("xla_dump_to=")[2]
    names = sorted(n for n in os.listdir(d) if n.endswith("after_optimizations.txt")) if d and os.path.isdir(d) else []
    save(f"torch_{MODE}_dump", {"dir": d, "modules_after_opt": len(names), "modules": names})


EXPS = {"chain": exp_chain, "matmul": exp_matmul, "precision": exp_precision, "fusion": exp_fusion,
        "recompile": exp_recompile, "block": exp_block, "sync": exp_sync, "dump": exp_dump}

if __name__ == "__main__":
    import torch_tpu  # noqa: F401
    print("torch", torch.__version__, "torch_tpu", getattr(torch_tpu, "__version__", "?"), "mode", MODE,
          "allow_excess_precision", set_excess_precision(), flush=True)
    if len(sys.argv) < 2 or any(n not in EXPS and n != "all" for n in sys.argv[1:]):
        sys.exit(f"usage: MODE=strict|fuse|compile python bench_torch.py all | {' '.join(EXPS)}")
    names = [n for n in EXPS if n != "dump"] if sys.argv[1] == "all" else sys.argv[1:]
    for n in names:
        print("==", n, flush=True)
        try:
            EXPS[n]()
        except Exception as e:
            import traceback; traceback.print_exc()
            # never under the result's own name: a failed variant must not overwrite a good run
            tag = f"_{ATTN}attn" if n == "block" and ATTN != "sdpa" else ""
            save(f"torch_{MODE}_{n}{tag}_error", {"error": repr(e)[:500]})
