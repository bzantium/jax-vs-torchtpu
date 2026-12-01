"""TorchTPU side. Usage: MODE=strict|fuse|compile python bench_torch.py EXP

The eager mode is read once at import, so each mode runs in its own process:
  strict  : default strict eager (one op at a time, -O1)
  fuse    : TORCH_TPU_DEFER_AND_FUSE=1 (defer ops until a sync, -O2)
  compile : torch.compile(backend="tpu") on top of strict eager
"""
import os
import sys
import time

MODE = os.environ.get("MODE", "strict")
if MODE == "fuse":
    os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F

from common import (BLOCK, CHAIN_SHAPES, CHAIN_STEPS, D_MODEL, MATMUL_SIZES,
                    RECOMPILE_LENGTHS, first_call, save, timeit)

DEV = torch.device("tpu")
torch.manual_seed(0)


def sync():
    torch.accelerator.synchronize()


def maybe_compile(fn):
    return torch.compile(fn, backend="tpu") if MODE == "compile" else fn


def chain(x):
    for _ in range(CHAIN_STEPS):
        x = x * 1.0001 + 0.0001
    return x


def exp_chain():
    f = maybe_compile(chain)
    res = {}
    for name, shape in CHAIN_SHAPES.items():
        x = torch.ones(shape, dtype=torch.bfloat16, device=DEV)
        out = [x]
        def run():
            out[0] = f(x)
        res[name] = {"first_ms": first_call(run, sync), "ms": timeit(run, sync)}
    save(f"torch_{MODE}_chain", res)


def exp_matmul():
    f = maybe_compile(lambda a, b: a @ b)
    res = {}
    for n in MATMUL_SIZES:
        a = torch.randn(n, n, dtype=torch.bfloat16, device=DEV)
        b = torch.randn(n, n, dtype=torch.bfloat16, device=DEV)
        out = [None]
        def run():
            out[0] = f(a, b)
        ms = timeit(run, sync, iters=30)
        res[n] = {"ms": ms, "tflops": 2 * n**3 / (ms * 1e-3) / 1e12}
    save(f"torch_{MODE}_matmul", res)


def exp_precision():
    n = 4096
    rng = np.random.default_rng(0)
    a64, b64 = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    ref = a64 @ b64
    a = torch.tensor(a64, dtype=torch.float32).to(DEV)
    b = torch.tensor(b64, dtype=torch.float32).to(DEV)
    res = {}
    for prec in ["medium", "high", "highest"]:
        torch.set_float32_matmul_precision(prec)
        out = [None]
        def run():
            out[0] = a @ b
        ms = timeit(run, sync)
        err = float(np.abs(out[0].cpu().double().numpy() - ref).max() / np.abs(ref).max())
        res[prec] = {"ms": ms, "rel_max_err": err}
    torch.set_float32_matmul_precision("medium")
    save(f"torch_{MODE}_precision", res)


class MLP(torch.nn.Module):
    def __init__(self, d=D_MODEL, f=4 * D_MODEL):
        super().__init__()
        self.g = torch.nn.Parameter(torch.ones(d))
        self.fc1 = torch.nn.Linear(d, f)
        self.fc2 = torch.nn.Linear(f, d)

    def forward(self, x):
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.g
        return x + self.fc2(F.gelu(self.fc1(h)))


def exp_fusion():
    m = MLP().to(DEV, torch.bfloat16)
    f = maybe_compile(m)
    x = torch.ones(2048, D_MODEL, dtype=torch.bfloat16, device=DEV)
    out = [None]
    def run():
        with torch.no_grad():
            out[0] = f(x)
    save(f"torch_{MODE}_fusion", {"first_ms": first_call(run, sync), "ms": timeit(run, sync)})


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
                y = f(x)
                sync()
        passes.append((time.perf_counter() - t) * 1e3)
    save(f"torch_{MODE}_recompile", {"shapes": len(xs), "first_pass_ms": passes[0], "second_pass_ms": passes[1]})


class Block(torch.nn.Module):
    def __init__(self, d=BLOCK["d"], h=BLOCK["heads"], f=BLOCK["ffn"]):
        super().__init__()
        self.h = h
        self.n1, self.n2 = torch.nn.RMSNorm(d, eps=1e-6), torch.nn.RMSNorm(d, eps=1e-6)
        self.wqkv = torch.nn.Linear(d, 3 * d, bias=False)
        self.wo = torch.nn.Linear(d, d, bias=False)
        self.w1 = torch.nn.Linear(d, f, bias=False)
        self.w2 = torch.nn.Linear(f, d, bias=False)

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.wqkv(self.n1(x)).chunk(3, -1)
        q, k, v = (t.view(B, S, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, S, D)
        x = x + self.wo(a)
        return x + self.w2(F.gelu(self.w1(self.n2(x))))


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
    trace_dir = f"results/trace_torch_{MODE}_block"
    trace_ok = True
    try:
        from torch_tpu.profiler import TpuProfilerConfig  # noqa: F401  (name per the TorchTPU docs)
        cfg = dict(experimental_config=TpuProfilerConfig())
    except Exception:
        cfg = {}
    try:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if hasattr(torch.profiler.ProfilerActivity, "TPU"):
            acts.append(torch.profiler.ProfilerActivity.TPU)
        with torch.profiler.profile(activities=acts, on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir), **cfg) as prof:
            for _ in range(5):
                run()
                sync()
                prof.step()
    except Exception as e:
        trace_ok = f"profiler failed: {e!r}"[:300]
    save(f"torch_{MODE}_block", {"first_ms": first, "step_ms": ms, "trace": trace_dir, "trace_ok": trace_ok})


def exp_sync():
    x = torch.ones(4096, 4096, dtype=torch.bfloat16, device=DEV)
    f = maybe_compile(chain)
    out = [x]
    def no_read():
        for _ in range(10):
            out[0] = f(out[0])
    def read():
        for _ in range(10):
            out[0] = f(out[0])
            out[0][0, 0].item()
    save(f"torch_{MODE}_sync", {"10_steps_no_read_ms": timeit(no_read, sync, iters=10),
                                "10_steps_read_each_ms": timeit(read, sync, iters=10)})


EXPS = {"chain": exp_chain, "matmul": exp_matmul, "precision": exp_precision, "fusion": exp_fusion,
        "recompile": exp_recompile, "block": exp_block, "sync": exp_sync}

if __name__ == "__main__":
    import torch_tpu  # noqa: F401
    print("torch", torch.__version__, "torch_tpu", getattr(torch_tpu, "__version__", "?"), "mode", MODE)
    names = list(EXPS) if sys.argv[1] == "all" else sys.argv[1:]
    for n in names:
        print("==", n)
        try:
            EXPS[n]()
        except Exception as e:
            import traceback; traceback.print_exc()
            save(f"torch_{MODE}_{n}", {"error": repr(e)[:500]})
