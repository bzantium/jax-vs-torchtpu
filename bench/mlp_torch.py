"""MLP deep dive, TorchTPU side. Usage: MODE=strict|fuse|compile|trainer python mlp_torch.py
(trainer: SingleTraceTrainer, train workload only)"""
import os
import time

MODE = os.environ.get("MODE", "strict")
if MODE == "fuse":
    os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"

from common import cold_compile_cache  # noqa: E402  (before torch is imported)
cold_compile_cache()
import numpy as np
import torch
import torch.nn.functional as F

from mlp_common import (ERR_TOKENS, LR, OUT, PROFILE_TOKENS, TOKENS, derive, init_np, reference_fwd,
                        rel_err, save, tag, time_calls, trace_summary)

DEV = torch.device("tpu")


def sync():
    torch.accelerator.synchronize()


class MLP(torch.nn.Module):
    def __init__(self, a):
        super().__init__()
        bf = lambda k: torch.nn.Parameter(torch.from_numpy(a[k]).to(torch.bfloat16))
        self.w1, self.w2, self.g = bf("w1"), bf("w2"), bf("g")

    def forward(self, x):
        xf = x.float()
        h = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * self.g
        a = h @ self.w1
        return x + (torch.relu(a) if os.environ.get("ACT") == "relu" else F.gelu(a, approximate="tanh")) @ self.w2


def loss_of(model, x):
    return model(x).float().pow(2).mean()


def profile(run, trace_dir, n=5):
    """n profiled calls; returns True, or the error (so a failed profile keeps the timings)."""
    try:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if hasattr(torch.profiler.ProfilerActivity, "TPU"):
            acts.append(torch.profiler.ProfilerActivity.TPU)
        with torch.profiler.profile(activities=acts, on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir)) as prof:
            for _ in range(n):
                run()
                sync()
                prof.step()
        return True
    except Exception as e:  # noqa: BLE001
        return repr(e)[:300]


def peak_mem():
    try:
        return int(torch.accelerator.max_memory_allocated())
    except Exception:
        return None


def reset_mem():
    try:
        torch.accelerator.reset_peak_memory_stats()
    except Exception:
        pass


def build(wl, a, x):
    model = MLP(a).to(DEV)
    out = [None]
    if wl == "fwd":
        f = torch.compile(model, backend="tpu") if MODE == "compile" else model
        def run():
            with torch.no_grad():
                out[0] = f(x)
        return run, out
    if MODE == "trainer":
        from torch_tpu._internal.optimizers.sgd import ReferenceSgd
        tr = torch.tpu.optimizers.SingleTraceTrainer(
            # torch.tpu.optimizers.Sgd lowers to aten._fused_sgd_, which aot_autograd rejects
            # ("expected to have an entirely functional graph"); ReferenceSgd is plain tensor ops.
            model, ReferenceSgd(lr=LR),
            compile_fn=lambda gm: torch.compile(gm, backend="tpu", fullgraph=True),
            compute_loss_fn=lambda m, args, kwargs: loss_of(m, *args))
        step = tr.make_compiled_train_step(example_inputs=x)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=LR)
        def eager_step(x):
            opt.zero_grad(set_to_none=True)
            loss = loss_of(model, x)
            loss.backward()
            opt.step()
            return loss.detach()
        step = torch.compile(eager_step, backend="tpu") if MODE == "compile" else eager_step
    def run():
        out[0] = step(x)
    return run, out


def main():
    from bench_torch import set_excess_precision
    import torch_tpu  # noqa: F401
    print("allow_excess_precision", set_excess_precision(), flush=True)
    print("torch", torch.__version__, "mode", MODE, flush=True)
    res = {}
    wls = os.environ.get("MLP_WLS", "fwd,train").split(",")
    for wl in [w for w in wls if not (MODE == "trainer" and w == "fwd")]:
        for n in TOKENS:
            try:
                a = init_np(n)
                x = torch.from_numpy(a["x"]).to(torch.bfloat16).to(DEV)
                reset_mem()
                t = time.perf_counter()
                run, out = build(wl, a, x)
                run(); sync()
                first = (time.perf_counter() - t) * 1e3
                r = time_calls(run, sync, iters=20, before_pipe=peak_mem, keep=lambda: out[0])
                r["first_ms"] = first
                derive(r, n, wl)
                if n in PROFILE_TOKENS:
                    d = os.path.join(OUT, f"trace_torch_{MODE}_{wl}_{n}")
                    ok = profile(run, d)
                    r["trace"] = d
                    r["trace_stats"] = trace_summary(d, 5) if ok is True else {"error": ok}
                if wl == "fwd" and n == ERR_TOKENS:
                    bf = lambda k: torch.from_numpy(a[k]).to(torch.bfloat16).float().numpy()
                    ref = reference_fwd(bf("x"), bf("w1"), bf("w2"), bf("g"))
                    r["rel_err_vs_f64"] = rel_err(out[0].float().cpu().numpy(), ref)
            except Exception as e:
                import traceback; traceback.print_exc()
                r = {"error": repr(e)[:400]}
            res[f"{MODE}/{wl}/{n}"] = r
            print(MODE, wl, n, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    save(f"mlp_torch_{MODE}_{tag()}", res)


if __name__ == "__main__":
    main()
