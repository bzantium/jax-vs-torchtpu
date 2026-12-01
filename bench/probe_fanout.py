"""Why DeferAndFuse splits a train step: isolate fan-out of a deferred intermediate.
Usage: python probe_fanout.py   (env TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 to turn off the
repeated-op heuristic; results go to OUT/probe_fanout_detect<...>.json)

Cases on a small MLP (x @ w1 -> gelu -> @ w2, bf16, N=4096, d=1024), fuse mode, modules per call
counted from a torch.profiler trace:
  a  forward under no_grad                b  forward with grad (no backward)
  c  no_grad, intermediates kept alive    d  forward + backward (autograd)
  e  saved-tensor hooks around forward    h  hand-written gradients on the main thread, no autograd
  k  h feeds two elementwise consumers    l  h feeds gelu and a matmul
  m  two independent outputs              n  an already-materialized input used twice
  o  a matmul output feeding two matmuls
  p  h feeds two ops that rejoin into one result      r  h kept as a result and feeding another
  t  two reductions of h added into one result
It also records which thread the backward ops run on."""
import collections
import json
import os
import threading

os.environ["MODE"] = "fuse"
os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from bench_torch import DEV, profile, sync
from common import OUT, timeit
from probe_fuse import module_sequence

N, D = 4096, 1024
DETECT = os.environ.get("TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS", "default")


def main():
    import torch_tpu  # noqa: F401
    x = torch.randn(N, D, dtype=torch.bfloat16, device=DEV)
    w1 = torch.randn(D, 4 * D, dtype=torch.bfloat16, device=DEV).mul_(0.02).requires_grad_()
    w2 = torch.randn(4 * D, D, dtype=torch.bfloat16, device=DEV).mul_(0.02).requires_grad_()
    w1n, w2n = w1.detach(), w2.detach()
    keep = []

    def f():
        h = x @ w1; a = F.gelu(h); y = a @ w2
        return (y.float() ** 2).mean(), (h, a, y)

    def a_nograd():
        with torch.no_grad(): keep[:] = [f()[0]]
    def b_grad_fwd_only():
        keep[:] = [f()[0]]
    def c_nograd_keep_intermediates():
        with torch.no_grad():
            l, inter = f(); keep[:] = [l, *inter]
    def d_fwd_bwd():
        w1.grad = w2.grad = None
        l, _ = f(); l.backward(); keep[:] = [l, w1.grad, w2.grad]
    def e_saved_hooks():
        with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
            keep[:] = [f()[0]]
    def h_manual_grad_main_thread():
        with torch.no_grad():
            h = x @ w1n; a = F.gelu(h); y = a @ w2n
            l = (y.float() ** 2).mean()
            gy = ((2.0 / y.numel()) * y.float()).to(y.dtype)
            gw2 = a.t() @ gy
            ga = gy @ w2n.t()
            hf = h.float()
            gh = (ga.float() * (0.5 * (1 + torch.erf(hf * 0.7071067811865476))
                                + hf * torch.exp(-0.5 * hf * hf) * 0.3989422804014327)).to(h.dtype)
            keep[:] = [l, x.t() @ gh, gw2]
    def k_fanout_elementwise():
        with torch.no_grad():
            h = x @ w1n; keep[:] = [F.gelu(h).sum(), (h * 2).sum()]
    def l_fanout_matmul():
        with torch.no_grad():
            h = x @ w1n; a = F.gelu(h); keep[:] = [(a @ w2n).sum(), (h.t() @ x).sum()]
    def m_two_outputs_no_fanout():
        with torch.no_grad():
            keep[:] = [F.gelu(x @ w1n).sum(), (x * 3).sum()]
    def n_input_used_twice():
        with torch.no_grad():
            keep[:] = [(x @ w1n).sum(), (x @ w1n * 2).sum()]
    def o_matmul_out_reused():
        with torch.no_grad():
            h = x @ w1n; keep[:] = [(h @ w2n).sum(), (h.t() @ x).sum()]

    def p_diamond_one_output():      # h feeds two ops that rejoin into one result
        with torch.no_grad():
            h = x @ w1n; keep[:] = [(F.gelu(h) + h * 2).sum()]
    def r_kept_and_consumed():       # h is itself a kept result and also feeds another result
        with torch.no_grad():
            h = x @ w1n; keep[:] = [h, F.gelu(h).sum()]
    def t_two_branches_summed():     # two reductions of h added into one scalar result
        with torch.no_grad():
            h = x @ w1n; keep[:] = [F.gelu(h).sum() + (h * 2).sum()]

    res = {}
    for fn in [p_diamond_one_output, r_kept_and_consumed, t_two_branches_summed, a_nograd, b_grad_fwd_only, c_nograd_keep_intermediates, d_fwd_bwd, e_saved_hooks,
               h_manual_grad_main_thread, k_fanout_elementwise, l_fanout_matmul, m_two_outputs_no_fanout,
               n_input_used_twice, o_matmul_out_reused]:
        ms = timeit(fn, sync, warmup=3, iters=5)
        d = os.path.join(OUT, f"trace_fanout_{fn.__name__}_detect{DETECT}")
        try:
            profile(fn, d, n=3)
            seq = module_sequence(d, 3)
        except Exception as e:  # noqa: BLE001  (no trace written: record and go on)
            res[fn.__name__] = {"ms": ms, "error": repr(e)[:300]}
            print(f"{fn.__name__:30} {ms:6.2f}ms profile failed: {e!r}", flush=True)
            continue
        res[fn.__name__] = {"ms": ms, "modules": len(seq), "device_ms": sum(s["ms"] for s in seq),
                            "sequence": [s["module"].replace("tt_jit_", "") for s in seq]}
        print(f"{fn.__name__:30} {ms:6.2f}ms modules={len(seq)}: " + " | ".join(res[fn.__name__]["sequence"]), flush=True)

    class ThreadLog(TorchDispatchMode):
        def __init__(s):
            super().__init__(); s.t = []
        def __torch_dispatch__(s, func, types, args=(), kwargs=None):
            s.t.append((threading.get_ident(), func.overloadpacket.__name__))
            return func(*args, **(kwargs or {}))
    main_tid = threading.get_ident()
    w1.grad = w2.grad = None
    tl = ThreadLog()
    with tl:
        l, _ = f(); l.backward()
    sync()
    res["_backward_threads"] = {"ops_by_thread": dict(collections.Counter("main" if t == main_tid else "other" for t, _ in tl.t)),
                                "ops_on_other_thread": [n for t, n in tl.t if t != main_tid]}
    os.makedirs(OUT, exist_ok=True)
    from common import meta
    json.dump(dict(res, _meta=meta()), open(os.path.join(OUT, f"probe_fanout_detect{DETECT}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
