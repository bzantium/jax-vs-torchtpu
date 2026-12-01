"""DeferAndFuse graph-split probes (run from the repo root on the TPU host: python probes/probeN.py).
probe2: no_grad / grad fwd / kept intermediates / fwd+bwd. probe3: backward thread + hand-written grads.
probe4: fan-out of a deferred intermediate. Module counts come from a torch.profiler trace."""

import os, sys, json
os.environ["MODE"]="fuse"; os.environ["TORCH_TPU_DEFER_AND_FUSE"]="1"
import torch, torch.nn.functional as F, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench_torch import DEV, profile, sync
from probe_fuse import module_sequence
from common import timeit
import torch_tpu
N, D = 4096, 1024
x = torch.randn(N, D, dtype=torch.bfloat16, device=DEV)
w1 = torch.randn(D, 4*D, dtype=torch.bfloat16, device=DEV).mul_(0.02).requires_grad_()
w2 = torch.randn(4*D, D, dtype=torch.bfloat16, device=DEV).mul_(0.02).requires_grad_()
keep = []
def f():
    h = x @ w1; a = F.gelu(h); y = a @ w2
    return (y.float() ** 2).mean(), (h, a, y)
cases = {}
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
def e_saved_hooks_detach():   # forward with grad, saved tensors packed as-is through a hook
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        keep[:] = [f()[0]]
def g_fwd_bwd_retain():   # backward with explicit grad of an fp32 scalar
    w1.grad = w2.grad = None
    l, _ = f(); torch.autograd.backward(l); keep[:] = [w1.grad, w2.grad]

w1n, w2n = w1.detach(), w2.detach()
def k_fanout_elementwise():      # h feeds two consumers, both elementwise
    with torch.no_grad():
        h = x @ w1n; keep[:] = [F.gelu(h).sum(), (h * 2).sum()]
def l_fanout_matmul():           # h feeds gelu and a matmul (like a backward needs it)
    with torch.no_grad():
        h = x @ w1n; a = F.gelu(h); keep[:] = [(a @ w2n).sum(), (h.t() @ x).sum()]
def m_two_outputs_no_fanout():   # two independent chains, two outputs
    with torch.no_grad():
        keep[:] = [F.gelu(x @ w1n).sum(), (x * 3).sum()]
def n_x_reused_twice():          # input x feeds two matmuls (x is already materialized)
    with torch.no_grad():
        keep[:] = [(x @ w1n).sum(), (x @ w1n * 2).sum()]
def o_matmul_out_reused():       # matmul output used by two matmuls
    with torch.no_grad():
        h = x @ w1n; keep[:] = [(h @ w2n).sum(), (h.t() @ x).sum()]
for fn in [k_fanout_elementwise, l_fanout_matmul, m_two_outputs_no_fanout, n_x_reused_twice, o_matmul_out_reused]:
    ms = timeit(fn, sync, warmup=3, iters=5)
    d = f"/tmp/probe2/{fn.__name__}{os.environ.get('TAG','')}"
    profile(fn, d, n=3)
    seq = module_sequence(d, 3)
    print(f"{fn.__name__:28} {ms:6.2f}ms modules={len(seq)}: " + " | ".join(s["module"].replace("tt_jit_", "")[:20] for s in seq), flush=True)
