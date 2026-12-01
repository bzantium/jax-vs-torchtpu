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
res = {}
for fn in [a_nograd, b_grad_fwd_only, c_nograd_keep_intermediates, e_saved_hooks_detach, d_fwd_bwd]:
    ms = timeit(fn, sync, warmup=3, iters=5)
    d = f"/tmp/probe2/{fn.__name__}"
    profile(fn, d, n=3)
    seq = module_sequence(d, 3)
    res[fn.__name__] = (ms, [s["module"].replace("tt_jit_", "") for s in seq])
    print(f"{fn.__name__:30} {ms:6.2f}ms modules={len(seq)}: " + " | ".join(s["module"].replace("tt_jit_", "")[:24] for s in seq), flush=True)
