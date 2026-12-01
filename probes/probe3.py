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

import threading, collections
from torch.utils._python_dispatch import TorchDispatchMode
class ThreadLog(TorchDispatchMode):
    def __init__(s): super().__init__(); s.t = []
    def __torch_dispatch__(s, func, types, args=(), kwargs=None):
        s.t.append((threading.get_ident(), func.overloadpacket.__name__)); return func(*args, **(kwargs or {}))
main_tid = threading.get_ident()
w1.grad = w2.grad = None
tl = ThreadLog()
with tl:
    l, _ = f(); l.backward()
sync()
c = collections.Counter("main" if t == main_tid else "other" for t, _ in tl.t)
print("thread of ops in fwd+bwd:", dict(c), "| ops on other thread:", " ".join(n for t, n in tl.t if t != main_tid)[:300])

def h_manual_grad_main_thread():   # same gradients, written out by hand, no autograd engine
    with torch.no_grad():
        h = x @ w1; a = F.gelu(h); y = a @ w2
        l = (y.float() ** 2).mean()
        gy = (2.0 / y.numel()) * y.float()
        gy = gy.to(y.dtype)
        gw2 = a.t() @ gy
        ga = gy @ w2.t()
        # tanh-free exact gelu grad: 0.5*(1+erf(h/sqrt2)) + h*pdf(h)
        hf = h.float()
        gh = (ga.float() * (0.5 * (1 + torch.erf(hf * 0.7071067811865476)) + hf * torch.exp(-0.5 * hf * hf) * 0.3989422804014327)).to(h.dtype)
        gw1 = x.t() @ gh
        keep[:] = [l, gw1, gw2]
def d_fwd_bwd():
    w1.grad = w2.grad = None
    l, _ = f(); l.backward(); keep[:] = [l, w1.grad, w2.grad]
def j_autograd_grad():   # torch.autograd.grad instead of .backward()
    l, _ = f(); keep[:] = [l, *torch.autograd.grad(l, [w1, w2])]
for fn in [h_manual_grad_main_thread, d_fwd_bwd, j_autograd_grad]:
    ms = timeit(fn, sync, warmup=3, iters=5)
    d = f"/tmp/probe2/{fn.__name__}"
    profile(fn, d, n=3)
    seq = module_sequence(d, 3)
    print(f"{fn.__name__:30} {ms:6.2f}ms modules={len(seq)} dev_ms={sum(s['ms'] for s in seq):.3f}: " + " | ".join(s["module"].replace("tt_jit_", "")[:24] for s in seq), flush=True)
