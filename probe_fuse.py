"""How does DeferAndFuse split the transformer-block step into graphs?

Usage: python probe_fuse.py   (env TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS=0 turns the repeated-op
       heuristic off; run both ways)

A first probe showed that during the step no tensor starts materializing: all ops stay deferred
until torch.accelerator.synchronize(), and the materialization worker then splits the stream into
blocks. So this probe looks at the result of that split:
  * module sequence of one step from a profile (name = first op of each block) and the XLA ops
    inside each module,
  * the ATen ops of one step (TorchDispatchMode), so the number of heavy ops (matmul, linear,
    attention, norms, optimizer foreach ops) can be compared with the number of modules,
  * the same step under the internal INTERNAL_DEFER_ALL eager mode, if it can be set.

Configs: impl (nn = bench_torch.Block: nn.RMSNorm, nn.Linear, SDPA; manual = same math in plain ops)
x phase (fwd = forward under no_grad; step = zero_grad + fwd + bwd + SGD).
"""
import collections
import json
import os
import re

os.environ["MODE"] = "fuse"
os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from bench_torch import BLOCK, Block, DEV, profile, sync  # noqa: E402
from common import timeit  # noqa: E402

OUT = os.environ.get("BENCH_OUT", "results_probe")
DETECT = os.environ.get("TORCH_TPU_INTERNAL_DETECT_REPEATED_OPS", "default")
HEAVY = re.compile(r"^(mm|bmm|addmm|linear|matmul|_scaled_dot_product|scaled_dot_product|convolution|"
                   r"_fused_rms_norm|fused_rms_norm|rms_norm|native_layer_norm|gelu|_foreach|_fused_sgd|softmax|_softmax)")


class ManualBlock(Block):
    def forward(self, x):
        B, S, D = x.shape
        rms = lambda t, g: t * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(t.dtype) * g
        q, k, v = (rms(x, self.n1.weight) @ self.wqkv.weight.t()).chunk(3, -1)
        q, k, v = (t.reshape(B, S, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        s = s.masked_fill(~torch.ones(S, S, dtype=torch.bool, device=s.device).tril(), float("-inf"))
        a = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, S, D)
        x = x + a @ self.wo.weight.t()
        return x + F.gelu(rms(x, self.n2.weight) @ self.w1.weight.t()) @ self.w2.weight.t()


class OpLog(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


def module_sequence(trace_dir, steps):
    """Module names of the last step, each with its XLA op count and the heaviest ops inside."""
    import glob, gzip
    f = max(glob.glob(os.path.join(trace_dir, "**", "*.trace.json*"), recursive=True), key=os.path.getmtime)
    ev = json.load(gzip.open(f) if f.endswith(".gz") else open(f))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    pn = {e["pid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
    tn = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
    dev = [e for e in ev if e.get("ph") == "X" and "TPU" in str(pn.get(e["pid"], ""))]
    mods = sorted([e for e in dev if tn.get((e["pid"], e["tid"])) == "XLA Modules"], key=lambda e: e["ts"])
    ops = sorted([e for e in dev if tn.get((e["pid"], e["tid"])) == "XLA Ops"], key=lambda e: e["ts"])
    per = len(mods) // steps
    out = []
    for m in mods[-per:]:
        s, t = m["ts"], m["ts"] + m.get("dur", 0)
        inner = collections.Counter()
        for o in ops:
            if s <= o["ts"] < t:
                n = o["name"].split(" = ")[0].lstrip("%") if " = " in o["name"] else o["name"]
                inner[re.sub(r"[.\d]+$", "", n.split("(")[0])] += 1
        out.append({"module": m["name"].split("(")[0], "ms": round(m.get("dur", 0) / 1e3, 4),
                    "xla_ops": sum(inner.values()), "top": inner.most_common(4)})
    return out


def run_config(impl, phase, defer_all=False):
    m = (ManualBlock() if impl == "manual" else Block()).to(DEV, torch.bfloat16)
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    x = torch.randn(BLOCK["batch"], BLOCK["seq"], BLOCK["d"], dtype=torch.bfloat16, device=DEV)
    out = [None]

    def step():
        if phase == "fwd":
            with torch.no_grad():
                out[0] = m(x)
        else:
            opt.zero_grad(set_to_none=True)
            loss = m(x).float().pow(2).mean()
            loss.backward()
            opt.step()
            out[0] = loss

    ctx = None
    if defer_all:
        from torch_tpu._internal.execution_mode import execution_mode_impl, set_eager_mode
        ctx = lambda: set_eager_mode(execution_mode_impl._EagerMode.INTERNAL_DEFER_ALL)
    def run():
        if ctx:
            with ctx():
                step()
        else:
            step()

    ms = timeit(run, sync, warmup=3, iters=10)
    log = OpLog()
    with log:
        run()
    sync()
    tag = f"{impl}_{phase}{'_deferall' if defer_all else ''}_detect{DETECT}"
    tdir = os.path.join(OUT, f"trace_probe_{tag}")
    profile(run, tdir, n=3)
    seq = module_sequence(tdir, 3)
    heavy = [o for o in log.ops if HEAVY.match(o)]
    return tag, {"ms": ms, "aten_ops": len(log.ops), "heavy_ops": len(heavy), "modules": len(seq),
                 "heavy_op_list": heavy, "aten_op_list": log.ops, "module_sequence": seq}


def main():
    import torch_tpu  # noqa: F401
    res = {}
    configs = [(i, p, False) for i in ("nn", "manual") for p in ("fwd", "step")] + [("nn", "step", True)]
    for impl, phase, da in configs:
        try:
            tag, r = run_config(impl, phase, da)
        except Exception as e:
            tag, r = f"{impl}_{phase}{'_deferall' if da else ''}_detect{DETECT}", {"error": repr(e)[:400]}
        res[tag] = r
        if "error" in r:
            print("==", tag, r["error"], flush=True)
            continue
        print(f"== {tag}: {r['ms']:.2f} ms, {r['aten_ops']} aten ops, {r['heavy_ops']} heavy, {r['modules']} modules", flush=True)
        for s in r["module_sequence"]:
            print(f"   {s['ms']:7.3f} {s['module'][:55]:55} xla_ops={s['xla_ops']:3d} {s['top']}")
        print("   heavy ops:", " ".join(r["heavy_op_list"]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"probe_detect{DETECT}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
