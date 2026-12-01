"""JAX side. Usage: python bench_jax.py EXP [EXP ...]   (EXP: chain|matmul|precision|fusion|recompile|block|sync|all)

Each experiment runs jit and, where it makes sense, eager (op by op). Timing is reported two ways:
  ms      : one call, then a sync (latency)
  ms_pipe : PIPELINE_K calls back to back, one sync (throughput; how a training loop runs)
Profiles sync after every step on both frameworks, so their idle-gap numbers are comparable.
"""
import contextlib
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from common import (BLOCK, CHAIN_SHAPES, CHAIN_STEPS, D_MODEL, MATMUL_SIZES, OUT,
                    RECOMPILE_LENGTHS, first_call, save, timeit, timeit_pipelined)
import trace_stats

KEY = jax.random.PRNGKey(0)

# How "eager" runs: plain = call the function without jit (each primitive is dispatched on its own,
# JAX's normal op-by-op mode); disable_jit = also inline every inner @jit (a debugging mode, slower).
EAGER_STYLE = os.environ.get("EAGER_STYLE", "plain")


def eager_ctx():
    return jax.disable_jit() if EAGER_STYLE == "disable_jit" else contextlib.nullcontext()


def sync_on(holder):
    return lambda: jax.block_until_ready(holder)


def profile(run, sync, trace_dir, n=5):
    """n steps under jax.profiler, a sync after each (same loop shape as the torch side)."""
    with jax.profiler.trace(trace_dir):
        for i in range(n):
            with jax.profiler.StepTraceAnnotation("step", step_num=i):
                run()
                sync()
    f = trace_stats.find_trace(trace_dir)
    return trace_stats.stats(f, n) if f else {"error": "no trace file"}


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
    a, b = jnp.asarray(1.0001, jnp.bfloat16), jnp.asarray(0.0001, jnp.bfloat16)
    for variant in ["tensor", "const"]:
        fn = chain_tensor if variant == "tensor" else chain_const
        args = (a, b) if variant == "tensor" else ()
        jitted = jax.jit(fn)
        for name, shape in CHAIN_SHAPES.items():
            x = jnp.ones(shape, jnp.bfloat16)
            out = [x]
            def eager():
                with eager_ctx():
                    out[0] = fn(x, *args)
            def run_jit():
                out[0] = jitted(x, *args)
            r = {"jit_first_ms": first_call(run_jit, sync_on(out)),
                 "jit_ms": timeit(run_jit, sync_on(out)),
                 "jit_ms_pipe": timeit_pipelined(run_jit, sync_on(out), keep=lambda: out[0]),
                 "eager_ms": timeit(eager, sync_on(out), warmup=2, iters=10),
                 "eager_ms_pipe": timeit_pipelined(eager, sync_on(out), k=5, reps=3, keep=lambda: out[0])}
            if name == "large":
                r["trace_jit"] = profile(run_jit, sync_on(out), os.path.join(OUT, f"trace_jax_jit_chain_{variant}"), 3)
                r["trace_eager"] = profile(eager, sync_on(out), os.path.join(OUT, f"trace_jax_eager_chain_{variant}"), 3)
            res[f"{variant}/{name}"] = r
    save("jax_chain", res, {"eager_style": EAGER_STYLE})


# ---------------------------------------------------------------- E2 matmul
def exp_matmul():
    res = {}
    f = jax.jit(lambda a, b: a @ b)
    for n in MATMUL_SIZES:
        a = jax.random.normal(KEY, (n, n), jnp.bfloat16)
        b = jax.random.normal(KEY, (n, n), jnp.bfloat16)
        out = [None]
        def run():
            out[0] = f(a, b)
        ms = timeit(run, sync_on(out), iters=30)
        mp = timeit_pipelined(run, sync_on(out), keep=lambda: out[0])
        res[n] = {"ms": ms, "ms_pipe": mp, "tflops": 2 * n**3 / (ms * 1e-3) / 1e12,
                  "tflops_pipe": 2 * n**3 / (mp * 1e-3) / 1e12}
    save("jax_matmul", res)


# ---------------------------------------------------------------- E3 precision
def exp_precision():
    """fp32 inputs: how many bf16 passes does each precision setting use?"""
    n = 4096
    rng = np.random.default_rng(0)
    a64, b64 = rng.standard_normal((n, n)), rng.standard_normal((n, n))
    ref = a64 @ b64
    a, b = jnp.asarray(a64, jnp.float32), jnp.asarray(b64, jnp.float32)
    res = {}
    for prec in ["default", "high", "highest"]:
        f = jax.jit(lambda a, b, p=prec: jnp.matmul(a, b, precision=p))
        out = [None]
        def run():
            out[0] = f(a, b)
        ms = timeit(run, sync_on(out))
        err = float(np.abs(np.asarray(out[0], np.float64) - ref).max() / np.abs(ref).max())
        res[prec] = {"ms": ms, "ms_pipe": timeit_pipelined(run, sync_on(out), keep=lambda: out[0]), "rel_max_err": err}
    save("jax_precision", res)


# ---------------------------------------------------------------- E4 fusion (MLP forward)
def rms(x, g):
    """RMSNorm computed in fp32, result cast back; the torch side uses the same formula."""
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + 1e-6)).astype(x.dtype) * g


# WEIGHT_LAYOUT=out_in stores the MLP weights as (out, in) and computes x @ W.T, like nn.Linear;
# the default is (in, out) with x @ W.
WEIGHT_LAYOUT = os.environ.get("WEIGHT_LAYOUT", "in_out")
# ACT=relu swaps GELU for ReLU; ACT=gelu_sigmoid writes the tanh GELU as x * sigmoid(2u), the form
# TorchTPU's lowering produces (exp and divide instead of tanh). See run_layout.sh.
ACT = os.environ.get("ACT", "gelu")


def act(h):
    if ACT == "relu":
        return jax.nn.relu(h)
    if ACT == "gelu_sigmoid":
        hf = h.astype(jnp.float32)
        u = 0.7978845608 * (hf + 0.044715 * hf * hf * hf)
        return (hf / (1 + jnp.exp(-2 * u))).astype(h.dtype)
    return jax.nn.gelu(h, approximate=True)


def mlp_block(params, x):
    w1, b1, w2, b2, g = params
    if WEIGHT_LAYOUT == "out_in":
        h = act(rms(x, g) @ w1.T + b1)
        return x + h @ w2.T + b2
    h = act(rms(x, g) @ w1 + b1)
    return x + h @ w2 + b2


def mlp_params(d=D_MODEL, f=4 * D_MODEL, dtype=jnp.bfloat16):
    k = jax.random.split(KEY, 2)
    s1, s2 = ((f, d), (d, f)) if WEIGHT_LAYOUT == "out_in" else ((d, f), (f, d))
    return (jax.random.normal(k[0], s1, dtype) * 0.02, jnp.zeros((f,), dtype),
            jax.random.normal(k[1], s2, dtype) * 0.02, jnp.zeros((d,), dtype),
            jnp.ones((d,), dtype))


def exp_fusion():
    """What the compiler sees: primitives (eager dispatches) vs. fusions in one program."""
    params = mlp_params()
    x = jnp.ones((2048, D_MODEL), jnp.bfloat16)
    out = [None]
    f = jax.jit(mlp_block)
    def run_jit():
        out[0] = f(params, x)
    first = first_call(run_jit, sync_on(out))   # before .lower().compile() below fills the cache
    jaxpr = jax.make_jaxpr(mlp_block)(params, x)
    hlo = jax.jit(mlp_block).lower(params, x).compile().as_text()
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "jax_mlp_hlo.txt"), "w").write(hlo)
    res = {"jaxpr_primitives": len(jaxpr.jaxpr.eqns),
           "hlo_fusion_ops": sum(1 for l in hlo.splitlines() if " = " in l and "fusion(" in l and "ENTRY" not in l),
           "hlo_convolution_or_dot": sum(1 for l in hlo.splitlines() if (" convolution(" in l or " dot(" in l))}
    def run_eager():
        with eager_ctx():
            out[0] = mlp_block(params, x)
    res["jit_first_ms"] = first
    res["jit_ms"] = timeit(run_jit, sync_on(out))
    res["jit_ms_pipe"] = timeit_pipelined(run_jit, sync_on(out), keep=lambda: out[0])
    res["eager_ms"] = timeit(run_eager, sync_on(out), warmup=2, iters=10)
    res["eager_ms_pipe"] = timeit_pipelined(run_eager, sync_on(out), k=5, reps=3, keep=lambda: out[0])
    res["trace_jit"] = profile(run_jit, sync_on(out), os.path.join(OUT, "trace_jax_jit_fusion"))
    res["trace_eager"] = profile(run_eager, sync_on(out), os.path.join(OUT, "trace_jax_eager_fusion"))
    save("jax_fusion", res, {"eager_style": EAGER_STYLE})


# ---------------------------------------------------------------- E5 recompile
def exp_recompile():
    params = mlp_params()
    f = jax.jit(mlp_block)
    out = [None]
    xs = [jnp.ones((L, D_MODEL), jnp.bfloat16) for L in RECOMPILE_LENGTHS]
    passes = []
    for _ in range(2):
        t = time.perf_counter()
        for x in xs:
            out[0] = f(params, x)
            jax.block_until_ready(out[0])
        passes.append((time.perf_counter() - t) * 1e3)
    save("jax_recompile", {"shapes": len(xs), "first_pass_ms": passes[0], "second_pass_ms": passes[1],
                           "cache_size": f._cache_size()})


# ---------------------------------------------------------------- E6 block train step
def block_params(dtype=jnp.bfloat16):
    d, f = BLOCK["d"], BLOCK["ffn"]
    ks = jax.random.split(KEY, 4)
    n = lambda k, s: jax.random.normal(k, s, dtype) * 0.02
    return {"wqkv": n(ks[0], (d, 3 * d)), "wo": n(ks[1], (d, d)),
            "w1": n(ks[2], (d, f)), "w2": n(ks[3], (f, d)),
            "g1": jnp.ones((d,), dtype), "g2": jnp.ones((d,), dtype)}


def block(p, x):
    B, S, D = x.shape
    H = BLOCK["heads"]
    q, k, v = jnp.split(rms(x, p["g1"]) @ p["wqkv"], 3, -1)
    q, k, v = (t.reshape(B, S, H, D // H) for t in (q, k, v))
    if os.environ.get("ATTN") == "splash":
        from splash_jax import splash_attention
        a = splash_attention(q, k, v).reshape(B, S, D)
    else:
        a = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(B, S, D)
    x = x + a @ p["wo"]
    return x + jax.nn.gelu(rms(x, p["g2"]) @ p["w1"], approximate=True) @ p["w2"]


def loss_fn(p, x):
    return jnp.mean(block(p, x).astype(jnp.float32) ** 2)


def train_step(p, x):
    loss, g = jax.value_and_grad(loss_fn)(p, x)
    return jax.tree.map(lambda w, gw: w - 1e-3 * gw, p, g), loss


def exp_block():
    p = block_params()
    x = jax.random.normal(KEY, (BLOCK["batch"], BLOCK["seq"], BLOCK["d"]), jnp.bfloat16)
    step = jax.jit(train_step, donate_argnums=0)
    state = [p, None]
    def run():
        state[0], state[1] = step(state[0], x)
    sync = lambda: jax.block_until_ready(state)
    first = first_call(run, sync)
    ms = timeit(run, sync, iters=20)
    mp = timeit_pipelined(run, sync, keep=lambda: state[1])
    st = profile(run, sync, os.path.join(OUT, "trace_jax_block" + ("_splash" if os.environ.get("ATTN") == "splash" else "")))
    tag = "_splash" if os.environ.get("ATTN") == "splash" else ""
    save("jax_block" + tag, {"first_ms": first, "step_ms": ms, "step_ms_pipe": mp, "trace": st})


# ---------------------------------------------------------------- E7 host read every step
def exp_sync():
    """A host read every step (.item() style), on the tensor chain so the work can't be folded."""
    x = jnp.ones((4096, 4096), jnp.bfloat16)
    a, b = jnp.asarray(1.0001, jnp.bfloat16), jnp.asarray(0.0001, jnp.bfloat16)
    f = jax.jit(chain_tensor)
    out = [x]
    def no_read():
        for _ in range(10):
            out[0] = f(out[0], a, b)
    def read():
        for _ in range(10):
            out[0] = f(out[0], a, b)
            float(out[0][0, 0])
    save("jax_sync", {"10_steps_no_read_ms": timeit(no_read, sync_on(out), iters=10),
                      "10_steps_read_each_ms": timeit(read, sync_on(out), iters=10)})


EXPS = {"chain": exp_chain, "matmul": exp_matmul, "precision": exp_precision, "fusion": exp_fusion,
        "recompile": exp_recompile, "block": exp_block, "sync": exp_sync}

if __name__ == "__main__":
    print("jax", jax.__version__, jax.devices(), "eager", EAGER_STYLE, flush=True)
    if len(sys.argv) < 2 or any(n not in EXPS and n != "all" for n in sys.argv[1:]):
        sys.exit(f"usage: python bench_jax.py all | {' '.join(EXPS)}")
    names = list(EXPS) if sys.argv[1] == "all" else sys.argv[1:]
    for n in names:
        print("==", n, flush=True)
        EXPS[n]()
