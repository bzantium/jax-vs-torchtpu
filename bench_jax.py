"""JAX side. Usage: python bench_jax.py EXP   (EXP: chain|matmul|precision|fusion|recompile|block|sync|all)

Each experiment runs in eager (op by op) and jit where that makes sense.
"""
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from common import (BLOCK, CHAIN_SHAPES, CHAIN_STEPS, D_MODEL, MATMUL_SIZES, OUT,
                    RECOMPILE_LENGTHS, first_call, save, timeit)

KEY = jax.random.PRNGKey(0)

# How "eager" runs: plain = call the function without jit (each primitive dispatched on its own,
# JAX's normal op-by-op mode); disable_jit = also inline every inner @jit (a debugging mode).
EAGER_STYLE = os.environ.get("EAGER_STYLE", "disable_jit")


def eager_ctx():
    import contextlib
    return jax.disable_jit() if EAGER_STYLE == "disable_jit" else contextlib.nullcontext()


def sync_on(holder):
    return lambda: jax.block_until_ready(holder[0])


def chain(x):
    for _ in range(CHAIN_STEPS):
        x = x * 1.0001 + 0.0001
    return x


def exp_chain():
    res = {}
    for name, shape in CHAIN_SHAPES.items():
        x = jnp.ones(shape, jnp.bfloat16)
        out = [x]
        jitted = jax.jit(chain)
        def eager():
            with eager_ctx():
                out[0] = chain(x)
        def run_jit():
            out[0] = jitted(x)
        res[name] = {
            "eager_ms": timeit(eager, sync_on(out), warmup=2, iters=10),
            "jit_first_ms": first_call(run_jit, sync_on(out)),
            "jit_ms": timeit(run_jit, sync_on(out)),
        }
    save("jax_chain" + ("" if EAGER_STYLE == "disable_jit" else "_" + EAGER_STYLE), res)


def exp_matmul():
    res = {}
    for n in MATMUL_SIZES:
        a = jax.random.normal(KEY, (n, n), jnp.bfloat16)
        b = jax.random.normal(KEY, (n, n), jnp.bfloat16)
        f = jax.jit(lambda a, b: a @ b)
        out = [None]
        def run():
            out[0] = f(a, b)
        ms = timeit(run, sync_on(out), iters=30)
        res[n] = {"ms": ms, "tflops": 2 * n**3 / (ms * 1e-3) / 1e12}
    save("jax_matmul", res)


def exp_precision():
    """fp32 inputs: how many bf16 passes does the default precision use?"""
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
        res[prec] = {"ms": ms, "rel_max_err": err}
    save("jax_precision", res)


def mlp_block(params, x):
    w1, b1, w2, b2, g = params
    h = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6) * g   # RMSNorm
    h = jax.nn.gelu(h @ w1 + b1)
    return x + h @ w2 + b2


def mlp_params(d=D_MODEL, f=4 * D_MODEL, dtype=jnp.bfloat16):
    k = jax.random.split(KEY, 2)
    return (jax.random.normal(k[0], (d, f), dtype) * 0.02, jnp.zeros((f,), dtype),
            jax.random.normal(k[1], (f, d), dtype) * 0.02, jnp.zeros((d,), dtype),
            jnp.ones((d,), dtype))


def exp_fusion():
    """What the compiler sees: primitives (eager dispatches) vs. fusions in one program."""
    params = mlp_params()
    x = jnp.ones((2048, D_MODEL), jnp.bfloat16)
    jaxpr = jax.make_jaxpr(mlp_block)(params, x)
    compiled = jax.jit(mlp_block).lower(params, x).compile()
    hlo = compiled.as_text()
    os.makedirs("results", exist_ok=True)
    open("results/jax_mlp_hlo.txt", "w").write(hlo)
    fusions = [l for l in hlo.splitlines() if l.lstrip().startswith(("%fusion", "fusion")) or " fusion(" in l]
    res = {
        "jaxpr_primitives": len(jaxpr.jaxpr.eqns),
        "hlo_fusion_ops": sum(1 for l in hlo.splitlines() if " = " in l and "fusion(" in l and "ENTRY" not in l),
        "hlo_convolution_or_dot": sum(1 for l in hlo.splitlines() if (" convolution(" in l or " dot(" in l)),
        "executables": 1,
    }
    out = [None]
    f = jax.jit(mlp_block)
    def run_jit():
        out[0] = f(params, x)
    def run_eager():
        with eager_ctx():
            out[0] = mlp_block(params, x)
    res["jit_ms"] = timeit(run_jit, sync_on(out))
    res["eager_ms"] = timeit(run_eager, sync_on(out), warmup=2, iters=10)
    save("jax_fusion" + ("" if EAGER_STYLE == "disable_jit" else "_" + EAGER_STYLE), res)


def exp_recompile():
    params = mlp_params()
    f = jax.jit(mlp_block)
    out = [None]
    xs = [jnp.ones((L, D_MODEL), jnp.bfloat16) for L in RECOMPILE_LENGTHS]
    t = time.perf_counter()
    for x in xs:
        out[0] = f(params, x)
        jax.block_until_ready(out[0])
    first = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    for x in xs:
        out[0] = f(params, x)
        jax.block_until_ready(out[0])
    second = (time.perf_counter() - t) * 1e3
    save("jax_recompile", {"shapes": len(xs), "first_pass_ms": first, "second_pass_ms": second,
                           "cache_size": f._cache_size()})


def block_params(dtype=jnp.bfloat16):
    d, f = BLOCK["d"], BLOCK["ffn"]
    ks = jax.random.split(KEY, 4)
    n = lambda k, s: jax.random.normal(k, s, dtype) * 0.02
    return {"wqkv": n(ks[0], (d, 3 * d)), "wo": n(ks[1], (d, d)),
            "w1": n(ks[2], (d, f)), "w2": n(ks[3], (f, d)),
            "g1": jnp.ones((d,), dtype), "g2": jnp.ones((d,), dtype)}


def rms(x, g):
    xf = x.astype(jnp.float32)
    return (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + 1e-6)).astype(x.dtype) * g


def block(p, x):
    B, S, D = x.shape
    H = BLOCK["heads"]
    q, k, v = jnp.split(rms(x, p["g1"]) @ p["wqkv"], 3, -1)
    q, k, v = (t.reshape(B, S, H, D // H) for t in (q, k, v))
    a = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(B, S, D)
    x = x + a @ p["wo"]
    return x + jax.nn.gelu(rms(x, p["g2"]) @ p["w1"]) @ p["w2"]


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
    sync = lambda: jax.block_until_ready(state[1])
    first = first_call(run, sync)
    ms = timeit(run, sync, iters=20)
    trace_dir = os.path.join(OUT, "trace_jax_block")
    with jax.profiler.trace(trace_dir):
        for _ in range(5):
            run()
        sync()
    save("jax_block", {"first_ms": first, "step_ms": ms, "trace": trace_dir})


def exp_sync():
    """A host read every step: .item() style. JAX jit with and without it."""
    x = jnp.ones((4096, 4096), jnp.bfloat16)
    f = jax.jit(chain)
    out = [x]
    def no_read():
        for _ in range(10):
            out[0] = f(out[0])
    def read():
        for _ in range(10):
            out[0] = f(out[0])
            float(out[0][0, 0])
    save("jax_sync", {"10_steps_no_read_ms": timeit(no_read, sync_on(out), iters=10),
                      "10_steps_read_each_ms": timeit(read, sync_on(out), iters=10)})


def exp_chainprof():
    """Profile 3 calls of the large chain, eager and jit."""
    x = jnp.ones(CHAIN_SHAPES["large"], jnp.bfloat16)
    out = [x]
    jitted = jax.jit(chain)
    runs = {"jit": lambda: out.__setitem__(0, jitted(x))}
    def eager():
        with eager_ctx():
            out[0] = chain(x)
    runs["eager"] = eager
    res = {}
    for name, run in runs.items():
        timeit(run, sync_on(out), warmup=3, iters=3)
        d = os.path.join(OUT, f"trace_jax_{name}_chain")
        with jax.profiler.trace(d):
            for _ in range(3):
                run()
                jax.block_until_ready(out[0])
        res[name] = d
    save("jax_chainprof", res)


EXPS = {"chain": exp_chain, "matmul": exp_matmul, "precision": exp_precision, "fusion": exp_fusion,
        "recompile": exp_recompile, "block": exp_block, "sync": exp_sync,
        "chainprof": exp_chainprof}

if __name__ == "__main__":
    print("jax", jax.__version__, jax.devices())
    names = list(EXPS)[:7] if sys.argv[1] == "all" else sys.argv[1:]
    for n in names:
        print("==", n)
        EXPS[n]()
