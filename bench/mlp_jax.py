"""MLP deep dive, JAX side. Usage: MLP_JAX_MODES=jit,plain python mlp_jax.py
Modes: jit; plain = the same functions called without jit (JAX's op-by-op mode);
eager = op by op under jax.disable_jit() (debug mode, kept for reference)."""
import os

import jax
import jax.numpy as jnp
import numpy as np

from mlp_common import (ERR_TOKENS, LR, OUT, PROFILE_TOKENS, TOKENS, derive, init_np, reference_fwd,
                        rel_err, save, tag, time_calls, trace_summary)


def mlp(p, x):
    xf = x.astype(jnp.float32)
    h = (xf * jax.lax.rsqrt(jnp.mean(xf * xf, -1, keepdims=True) + 1e-6)).astype(x.dtype) * p["g"]
    a = h @ p["w1"]
    return x + (jax.nn.relu(a) if os.environ.get("ACT") == "relu" else jax.nn.gelu(a, approximate=True)) @ p["w2"]


def loss_fn(p, x):
    return jnp.mean(mlp(p, x).astype(jnp.float32) ** 2)


def train_step(p, x):
    loss, g = jax.value_and_grad(loss_fn)(p, x)
    return jax.tree.map(lambda w, gw: w - LR * gw, p, g), loss


def peak_mem():
    try:
        return jax.devices()[0].memory_stats().get("peak_bytes_in_use")
    except Exception:
        return None


def main():
    print("jax", jax.__version__, jax.devices(), flush=True)
    fwd_jit, train_jit = jax.jit(mlp), jax.jit(train_step, donate_argnums=0)
    res = {}
    for mode in os.environ.get("MLP_JAX_MODES", "jit,plain").split(","):
        for wl in os.environ.get("MLP_WLS", "fwd,train").split(","):
            for n in TOKENS:
                a = {k: jnp.asarray(v, jnp.bfloat16) for k, v in init_np(n).items()}
                x = a.pop("x")
                state = [a, None]
                if wl == "fwd":
                    f = fwd_jit if mode == "jit" else mlp
                    def call():
                        state[1] = f(state[0], x)
                else:
                    f = train_jit if mode == "jit" else train_step
                    def call():
                        state[0], state[1] = f(state[0], x)
                def run():
                    if mode == "eager":
                        with jax.disable_jit():
                            call()
                    elif mode == "plain":
                        call()
                    else:
                        call()
                sync = lambda: jax.block_until_ready(state)   # loss and (for train) the updated params
                import time
                t = time.perf_counter(); run(); sync(); first = (time.perf_counter() - t) * 1e3
                r = time_calls(run, sync, iters=20 if mode == "jit" else 5, before_pipe=peak_mem, keep=lambda: state[1])
                r["first_ms"] = first
                derive(r, n, wl)
                if mode == "jit":
                    try:
                        ca = (fwd_jit if wl == "fwd" else jax.jit(train_step)).lower(state[0], x).compile().cost_analysis()
                        ca = ca[0] if isinstance(ca, (list, tuple)) else ca
                        r["xla_flops"], r["xla_bytes"] = ca.get("flops"), ca.get("bytes accessed")
                        # XLA's own memory plan: peak_bytes_in_use leaves out the executable's temporaries
                        ma = (fwd_jit if wl == "fwd" else jax.jit(train_step)).lower(state[0], x).compile().memory_analysis()
                        if ma is not None:
                            r["xla_mem"] = {k: getattr(ma, k) for k in ("argument_size_in_bytes", "output_size_in_bytes",
                                            "temp_size_in_bytes", "alias_size_in_bytes", "generated_code_size_in_bytes")
                                            if hasattr(ma, k)}
                    except Exception as e:
                        r["xla_cost_error"] = repr(e)[:200]
                if n in PROFILE_TOKENS:
                    d = os.path.join(OUT, f"trace_jax_{mode}_{wl}_{n}")
                    with jax.profiler.trace(d):
                        for i in range(5):
                            with jax.profiler.StepTraceAnnotation("step", step_num=i):
                                run(); sync()
                    r["trace"] = d
                    r["trace_stats"] = trace_summary(d, 5)
                if wl == "fwd" and n == ERR_TOKENS:
                    np_in = {k: np.asarray(v.astype(jnp.float32)) for k, v in a.items()}
                    ref = reference_fwd(np.asarray(x.astype(jnp.float32)), np_in["w1"], np_in["w2"], np_in["g"])
                    r["rel_err_vs_f64"] = rel_err(np.asarray(state[1].astype(jnp.float32)), ref)
                res[f"{mode}/{wl}/{n}"] = r
                print(mode, wl, n, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    save(f"mlp_jax_{os.environ.get('MLP_JAX_MODES', 'jit,plain').replace(',', '+')}_{tag()}", res)


if __name__ == "__main__":
    main()
