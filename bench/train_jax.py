"""Train the char-level GPT with JAX + optax. Usage: python train_jax.py"""
import os
import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax

from train_common import CFG, OUT, TAG, batches, init_params, load_data, report

H, L = CFG["heads"], CFG["layers"]
ACT = os.environ.get("ACT", "gelu")   # gelu: jax.nn.gelu(approximate=True) (tanh form);
#   gelu_sigmoid: the same function as x / (1 + exp(-2u)), TorchTPU's lowering; relu
ATTN = os.environ.get("ATTN", "xla")   # xla: jax.nn.dot_product_attention (fp32 logits and softmax);
                                       # bf16: same math with the scores kept in bf16, like TorchTPU's
                                       # SDPA; splash: Pallas splash kernel


def rms(x, g):
    return x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-5) * g


def forward(p, idx):
    B, T = idx.shape
    d = p["tok"].shape[1]
    x = p["tok"][idx] + p["pos"][:T]
    for l in range(L):
        q, k, v = jnp.split(rms(x, p[f"l{l}_g1"]) @ p[f"l{l}_wqkv"], 3, -1)
        q, k, v = (t.reshape(B, T, H, d // H) for t in (q, k, v))
        if ATTN == "splash":
            from splash_jax import splash_attention
            a = splash_attention(q, k, v).reshape(B, T, d)
        elif ATTN == "bf16":
            sc = jnp.einsum("btnh,bsnh->bnts", q, k) * jnp.asarray((d // H) ** -0.5, q.dtype)
            sc = jnp.where(jnp.tril(jnp.ones((T, T), bool)), sc, jnp.asarray(-jnp.inf, sc.dtype))
            a = jnp.einsum("bnts,bsnh->btnh", jax.nn.softmax(sc, axis=-1), v).reshape(B, T, d)
        else:
            a = jax.nn.dot_product_attention(q, k, v, is_causal=True).reshape(B, T, d)
        x = x + a @ p[f"l{l}_wo"]
        x = x + act(rms(x, p[f"l{l}_g2"]) @ p[f"l{l}_w1"]) @ p[f"l{l}_w2"]
    return rms(x, p["gf"]) @ p["head"]


def act(h):
    if ACT == "relu":
        return jax.nn.relu(h)
    if ACT == "gelu_sigmoid":
        hf = h.astype(jnp.float32)
        u = 0.7978845608 * (hf + 0.044715 * hf * hf * hf)
        return (hf / (1 + jnp.exp(-2 * u))).astype(h.dtype)
    return jax.nn.gelu(h, approximate=True)


def loss_fn(p, batch):
    logits = forward(p, batch[:, :-1])
    return optax.softmax_cross_entropy_with_integer_labels(logits.astype(jnp.float32), batch[:, 1:]).mean()


opt = optax.adamw(CFG["lr"], b1=CFG["b1"], b2=CFG["b2"], eps=CFG["eps"], weight_decay=CFG["wd"])


@partial(jax.jit, donate_argnums=(0, 1))
def train_step(p, s, batch):
    loss, g = jax.value_and_grad(loss_fn)(p, batch)
    u, s = opt.update(g, s, p)
    return optax.apply_updates(p, u), s, loss


eval_loss = jax.jit(loss_fn)


def main():
    print("jax", jax.__version__, jax.devices())
    train, val = load_data()
    N = CFG["steps"]
    tb, vb = batches(train, N, seed=CFG["data_seed"]), batches(val, CFG["eval_batches"], seed=2)
    dt = jnp.bfloat16 if CFG["dtype"] == "bf16" else jnp.float32
    p = {k: jnp.asarray(v, dt) for k, v in init_params().items()}
    s = opt.init(p)
    losses = []

    # DEVICE_BATCHES=1: put every batch on the device up front, so the loop has no host->device copy.
    if os.environ.get("DEVICE_BATCHES") == "1":
        dev_b = jax.device_put(tb)
        get = lambda i: dev_b[i]
    else:
        get = lambda i: jnp.asarray(tb[i])

    def step(i):
        nonlocal p, s
        p, s, loss = train_step(p, s, get(i))
        losses.append(loss)
        return loss

    t = time.perf_counter()
    jax.block_until_ready(step(0))
    first_ms = (time.perf_counter() - t) * 1e3
    for i in (1, 2):
        jax.block_until_ready(step(i))

    host = 0.0
    t0 = time.perf_counter()
    for i in range(3, N):
        t = time.perf_counter()
        loss = step(i)
        host += time.perf_counter() - t
        if i % CFG["log_every"] == 0:
            print(f"step {i} loss {float(loss):.4f}", flush=True)
    jax.block_until_ready((p, s, loss))
    step_ms = (time.perf_counter() - t0) * 1e3 / (N - 3)
    losses = [float(x) for x in jax.device_get(losses)]

    trace_dir = os.path.join(OUT, "trace_train_jax" + TAG)
    with jax.profiler.trace(trace_dir):
        for i in range(5):
            with jax.profiler.StepTraceAnnotation("step", step_num=i):
                p, s, loss = train_step(p, s, get(i))
                jax.block_until_ready((p, s, loss))

    val_loss = np.mean([float(eval_loss(p, jnp.asarray(b))) for b in vb])
    import trace_stats
    report("jax", losses, val_loss, first_ms, step_ms, host * 1e3 / (N - 3),
           {"attn": ATTN, "trace": trace_dir, "trace_stats": trace_stats.stats(trace_stats.find_trace(trace_dir), 5)})


if __name__ == "__main__":
    main()
