"""Numerical parity, JAX side: step-0 loss and gradients of the GPT from train_jax.py, and three AdamW
steps on fixed gradients. fp32 with matmul precision "highest", so what's left is real math
differences, not bf16 rounding. Writes OUT/parity_jax.npz; analysis/parity.py compares the files.
Usage: python parity_jax.py"""
import json
import os

os.environ.setdefault("DTYPE", "fp32")
import jax
import jax.numpy as jnp
import numpy as np

from common import meta
import optax

jax.config.update("jax_default_matmul_precision", "highest")
import train_jax as T
from train_common import CFG, OUT, batches, fixed_grads, init_params, load_data


def main():
    train, _ = load_data()
    batch = batches(train, 1, seed=CFG["data_seed"])[0]
    p0 = init_params()
    p = {k: jnp.asarray(v, jnp.float32) for k, v in p0.items()}
    loss, g = jax.jit(jax.value_and_grad(T.loss_fn))(p, jnp.asarray(batch))
    out = {"loss": np.float64(loss)}
    out.update({f"grad/{k}": np.asarray(v) for k, v in g.items()})
    # AdamW on fixed gradients, 3 steps, same hyperparameters as training.
    G = {k: jnp.asarray(v) for k, v in fixed_grads(p0).items()}
    opt = optax.adamw(CFG["lr"], b1=CFG["b1"], b2=CFG["b2"], eps=CFG["eps"], weight_decay=CFG["wd"])
    s = opt.init(p)
    for _ in range(3):
        u, s = opt.update(G, s, p)
        p = optax.apply_updates(p, u)
    out.update({f"adamw/{k}": np.asarray(v) for k, v in p.items()})
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "parity_jax.npz"), **out)
    json.dump({"_meta": meta()}, open(os.path.join(OUT, "parity_jax.meta.json"), "w"), indent=1)
    print("parity_jax loss", float(loss))


if __name__ == "__main__":
    main()
