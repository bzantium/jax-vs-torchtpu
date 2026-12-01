"""Shared pieces of the training comparison: config, data, initial weights. Framework-free.

Both frameworks train the same char-level GPT on tiny-shakespeare:
same initial weights (numpy, seed 0), same batches in the same order, same AdamW
hyperparameters, fp32 parameters and default matmul precision (one bf16 pass in both).
"""
import json
import math
import os
import urllib.request

import numpy as np

CFG = dict(vocab=128,          # 65 chars, padded to a multiple of 128 for the MXU
           # GPT_SEQ etc. change the model size (run_scale.sh); the defaults are the post's GPT
           seq=int(os.environ.get("GPT_SEQ", 256)), batch=int(os.environ.get("GPT_BATCH", 64)),
           d=int(os.environ.get("GPT_D", 384)), layers=int(os.environ.get("GPT_LAYERS", 6)),
           heads=int(os.environ.get("GPT_HEADS", 6)),
           steps=int(os.environ.get("STEPS", 1000)), log_every=50,
           dtype=os.environ.get("DTYPE", "bf16"),   # fp32 | bf16 (params, optimizer state, compute)
           lr=1e-3, wd=0.1, b1=0.9, b2=0.95, eps=1e-8,
           eval_batches=20, seed=0, data_seed=int(os.environ.get("DATA_SEED", 1)))
TAG = os.environ.get("RUN_TAG", "")   # suffix for output names of extra runs
OUT = os.environ.get("BENCH_OUT", "results")
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA = "data/tinyshakespeare.txt"
PEAK_FLOPS = float(os.environ.get("PEAK_FLOPS", 197e12))   # v5e bf16


def load_data():
    if not os.path.exists(DATA):
        os.makedirs("data", exist_ok=True)
        urllib.request.urlretrieve(URL, DATA)
    text = open(DATA).read()
    stoi = {c: i for i, c in enumerate(sorted(set(text)))}
    ids = np.array([stoi[c] for c in text], np.int32)
    n = int(0.9 * len(ids))
    return ids[:n], ids[n:]


def batches(ids, n, seed):
    """n batches of shape (batch, seq+1): inputs are [:, :-1], targets [:, 1:]."""
    rng = np.random.default_rng(seed)
    T, B = CFG["seq"], CFG["batch"]
    starts = rng.integers(0, len(ids) - T - 1, size=(n, B))
    return ids[starts[..., None] + np.arange(T + 1)]


def init_params():
    """Flat dict name -> float32 array. Matmul weights are (in, out): y = x @ W."""
    rng = np.random.default_rng(CFG["seed"])
    V, T, d, L = CFG["vocab"], CFG["seq"], CFG["d"], CFG["layers"]
    n = lambda *s, std=0.02: (rng.standard_normal(s) * std).astype(np.float32)
    proj = 0.02 / math.sqrt(2 * L)
    p = {"tok": n(V, d), "pos": n(T, d)}
    for l in range(L):
        p[f"l{l}_g1"] = np.ones(d, np.float32)
        p[f"l{l}_wqkv"] = n(d, 3 * d)
        p[f"l{l}_wo"] = n(d, d, std=proj)
        p[f"l{l}_g2"] = np.ones(d, np.float32)
        p[f"l{l}_w1"] = n(d, 4 * d)
        p[f"l{l}_w2"] = n(4 * d, d, std=proj)
    p["gf"] = np.ones(d, np.float32)
    p["head"] = n(d, V)
    return p


def fixed_grads(params, seed=123):
    """Deterministic fake gradients for the optimizer parity check."""
    rng = np.random.default_rng(seed)
    return {k: (rng.standard_normal(v.shape) * 1e-2).astype(np.float32) for k, v in params.items()}


def flops_per_step():
    """6 * N * tokens for the matmuls (embeddings excluded) + attention scores/values."""
    d, L, T, B, V = CFG["d"], CFG["layers"], CFG["seq"], CFG["batch"], CFG["vocab"]
    n_mm = L * (12 * d * d) + d * V
    tokens = B * T
    return 6 * n_mm * tokens + 6 * 2 * L * T * d * tokens   # attention: QK^T and AV, fwd+bwd, no causal discount


def report(name, losses, val_loss, first_ms, step_ms, dispatch_ms, extra=None):
    toks = CFG["batch"] * CFG["seq"]
    from common import meta
    res = dict(cfg=CFG, _meta=meta({"device_batches": os.environ.get("DEVICE_BATCHES") == "1"}), losses=[float(x) for x in losses], val_loss=float(val_loss),
               first_step_ms=first_ms, step_ms=step_ms, dispatch_ms_per_step=dispatch_ms,
               tokens_per_s=toks / (step_ms * 1e-3),
               tflops=flops_per_step() / (step_ms * 1e-3) / 1e12,
               mfu=flops_per_step() / (step_ms * 1e-3) / PEAK_FLOPS, **(extra or {}))
    os.makedirs(OUT, exist_ok=True)
    name += TAG
    path = os.path.join(OUT, f"train_{name}.json")
    json.dump(res, open(path, "w"), indent=1)
    short = {k: v for k, v in res.items() if k not in ("losses", "cfg")}
    short["loss@0,100,500,last"] = [res["losses"][i] for i in (0, 100, 500, -1) if i < len(res["losses"])]
    print("saved", path, json.dumps(short, indent=1))
