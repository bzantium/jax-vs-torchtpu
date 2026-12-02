"""Train the char-level GPT with TorchTPU. Usage: MODE=strict|fuse|compile|trainer python train_torch.py

  strict  : default eager, torch.optim.AdamW
  fuse    : TORCH_TPU_DEFER_AND_FUSE=1, torch.optim.AdamW
  compile : torch.compile(backend="tpu") over the whole step (zero_grad, fwd, bwd, opt.step);
            AdamW(capturable=True) so its step counter lives on the TPU
  trainer : torch.tpu.optimizers.SingleTraceTrainer + torch.tpu.optimizers.AdamW:
            make_fx traces fwd+bwd+optimizer into one graph (closest to jax.jit(train_step))
"""
import os
import time

MODE = os.environ.get("MODE", "strict")
if MODE == "fuse":
    os.environ["TORCH_TPU_DEFER_AND_FUSE"] = "1"

from common import cold_compile_cache  # noqa: E402  (before torch is imported)
cold_compile_cache()
import numpy as np
import torch
import torch.nn.functional as F

from train_common import CFG, OUT, TAG, batches, init_params, load_data, report

DEV = torch.device("tpu")
ACT = os.environ.get("ACT", "gelu")     # gelu: F.gelu(approximate="tanh"); relu
ATTN = os.environ.get("ATTN", "sdpa")   # sdpa: F.scaled_dot_product_attention; manual: matmul + softmax;
                                        # splash: torch.tpu.ops.splash_sdpa (Pallas splash kernel);
                                        # manual32: manual with fp32 scores and softmax, like
                                        # jax.nn.dot_product_attention; manualbf16: manual with the
                                        # softmax written out (exp(s - max) / sum) so it stays bf16,
                                        # like jax.nn.softmax on bf16 scores
H, L = CFG["heads"], CFG["layers"]


def sync():
    torch.accelerator.synchronize()


def rms(x, g):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * g


class GPT(torch.nn.Module):
    def __init__(self, params):
        super().__init__()
        self.p = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.from_numpy(v)) for k, v in params.items()})

    def forward(self, batch):
        p = self.p
        idx, tgt = batch[:, :-1], batch[:, 1:]
        B, T = idx.shape
        d = p["tok"].shape[1]
        x = F.embedding(idx, p["tok"]) + p["pos"][:T]
        for l in range(L):
            q, k, v = (rms(x, p[f"l{l}_g1"]) @ p[f"l{l}_wqkv"]).chunk(3, -1)
            q, k, v = (t.reshape(B, T, H, d // H).transpose(1, 2) for t in (q, k, v))
            if ATTN == "manual32":
                s = (q.float() @ k.float().transpose(-1, -2)) * (q.shape[-1] ** -0.5)
                s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=s.device).tril(), float("-inf"))
                a = s.softmax(-1).to(v.dtype) @ v
            elif ATTN == "manual":
                s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
                s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=s.device).tril(), float("-inf"))
                a = s.softmax(-1) @ v
            elif ATTN == "manualbf16":
                s = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
                s = s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=s.device).tril(), float("-inf"))
                e = torch.exp(s - s.amax(-1, keepdim=True))
                a = (e / e.sum(-1, keepdim=True)) @ v
            elif ATTN == "splash":
                a = torch.tpu.ops.splash_sdpa(q, k, v, is_causal=True, scale=q.shape[-1] ** -0.5)
                # splash's real output strides differ from what it reports to Dynamo, so a reshape after a
                # transpose fails under torch.compile; make the transposed tensor contiguous first
            else:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            a = a.transpose(1, 2).contiguous().reshape(B, T, d) if ATTN == "splash" else a.transpose(1, 2).reshape(B, T, d)
            x = x + a @ p[f"l{l}_wo"]
            h = rms(x, p[f"l{l}_g2"]) @ p[f"l{l}_w1"]
            x = x + (torch.relu(h) if ACT == "relu" else F.gelu(h, approximate="tanh")) @ p[f"l{l}_w2"]
        logits = rms(x, p["gf"]) @ p["head"]
        return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), tgt.reshape(-1).long())


def profile(run, trace_dir, n=5):
    try:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if hasattr(torch.profiler.ProfilerActivity, "TPU"):
            acts.append(torch.profiler.ProfilerActivity.TPU)
        with torch.profiler.profile(activities=acts,
                                    on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir)) as prof:
            for i in range(n):
                run(i)
                sync()
                prof.step()
        return True
    except Exception as e:
        return f"profiler failed: {e!r}"[:300]


def main():
    from bench_torch import set_excess_precision
    import torch_tpu  # noqa: F401
    excess = set_excess_precision()
    print("torch", torch.__version__, "mode", MODE, "attn", ATTN, flush=True)
    train, val = load_data()
    N = CFG["steps"]
    tb, vb = batches(train, N, seed=CFG["data_seed"]), batches(val, CFG["eval_batches"], seed=2)
    model = GPT(init_params()).to(DEV, torch.bfloat16 if CFG["dtype"] == "bf16" else torch.float32)
    extra = {"attn": ATTN, "allow_excess_precision": excess}

    if MODE == "trainer":
        topt = torch.tpu.optimizers.AdamW(lr=CFG["lr"], weight_decay=CFG["wd"], beta1=CFG["b1"],
                                          beta2=CFG["b2"], eps=CFG["eps"],
                                          use_bfloat16_moments=CFG["dtype"] == "bf16")
        trainer = torch.tpu.optimizers.SingleTraceTrainer(
            model, topt, compile_fn=lambda gm: torch.compile(gm, backend="tpu", fullgraph=True))
        example = torch.from_numpy(tb[0]).to(DEV)
        t = time.perf_counter()
        train_step = trainer.make_compiled_train_step(example_inputs=example)
        extra["trace_ms"] = (time.perf_counter() - t) * 1e3
        params_now = lambda: trainer.params
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], betas=(CFG["b1"], CFG["b2"]),
                                eps=CFG["eps"], weight_decay=CFG["wd"],
                                # compile: keep the step counter on the TPU, or the compiled graph
                                # gets a CPU tensor ("expected tensor to be on tpu, got cpu").
                                capturable=(MODE == "compile"),
                                fused=True if os.environ.get("ADAMW_FUSED") == "1" else None)
        extra["adamw_fused"] = os.environ.get("ADAMW_FUSED") == "1"
        extra["optim_defaults"] = {k: str(v) for k, v in opt.defaults.items() if k in ("foreach", "fused", "capturable")}

        def eager_step(batch):
            opt.zero_grad(set_to_none=True)
            loss = model(batch)
            loss.backward()
            opt.step()
            return loss.detach()
        if MODE == "compile" and os.environ.get("COMPILED_AUTOGRAD") == "1":
            # PyTorch's compiled autograd: trace loss.backward() into the compiled graph too
            torch._dynamo.config.compiled_autograd = True
        train_step = torch.compile(eager_step, backend="tpu") if MODE == "compile" else eager_step
        params_now = lambda: dict(model.named_parameters())

    losses = []
    opt_level = os.environ.get("EAGER_OPT_LEVEL")   # e.g. O2: compile every eager program at -O2
    extra["eager_opt_level"] = opt_level
    if opt_level:
        _inner = train_step
        def train_step(b):
            with torch.tpu.compiler.custom_compiler_options({"xla_optimization_level": opt_level}):
                return _inner(b)

    PIN = os.environ.get("H2D_PIN") == "1"
    # DEVICE_BATCHES=1: put every batch on the device up front, so the loop has no host->device copy.
    if os.environ.get("DEVICE_BATCHES") == "index":
        # all batches on the device, each step picked with a device index tensor (no view, no clone)
        dev_b = torch.from_numpy(tb).to(DEV)
        idx = torch.arange(len(tb), device=DEV)
        get = lambda i: torch.index_select(dev_b, 0, idx[i:i + 1]).squeeze(0)
    elif os.environ.get("DEVICE_BATCHES") == "1":
        dev_b = torch.from_numpy(tb).to(DEV)
        # clone: a view dev_b[i] has a different storage offset every step, which makes Dynamo
        # (torch.compile, SingleTraceTrainer) recompile each step until it hits the limit.
        get = lambda i: dev_b[i].clone()
    elif os.environ.get("H2D") == "nonblocking":
        # the host-to-device copy issued without waiting (pinned host memory, non_blocking=True)
        get = lambda i: torch.from_numpy(tb[i]).pin_memory().to(DEV, non_blocking=True) if PIN else torch.from_numpy(tb[i]).to(DEV, non_blocking=True)
    else:
        get = lambda i: torch.from_numpy(tb[i]).to(DEV)

    def step(i):
        loss = train_step(get(i))
        losses.append(loss)
        return loss

    t = time.perf_counter()
    step(0)
    sync()
    first_ms = (time.perf_counter() - t) * 1e3
    for i in (1, 2):
        step(i)
        sync()

    host = 0.0
    t0 = time.perf_counter()
    for i in range(3, N):
        t = time.perf_counter()
        loss = step(i)
        host += time.perf_counter() - t
        if i % CFG["log_every"] == 0:
            print(f"step {i} loss {loss.item():.4f}", flush=True)
    sync()
    step_ms = (time.perf_counter() - t0) * 1e3 / (N - 3)
    losses = torch.stack(losses).cpu().tolist()

    trace_dir = os.path.join(OUT, f"trace_train_torch_{MODE}{TAG}")
    import shutil
    shutil.rmtree(trace_dir, ignore_errors=True)   # never read a trace left by an earlier run
    extra["trace_ok"] = profile(lambda i: train_step(get(i)), trace_dir)
    import trace_stats
    tf = trace_stats.find_trace(trace_dir) if extra["trace_ok"] is True else None
    extra["trace_stats"] = trace_stats.stats(tf, 5) if tf else {"error": f"no trace: {extra['trace_ok']}"}
    extra["trace"] = trace_dir

    with torch.no_grad():
        P = params_now()
        vl = [torch.func.functional_call(model, P, (torch.from_numpy(b).to(DEV),)).item() for b in vb]
    # trainer: tracing (make_compiled_train_step) happens before the first call; count it, as JAX's
    # first call includes its trace.
    first_total = first_ms + extra.get("trace_ms", 0.0)
    extra["first_call_ms"] = first_ms
    report(f"torch_{MODE}", losses, np.mean(vl), first_total, step_ms, host * 1e3 / (N - 3), extra)


if __name__ == "__main__":
    main()
