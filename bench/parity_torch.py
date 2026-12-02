"""Numerical parity, TorchTPU side (see parity_jax.py). Usage: MODE=strict|fuse|compile|trainer python parity_torch.py
Gradients come from the mode under test. The AdamW check runs torch.optim.AdamW (eager) and, in
trainer mode, torch.tpu.optimizers.AdamW (use_bfloat16_moments=False) on the same fixed gradients."""
import json
import os

os.environ.setdefault("DTYPE", "fp32")
from common import cold_compile_cache, meta  # noqa: E402  (before torch is imported)
cold_compile_cache()
import train_torch as T   # reads MODE and sets the eager mode; must come before `import torch`,
                          # which autoloads torch_tpu and fixes the eager mode for the process
import numpy as np
import torch
from train_common import CFG, OUT, batches, fixed_grads, init_params, load_data

MODE = T.MODE


def main():
    import torch_tpu  # noqa: F401
    torch.set_float32_matmul_precision("highest")
    train, _ = load_data()
    batch = torch.from_numpy(batches(train, 1, seed=CFG["data_seed"])[0]).to(T.DEV)
    p0 = init_params()
    model = T.GPT(p0).to(T.DEV, torch.float32)
    out = {}
    if MODE == "trainer":
        tr = torch.tpu.optimizers.SingleTraceTrainer(
            model, None, compile_fn=lambda gm: torch.compile(gm, backend="tpu", fullgraph=True))
        step = tr.make_compiled_train_step(example_inputs=batch)
        loss = step(batch)
    else:
        f = torch.compile(model, backend="tpu") if MODE == "compile" else model
        loss = f(batch)
        loss.backward()
    out["loss"] = np.float64(loss.item())
    for name, prm in model.named_parameters():
        out[f"grad/{name.split('.', 1)[1]}"] = prm.grad.detach().cpu().numpy()

    G = fixed_grads(p0)
    # torch.optim.AdamW, eager, on the same fixed gradients
    m2 = T.GPT(p0).to(T.DEV, torch.float32)
    opt = torch.optim.AdamW(m2.parameters(), lr=CFG["lr"], betas=(CFG["b1"], CFG["b2"]), eps=CFG["eps"],
                            weight_decay=CFG["wd"])
    for _ in range(3):
        for name, prm in m2.named_parameters():
            prm.grad = torch.from_numpy(G[name.split(".", 1)[1]]).to(T.DEV)
        opt.step()
    out.update({f"adamw/{n.split('.', 1)[1]}": v.detach().cpu().numpy() for n, v in m2.named_parameters()})
    if MODE == "trainer":
        topt = torch.tpu.optimizers.AdamW(lr=CFG["lr"], weight_decay=CFG["wd"], beta1=CFG["b1"], beta2=CFG["b2"],
                                          eps=CFG["eps"], use_bfloat16_moments=False)
        pg = topt.init_param_group({k: torch.from_numpy(v).to(T.DEV) for k, v in p0.items()})
        Gd = {k: torch.from_numpy(v).to(T.DEV) for k, v in G.items()}
        for _ in range(3):
            pg = topt.step(pg, Gd)
        out.update({f"tpu_adamw/{k}": v.detach().cpu().numpy() for k, v in pg.params.items()})
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, f"parity_torch_{MODE}.npz"), **out)
    json.dump({"_meta": meta()}, open(os.path.join(OUT, f"parity_torch_{MODE}.meta.json"), "w"), indent=1)
    print("parity_torch", MODE, "loss", out["loss"])


if __name__ == "__main__":
    main()
