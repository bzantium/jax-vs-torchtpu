"""Known issue check: torch.tpu.optimizers.Sgd inside SingleTraceTrainer. Prints OK or the error and
exits 0 / 1. On TorchTPU 0.2.0 it lowered to aten._fused_sgd_, which aot_autograd rejected."""
import sys

import torch
import torch_tpu  # noqa: F401

dev = torch.device("tpu")
model = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128)).to(dev)
x = torch.randn(64, 128, device=dev)
try:
    tr = torch.tpu.optimizers.SingleTraceTrainer(
        model, torch.tpu.optimizers.Sgd(lr=1e-3),
        compile_fn=lambda gm: torch.compile(gm, backend="tpu", fullgraph=True),
        compute_loss_fn=lambda m, args, kwargs: m(*args).float().pow(2).mean())
    step = tr.make_compiled_train_step(example_inputs=x)
    for _ in range(3):
        loss = step(x)
    torch.accelerator.synchronize()
    print("OK loss", float(loss))
except Exception as e:  # noqa: BLE001
    print("ERROR", type(e).__name__, str(e)[:2000])
    sys.exit(1)
