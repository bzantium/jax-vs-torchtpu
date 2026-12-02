"""Compare the parity files written by bench/parity_{jax,torch}.py. numpy only.
Usage: python analysis/parity.py results/raw/<run>/parity   -> writes parity_summary.json there.

For each TorchTPU mode against JAX:
  loss_abs_diff            |loss_torch - loss_jax| at step 0 (fp32, precision highest)
  grad_rel_max / _median   per parameter max|g_t - g_j| / max|g_j|, then max / median over parameters
  adamw_rel_max            same for parameters after 3 torch.optim.AdamW steps on fixed gradients
  tpu_adamw_rel_max        same for torch.tpu.optimizers.AdamW (trainer file only)
"""
import glob
import json
import os
import statistics
import sys

import numpy as np


def rel(a, b):
    d = np.abs(a.astype(np.float64) - b.astype(np.float64)).max()
    s = np.abs(b.astype(np.float64)).max()
    return float(d / s) if s else float(d)


def compare(t, j, prefix):
    keys = [k for k in j.files if k.startswith(prefix + "/")]
    keys = [k for k in keys if k in t.files]
    if not keys:
        return None
    r = {k.split("/", 1)[1]: rel(t[k], j[k]) for k in keys}
    worst = max(r, key=r.get)
    return {"rel_max": r[worst], "rel_median": statistics.median(r.values()), "worst_param": worst, "n": len(r)}


def main(d):
    j = np.load(os.path.join(d, "parity_jax.npz"))
    out = {"jax_loss": float(j["loss"])}
    for f in sorted(glob.glob(os.path.join(d, "parity_torch_*.npz"))):
        mode = os.path.basename(f)[len("parity_torch_"):-4]
        t = np.load(f)
        out[mode] = {"loss": float(t["loss"]), "loss_abs_diff": abs(float(t["loss"]) - float(j["loss"])),
                     "grad": compare(t, j, "grad"), "adamw": compare(t, j, "adamw")}
        if any(k.startswith("tpu_adamw/") for k in t.files):
            tt = {k.replace("tpu_adamw/", "adamw/"): t[k] for k in t.files if k.startswith("tpu_adamw/")}
            np.savez(os.path.join(d, "_tmp_tpu_adamw.npz"), **tt)
            out[mode]["tpu_adamw"] = compare(np.load(os.path.join(d, "_tmp_tpu_adamw.npz")), j, "adamw")
            os.remove(os.path.join(d, "_tmp_tpu_adamw.npz"))
    # provenance of every input (bench/parity_*.py write <name>.meta.json next to each npz)
    out["_meta"] = {os.path.basename(f)[:-len(".meta.json")]: json.load(open(f))["_meta"]
                    for f in sorted(glob.glob(os.path.join(d, "parity_*.meta.json")))}
    json.dump(out, open(os.path.join(d, "parity_summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
