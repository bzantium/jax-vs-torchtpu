"""Extract the XLA-program timeline of the E6 block profiles into results/timeline_block.json.

Usage: python analysis/timeline.py results/raw/<run>/bench [STEPS_SHOWN]

For each mode, the device "XLA Modules" spans of the first STEPS_SHOWN (default 2) profiled steps,
in ms from the first program, plus step start times and programs per step. Standard library only
(uses bench/trace_stats.py), so it also runs on the TPU host next to the traces.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import trace_stats  # noqa: E402

DIRS = {"JAX jit": "trace_jax_block", "torch.compile": "trace_torch_compile_block",
        "torch fuse": "trace_torch_fuse_block", "torch strict": "trace_torch_strict_block"}


def main(bench, shown=2, steps=5, out=None):
    res = {}
    for name, d in DIRS.items():
        f = trace_stats.find_trace(os.path.join(bench, d))
        if not f:
            continue
        mods = trace_stats.device_modules(trace_stats.load(f))
        if not mods:   # e.g. a host-only trace
            continue
        groups, uneven = trace_stats.split_steps(mods, steps)
        groups = groups[:shown]
        t0 = groups[0][0]["ts"]
        res[name] = {
            "programs": [[(e["ts"] - t0) / 1e3, (e["ts"] + e.get("dur", 0) - t0) / 1e3] for g in groups for e in g],
            "step_starts": [(g[0]["ts"] - t0) / 1e3 for g in groups],
            "programs_per_step": len(mods) / steps,
            "uneven_steps": uneven,
        }
    out = out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "timeline_block.json")
    json.dump(res, open(out, "w"))
    print("wrote", out, {k: (len(v["programs"]), v["programs_per_step"]) for k, v in res.items()})


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
