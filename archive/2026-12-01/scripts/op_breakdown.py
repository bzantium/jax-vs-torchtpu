"""Where the time goes inside a profile: device XLA ops per step, and host CPU ops per step.

Usage: python analysis/op_breakdown.py STEPS TRACE_DIR [TRACE_DIR ...]  (standard library only)

Device: events on the TPU "XLA Ops" line, grouped by op category (the HLO op name without its
numeric suffix, e.g. "fusion", "convolution_add_fusion", "scaled_dot_product_cudnn_attention"),
ms per step and share of device time. Host: torch.profiler "cpu_op" events (top level only) or
JAX host events, ms per step. Writes OP_OUT (JSON) if set.
"""
import collections
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench"))
import trace_stats  # noqa: E402


def category(name):
    n = name.split(" = ")[0].lstrip("%") if " = " in name else name
    n = n.split("(")[0].strip()
    return re.sub(r"[.\d]+$", "", n)


def breakdown(path, steps, top=12):
    ev = trace_stats.load(path)
    pn = {e["pid"]: e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "process_name"}
    tn = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e.get("ph") == "M" and e.get("name") == "thread_name"}
    dev = collections.Counter()
    host = collections.Counter()
    for e in ev:
        if e.get("ph") != "X":
            continue
        proc, thr = str(pn.get(e["pid"], "")), tn.get((e["pid"], e["tid"]), "")
        if "TPU" in proc and thr == "XLA Ops":
            dev[category(e["name"])] += e.get("dur", 0)
        elif e.get("cat") == "cpu_op" or ("TPU" not in proc and "python" not in str(e.get("cat", "")).lower()
                                          and proc.startswith("/host")):
            host[e["name"][:60]] += e.get("dur", 0)
    tot = sum(dev.values()) or 1
    return {
        "device_ops_ms_per_step": [(k, round(v / 1e3 / steps, 3), round(100 * v / tot, 1)) for k, v in dev.most_common(top)],
        "device_total_ms_per_step": round(tot / 1e3 / steps, 3),
        "host_top_ms_per_step": [(k, round(v / 1e3 / steps, 3)) for k, v in host.most_common(top)],
    }


if __name__ == "__main__":
    steps = int(sys.argv[1])
    out = {}
    for d in sys.argv[2:]:
        f = trace_stats.find_trace(d)
        out[os.path.basename(d.rstrip("/"))] = breakdown(f, steps) if f else {"error": "no trace"}
    for k, v in out.items():
        print("##", k, "device ms/step", v.get("device_total_ms_per_step"))
        for row in v.get("device_ops_ms_per_step", []):
            print("   dev ", row)
        for row in v.get("host_top_ms_per_step", [])[:8]:
            print("   host", row)
    if os.environ.get("OP_OUT"):
        json.dump(out, open(os.environ["OP_OUT"], "w"), indent=1)
