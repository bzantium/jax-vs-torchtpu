"""Summarize profiler traces (JAX trace.json.gz or torch .pt.trace.json). Standard library only.

Usage: python trace_stats.py STEPS TRACE_DIR [TRACE_DIR ...]   (STEPS = profiled calls per trace)

Per trace, from the device "XLA Modules" timeline:
  modules/step   : compiled XLA programs launched per step
  device ms/step : union of module run time (device busy)
  span ms/step   : first module start to last module end (wall time on the device timeline)
  busy %         : device ms / span ms
  idle gaps      : gaps between modules (count and total), i.e. the TPU waiting on the host
"""
import collections
import glob
import gzip
import json
import os
import sys


def load(path):
    d = json.load(gzip.open(path) if path.endswith(".gz") else open(path))
    return d["traceEvents"] if isinstance(d, dict) else d


def find_trace(d):
    fs = glob.glob(os.path.join(d, "**", "*.trace.json*"), recursive=True)
    fs = [f for f in fs if f.endswith((".json", ".json.gz"))]
    return max(fs, key=os.path.getmtime) if fs else None


def stats(path, steps):
    ev = load(path)
    pn, tn = {}, {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pn[e["pid"]] = e["args"]["name"]
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tn[(e["pid"], e["tid"])] = e["args"]["name"]
    mods = [e for e in ev if e.get("ph") == "X" and "TPU" in str(pn.get(e["pid"], ""))
            and tn.get((e["pid"], e["tid"])) == "XLA Modules"]
    host_ops = sum(1 for e in ev if e.get("ph") == "X" and e.get("cat") == "cpu_op")
    if not mods:
        return {"error": "no XLA Modules events"}
    mods.sort(key=lambda e: e["ts"])
    busy, gaps, end = 0.0, [], None
    for e in mods:
        s, t = e["ts"], e["ts"] + e.get("dur", 0)
        if end is None or s >= end:
            if end is not None:
                gaps.append(s - end)
            busy += t - s
            end = t
        elif t > end:
            busy += t - end
            end = t
    span = end - mods[0]["ts"]
    per = collections.defaultdict(lambda: [0, 0.0])
    for e in mods:
        name = e["name"].split("(")[0]
        per[name][0] += 1
        per[name][1] += e.get("dur", 0)
    top = sorted(per.items(), key=lambda kv: -kv[1][1])[:6]
    return {
        "modules_per_step": len(mods) / steps,
        "unique_modules": len(per),
        "device_ms_per_step": busy / 1e3 / steps,
        "span_ms_per_step": span / 1e3 / steps,
        "busy_pct": 100 * busy / span if span else 0,
        "gaps_per_step": len(gaps) / steps,
        "gap_ms_per_step": sum(gaps) / 1e3 / steps,
        "host_ops_per_step": host_ops / steps if host_ops else None,
        "top_modules": [(n, c // steps if c >= steps else c, round(t / 1e3 / steps, 3)) for n, (c, t) in top],
    }


if __name__ == "__main__":
    steps = int(sys.argv[1])
    out = {}
    for d in sys.argv[2:]:
        f = find_trace(d)
        out[os.path.relpath(d)] = stats(f, steps) if f else {"error": "no trace file"}
    for k, v in out.items():
        print(f"## {k}")
        for kk, vv in v.items():
            if kk == "top_modules":
                print("   top (name, per step, ms/step):")
                for t in vv:
                    print("     ", t)
            else:
                print(f"   {kk}: {vv:.3f}" if isinstance(vv, float) else f"   {kk}: {vv}")
    json.dump(out, open(os.environ.get("STATS_OUT", "/dev/null"), "w"), indent=1)
