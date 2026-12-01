"""Summarize profiler traces (JAX trace.json.gz or torch .pt.trace.json). Standard library only.

Usage: python trace_stats.py STEPS TRACE_DIR [TRACE_DIR ...]   (STEPS = profiled calls per trace)

Both benchmark sides profile STEPS calls with a sync after each, so the device "XLA Modules"
timeline is STEPS groups of modules. Per trace:
  modules_per_step   : compiled XLA programs launched per step
  device_ms_per_step : union of module run time (device busy), per step
  step_span_ms       : first module start to last module end within a step, mean over steps
  busy_pct           : device time / step span (within-step only, so host syncs between steps
                       don't count as idle)
  gaps_in_step_ms    : idle time between modules inside a step, per step
  gap_between_ms     : idle time between the last module of one step and the first of the next
                       (host sync, Python, input copies), mean
Steps are found by splitting the module list into STEPS equal groups, which needs every step to
launch the same number of modules; otherwise "uneven_steps" is set and the split falls back to the
STEPS-1 largest gaps.
"""
import collections
import glob
import gzip
import json
import os
import sys


def load(path):
    with (gzip.open(path) if path.endswith(".gz") else open(path)) as f:
        d = json.load(f)
    return d["traceEvents"] if isinstance(d, dict) else d


def find_trace(d):
    fs = glob.glob(os.path.join(d, "**", "*.trace.json*"), recursive=True)
    fs = [f for f in fs if f.endswith((".json", ".json.gz"))]
    return max(fs, key=os.path.getmtime) if fs else None


def device_modules(ev):
    pn, tn = {}, {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pn[e["pid"]] = e["args"]["name"]
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tn[(e["pid"], e["tid"])] = e["args"]["name"]
    mods = [e for e in ev if e.get("ph") == "X" and "TPU" in str(pn.get(e["pid"], ""))
            and tn.get((e["pid"], e["tid"])) == "XLA Modules"]
    return sorted(mods, key=lambda e: e["ts"])


def busy_and_gaps(mods):
    """Union of [ts, ts+dur) intervals and the gaps between them, in us."""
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
    return busy, gaps, end


def split_steps(mods, steps):
    if len(mods) % steps == 0:
        per = len(mods) // steps
        return [mods[i * per:(i + 1) * per] for i in range(steps)], False
    # Uneven: cut at the steps-1 largest gaps between consecutive modules.
    ends = [e["ts"] + e.get("dur", 0) for e in mods]
    gaps = sorted(range(1, len(mods)), key=lambda i: mods[i]["ts"] - ends[i - 1], reverse=True)[:steps - 1]
    cuts = [0] + sorted(gaps) + [len(mods)]
    return [mods[cuts[i]:cuts[i + 1]] for i in range(len(cuts) - 1)], True


def stats(path, steps):
    mods = device_modules(load(path))
    if not mods:
        return {"error": "no XLA Modules events"}
    groups, uneven = split_steps(mods, steps)
    dev, span, gin = [], [], []
    for g in groups:
        b, gaps, end = busy_and_gaps(g)
        dev.append(b)
        span.append(end - g[0]["ts"])
        gin.append(sum(gaps))
    between = []
    for a, b in zip(groups, groups[1:]):
        last_end = max(e["ts"] + e.get("dur", 0) for e in a)
        between.append(b[0]["ts"] - last_end)
    per = collections.defaultdict(lambda: [0, 0.0])
    for e in mods:
        name = e["name"].split("(")[0]
        per[name][0] += 1
        per[name][1] += e.get("dur", 0)
    top = sorted(per.items(), key=lambda kv: -kv[1][1])[:6]
    n = len(groups)
    return {
        "steps": n,
        "uneven_steps": uneven,
        "modules_per_step": len(mods) / n,
        "unique_modules": len(per),
        "device_ms_per_step": sum(dev) / 1e3 / n,
        "step_span_ms": sum(span) / 1e3 / n,
        "busy_pct": 100 * sum(dev) / sum(span) if sum(span) else 100.0,
        "gaps_in_step_ms": sum(gin) / 1e3 / n,
        "gap_between_ms": sum(between) / 1e3 / len(between) if between else None,
        # (module name, launches per step, device ms per step)
        "top_modules": [(nm, c / n, round(t / 1e3 / n, 4)) for nm, (c, t) in top],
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
    if os.environ.get("STATS_OUT"):
        json.dump(out, open(os.environ["STATS_OUT"], "w"), indent=1)
