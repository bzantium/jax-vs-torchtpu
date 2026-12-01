"""Tables from the MLP deep dive. Usage: python mlp_report.py results_mlp/   (prints markdown)"""
import glob
import json
import os
import sys

d = sys.argv[1]
R = {}
for f in glob.glob(os.path.join(d, "mlp_*.json")):
    fw = "jax" if f.endswith("mlp_jax.json") else "torch"
    for k, v in json.load(open(f)).items():
        mode, wl, n = k.split("/")
        R[(f"{fw}:{mode}" if fw == "jax" else mode, wl, int(n))] = v
modes = [m for m in ["jax:jit", "jax:eager", "trainer", "compile", "fuse", "strict"] if any(k[0] == m for k in R)]
Ns = sorted({k[2] for k in R})


def table(wl, field, fmt, title):
    ms = [m for m in modes if (m, wl, Ns[0]) in R]
    print(f"\n**{title}** ({wl})\n")
    print("| N tokens | " + " | ".join(ms) + " |")
    print("|---" * (len(ms) + 1) + "|")
    for n in Ns:
        row = []
        for m in ms:
            v = R.get((m, wl, n), {})
            x = v.get(field) if isinstance(v, dict) else None
            if callable(fmt):
                row.append(fmt(v) if v and "error" not in v else ("err" if v else ""))
            else:
                row.append(format(x, fmt) if isinstance(x, (int, float)) else ("err" if "error" in v else ""))
        print(f"| {n} | " + " | ".join(row) + " |")


for wl in ["fwd", "train"]:
    table(wl, "ms", ".3f", "median ms")
    table(wl, None, lambda v: f"{v['tflops']:.1f} ({v['pct_of_roofline']:.0f}%)", "TFLOP/s (% of roofline time)")
    table(wl, None, lambda v: f"{v['host_ms']:.2f} / {v['ms']:.2f}", "host ms until call returns / total ms")
    table(wl, "first_ms", ".0f", "first call ms (trace + compile)")
    table(wl, None, lambda v: f"{v['peak_mem_bytes'] / 2**20:.0f}" if v.get("peak_mem_bytes") else "n/a", "peak device MiB")

print("\n**Traces** (per step: modules, device ms, span ms, busy %, idle gap ms)\n")
print("| mode | workload | N | modules | device ms | span ms | busy | gaps ms | top module |")
print("|---|---|---|---|---|---|---|---|---|")
for (m, wl, n), v in sorted(R.items(), key=lambda kv: (kv[0][1], kv[0][2], modes.index(kv[0][0]))):
    t = v.get("trace_stats") if isinstance(v, dict) else None
    if not t:
        continue
    if "error" in t:
        print(f"| {m} | {wl} | {n} | {t['error'][:60]} |||||")
        continue
    top = t["top_modules"][0] if t.get("top_modules") else ["", 0, 0]
    print(f"| {m} | {wl} | {n} | {t['modules_per_step']:.0f} | {t['device_ms_per_step']:.3f} | {t['span_ms_per_step']:.3f} | "
          f"{t['busy_pct']:.0f}% | {t['gap_ms_per_step']:.3f} | {top[0][:40]} |")

print("\n**fwd error vs float64** (N=1024): " + ", ".join(
    f"{m} {R[(m, 'fwd', 1024)]['rel_err_vs_f64']:.2e}" for m in modes if R.get((m, "fwd", 1024), {}).get("rel_err_vs_f64") is not None))
j = R.get(("jax:jit", "fwd", Ns[-1]), {})
if j.get("xla_bytes"):
    print(f"\nXLA cost analysis (JAX jit, fwd, N={Ns[-1]}): {j['xla_flops']/1e9:.1f} GFLOP, {j['xla_bytes']/2**20:.0f} MiB accessed")
