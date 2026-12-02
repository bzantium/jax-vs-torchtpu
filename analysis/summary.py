"""Build results/*.tsv from a run's raw JSON, and refresh the AUTO tables in docs/results.md.

Usage: python analysis/summary.py results/raw/<RUN>

Every number in docs/results.md between AUTO markers comes from these TSVs; nothing is typed by hand.
"""
import csv
import glob
import json
import os
import re
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def fw_mode(name):
    """'jax_...' -> 'JAX jit'-style label parts; torch files are torch_<mode>_..."""
    return ("jax", None) if name.startswith("jax") else ("torch", name.split("_")[1])


def tr(t, key, nd=3):
    v = (t or {}).get(key)
    return round(v, nd) if isinstance(v, (int, float)) else ""


WROTE = []


def write(name, header, rows):
    """Write results/<name>; an empty table never replaces a non-empty one (a run without that
    stage leaves the committed TSV alone)."""
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, name)
    if not rows and os.path.exists(path) and sum(1 for _ in open(path)) > 1:
        print(f"kept {name}: no rows in this run")
        return rows
    WROTE.append(f"{name} ({len(rows)} rows)")
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return rows


def label(fw, mode):
    return {"jit": "JAX jit", "plain": "JAX eager", "eager": "JAX eager (disable_jit)",
            "strict": "torch strict", "fuse": "torch fuse", "compile": "torch.compile",
            "trainer": "torch trainer"}.get(mode, f"{fw} {mode}")


# ------------------------------------------------------------------------ micro benchmarks
def micro(raw):
    b = os.path.join(raw, "bench")
    out = {}
    # E1 chain
    rows = []
    j = load(os.path.join(b, "jax_chain.json")) or {}
    jd = load(os.path.join(b, "jax_disable_jit", "jax_chain.json")) or {}
    for key, r in j.items():
        if key.startswith("_"):
            continue
        var, size = key.split("/")
        rows.append([var, size, "JAX jit", tr(r, "jit_first_ms", 1), tr(r, "jit_ms"), tr(r, "jit_ms_pipe"),
                     tr(r.get("trace_jit"), "modules_per_step", 1), tr(r.get("trace_jit"), "device_ms_per_step")])
        rows.append([var, size, "JAX eager", "", tr(r, "eager_ms"), tr(r, "eager_ms_pipe"),
                     tr(r.get("trace_eager"), "modules_per_step", 1), tr(r.get("trace_eager"), "device_ms_per_step")])
        if key in jd:
            rows.append([var, size, "JAX eager (disable_jit)", "", tr(jd[key], "eager_ms"), tr(jd[key], "eager_ms_pipe"), "", ""])
    for m in ["strict", "fuse", "compile"]:
        for src, lab in [(os.path.join(b, f"torch_{m}_chain.json"), label("torch", m)),
                         (os.path.join(b, "fuse_detect0", f"torch_{m}_chain.json"), "torch fuse, repeated-op heuristic off")]:
            d = load(src) or {}
            for key, r in d.items():
                if key.startswith("_") or not isinstance(r, dict) or "ms" not in r:
                    continue
                var, size = key.split("/")
                rows.append([var, size, lab, tr(r, "first_ms", 1), tr(r, "ms"), tr(r, "ms_pipe"),
                             tr(r.get("trace"), "modules_per_step", 1), tr(r.get("trace"), "device_ms_per_step")])
    out["chain"] = write("chain.tsv", ["variant", "size", "framework", "first_ms", "ms", "ms_pipe", "modules_per_call", "device_ms"], rows)

    # E2 matmul and E3 precision, median over the main run and rep2/rep3
    reps = [b] + sorted(glob.glob(os.path.join(b, "rep*")))
    rows, prow = [], []
    for fw, m, fname in [("jax", "jit", "jax")] + [("torch", m, f"torch_{m}") for m in ["strict", "fuse", "compile"]]:
        mm = [load(os.path.join(r, f"{fname}_matmul.json")) for r in reps]
        mm = [x for x in mm if x and "error" not in x]
        if mm:
            for n in [k for k in mm[0] if not k.startswith("_")]:
                tf = [x[n]["tflops"] for x in mm if n in x]
                tp = [x[n]["tflops_pipe"] for x in mm if n in x and "tflops_pipe" in x[n]]
                # DeferAndFuse merges queued identical matmuls into one deferred region and computes
                # fewer of them (above-peak TFLOP/s), so its queued number is not a measurement.
                pipe = "" if (m == "fuse" or not tp) else round(st.median(tp), 1)
                rows.append([n, label(fw, m), round(st.median(tf), 1), round(min(tf), 1), round(max(tf), 1),
                             pipe, len(tf)])
        pr = [load(os.path.join(r, f"{fname}_precision.json")) for r in reps]
        pr = [x for x in pr if x and "error" not in x]
        if pr:
            for p in [k for k in pr[0] if not k.startswith("_")]:
                ms = [x[p]["ms"] for x in pr if p in x]
                prow.append([label(fw, m), p, round(st.median(ms), 3), round(min(ms), 3), round(max(ms), 3),
                             f"{pr[0][p]['rel_max_err']:.2e}", len(ms)])
    out["matmul"] = write("matmul.tsv", ["n", "framework", "tflops_median", "tflops_min", "tflops_max", "tflops_pipe", "runs"], rows)
    out["precision"] = write("precision.tsv", ["framework", "precision", "ms_median", "ms_min", "ms_max", "rel_max_err", "runs"], prow)

    # E4 fusion, E5 recompile, E6 block, E7 sync
    rows, rrow, brow, srow = [], [], [], []
    j = load(os.path.join(b, "jax_fusion.json")) or {}
    if j:
        rows.append(["JAX jit", tr(j, "jit_first_ms", 1), tr(j, "jit_ms"), tr(j, "jit_ms_pipe"),
                     tr(j.get("trace_jit"), "modules_per_step", 1), tr(j.get("trace_jit"), "device_ms_per_step")])
        rows.append(["JAX eager", "", tr(j, "eager_ms"), tr(j, "eager_ms_pipe"),
                     tr(j.get("trace_eager"), "modules_per_step", 1), tr(j.get("trace_eager"), "device_ms_per_step")])
    for m in ["strict", "fuse", "compile"]:
        d = load(os.path.join(b, f"torch_{m}_fusion.json")) or {}
        if "ms" in d:
            rows.append([label("torch", m), tr(d, "first_ms", 1), tr(d, "ms"), tr(d, "ms_pipe"),
                         tr(d.get("trace"), "modules_per_step", 1), tr(d.get("trace"), "device_ms_per_step")])
    lay = os.path.join(raw, "layout")   # scripts/run_layout.sh
    for src, lab in [(os.path.join(lay, "out_in", "jax_fusion.json"), "JAX jit, weights (out, in)")] + \
                    [(os.path.join(lay, "in_out", f"torch_{m}_fusion.json"), f"{label('torch', m)}, weights (in, out)")
                     for m in ["strict", "fuse", "compile"]]:
        d = load(src) or {}
        if "jit_ms" in d:
            rows.append([lab, tr(d, "jit_first_ms", 1), tr(d, "jit_ms"), tr(d, "jit_ms_pipe"),
                         tr(d.get("trace_jit"), "modules_per_step", 1), tr(d.get("trace_jit"), "device_ms_per_step")])
        elif "ms" in d:
            rows.append([lab, tr(d, "first_ms", 1), tr(d, "ms"), tr(d, "ms_pipe"),
                         tr(d.get("trace"), "modules_per_step", 1), tr(d.get("trace"), "device_ms_per_step")])
    out["fusion"] = write("fusion.tsv", ["framework", "first_ms", "ms", "ms_pipe", "modules_per_call", "device_ms"], rows)
    # activation x weight layout (run_layout.sh): device ms of the one-program MLP forward
    lrows = []
    def dev(d):
        t = (d or {}).get("trace_jit") or (d or {}).get("trace") or {}
        return tr(t, "device_ms_per_step")
    for act, sub in [("gelu (tanh form in JAX)", None), ("gelu_sigmoid (exp/divide form)", "act_gelu_sigmoid"),
                     ("relu", "act_relu")]:
        for fw, name in [("JAX jit", "jax_fusion.json"), (label("torch", "fuse"), "torch_fuse_fusion.json"),
                         (label("torch", "compile"), "torch_compile_fusion.json")]:
            if sub is None:
                oi = load(os.path.join(lay, "out_in", name)) if fw == "JAX jit" else load(os.path.join(b, name))
                io = load(os.path.join(b, name)) if fw == "JAX jit" else load(os.path.join(lay, "in_out", name))
            else:
                oi, io = load(os.path.join(lay, f"{sub}_out_in", name)), load(os.path.join(lay, f"{sub}_in_out", name))
            if oi or io:
                lrows.append([act, fw, dev(oi), dev(io)])
    out["layout"] = write("layout.tsv", ["activation", "framework", "device_ms_out_in", "device_ms_in_out"], lrows)
    for src, lab in [(os.path.join(b, "jax_recompile.json"), "JAX jit")] + \
                    [(os.path.join(b, f"torch_{m}_recompile.json"), label("torch", m)) for m in ["strict", "fuse", "compile"]] + \
                    [(os.path.join(b, "recompile64", "torch_compile_recompile.json"), "torch.compile, recompile_limit 64")]:
        d = load(src) or {}
        if "first_pass_ms" in d:
            rrow.append([lab, d["shapes"], round(d["first_pass_ms"]), round(d["second_pass_ms"], 2)])
    out["recompile"] = write("recompile.tsv", ["framework", "shapes", "first_pass_ms", "second_pass_ms"], rrow)
    blocks = [(os.path.join(b, "jax_block.json"), "JAX jit", "jax.nn.dot_product_attention"),
              (os.path.join(b, "jax_block_splash.json"), "JAX jit", "splash")]
    for m in ["strict", "fuse", "compile"]:
        blocks += [(os.path.join(b, f"torch_{m}_block.json"), label("torch", m), "sdpa"),
                   (os.path.join(b, f"torch_{m}_block_manualattn.json"), label("torch", m), "manual"),
                   (os.path.join(b, f"torch_{m}_block_splashattn.json"), label("torch", m), "splash")]
    blocks += [(os.path.join(b, "fuse_detect0", "torch_fuse_block.json"), "torch fuse, repeated-op heuristic off", "sdpa")]
    for src, lab, attn in blocks:
        d = load(src) or {}
        if "step_ms" not in d:
            continue
        t = d.get("trace") or {}
        brow.append([lab, attn, tr(d, "first_ms", 0), tr(d, "step_ms"), tr(d, "step_ms_pipe"), tr(t, "modules_per_step", 1),
                     tr(t, "device_ms_per_step"), tr(t, "step_span_ms"), tr(t, "busy_pct", 1), tr(t, "gaps_in_step_ms"),
                     tr(t, "gap_between_ms")])
    out["block"] = write("block.tsv", ["framework", "attention", "first_ms", "step_ms", "step_ms_pipe", "modules_per_step",
                                       "device_ms", "step_span_ms", "busy_pct", "gaps_in_step_ms", "gap_between_ms"], brow)
    for src, lab in [(os.path.join(b, "jax_sync.json"), "JAX jit")] + \
                    [(os.path.join(b, f"torch_{m}_sync.json"), label("torch", m)) for m in ["strict", "fuse", "compile"]] + \
                    [(os.path.join(b, "fuse_detect0", "torch_fuse_sync.json"), "torch fuse, repeated-op heuristic off")]:
        d = load(src) or {}
        if "10_steps_no_read_ms" in d:
            srow.append([lab, round(d["10_steps_no_read_ms"], 3), round(d["10_steps_read_each_ms"], 3)])
    out["sync"] = write("sync.tsv", ["framework", "10_steps_no_read_ms", "10_steps_read_each_ms"], srow)
    return out


# ------------------------------------------------------------------------ MLP sweep
def mlp_peaks(raw):
    """Peak memory from the mlp_mem re-run (read before queued calls), keyed (label, wl, n)."""
    out = {}
    for f in glob.glob(os.path.join(raw, "mlp_mem", "mlp_*.json")):
        d = load(f) or {}
        fw = "jax" if os.path.basename(f).startswith("mlp_jax") else "torch"
        for k, r in d.items():
            if not k.startswith("_") and isinstance(r, dict) and r.get("peak_mem_bytes"):
                mode, wl, n = k.split("/")
                xm = r.get("xla_mem") or {}
                plan = (xm.get("argument_size_in_bytes", 0) + xm.get("output_size_in_bytes", 0)
                        + xm.get("temp_size_in_bytes", 0) - xm.get("alias_size_in_bytes", 0)) if xm else None
                out[(label(fw, mode), wl, int(n))] = (r["peak_mem_bytes"], plan)
    return out


def mlp(raw, sub="mlp", out="mlp.tsv"):
    rows = []
    peaks = mlp_peaks(raw) if sub == "mlp" else {}
    for f in sorted(glob.glob(os.path.join(raw, sub, "mlp_*.json"))):
        d = load(f) or {}
        fw = "jax" if os.path.basename(f).startswith("mlp_jax") else "torch"
        for k, r in d.items():
            if k.startswith("_") or not isinstance(r, dict):
                continue
            mode, wl, n = k.split("/")
            if "error" in r:
                rows.append([label(fw, mode), wl, int(n)] + ["err"] + [""] * 15)  # 19 columns, as the header
                continue
            t = r.get("trace_stats") or {}
            rows.append([label(fw, mode), wl, int(n), tr(r, "ms"), tr(r, "p10"), tr(r, "p90"), tr(r, "ms_pipe"),
                         tr(r, "host_ms"), tr(r, "first_ms", 0), tr(r, "tflops", 1), tr(r, "tflops_pipe", 1),
                         tr(r, "pct_of_roofline", 1), tr(r, "intensity", 0),
                         (round(peaks[(label(fw, mode), wl, int(n))][0] / 2**20)
                          if (label(fw, mode), wl, int(n)) in peaks else ""),
                         (round(peaks[(label(fw, mode), wl, int(n))][1] / 2**20)
                          if peaks.get((label(fw, mode), wl, int(n)), (0, None))[1] else ""),
                         tr(t, "modules_per_step", 1), tr(t, "device_ms_per_step"), tr(t, "busy_pct", 1),
                         f"{r['rel_err_vs_f64']:.2e}" if r.get("rel_err_vs_f64") is not None else ""])
    order = ["JAX jit", "torch trainer", "torch.compile", "torch fuse", "torch strict", "JAX eager"]
    rows.sort(key=lambda r: (r[1], r[2], order.index(r[0]) if r[0] in order else 99))
    return write(out, ["framework", "workload", "tokens", "ms", "p10", "p90", "ms_pipe", "host_ms", "first_ms",
                             "tflops", "tflops_pipe", "pct_of_roofline", "intensity_upper", "peak_mib", "xla_plan_mib",
                             "modules_per_step", "device_ms", "busy_pct", "fwd_rel_err"], rows)


# ------------------------------------------------------------------------ training
def train(raw, sub="train", out="train.tsv"):
    rows = []
    for f in sorted(glob.glob(os.path.join(raw, sub, "train_*.json"))):
        d = load(f)
        if not d or "losses" not in d:
            continue
        name = os.path.basename(f)[len("train_"):-5]
        fw = "jax" if name.startswith("jax") else "torch"
        mode = "jit" if fw == "jax" else name.split("_")[1]
        variant = re.sub(r"^(jax|torch_[a-z]+)_seed\d+_?", "", name)
        l = d["losses"]
        t = d.get("trace_stats") or {}
        rows.append([label(fw, mode), d["cfg"].get("dtype", "?"), d["cfg"].get("data_seed", "?"), variant or "-",
                     round(d["step_ms"], 2), round(d["first_step_ms"] / 1e3, 1), round(d["dispatch_ms_per_step"], 2),
                     round(d["tflops"], 1), round(100 * d["mfu"], 1), round(d["val_loss"], 4), round(st.mean(l[-100:]), 4),
                     round(l[0], 4), tr(t, "modules_per_step", 1), tr(t, "device_ms_per_step"), tr(t, "busy_pct", 1)])
    rows.sort(key=lambda r: (r[1], r[3], r[0], r[2]))
    return write(out, ["framework", "dtype", "data_seed", "variant", "step_ms", "first_step_s", "host_ms_per_step",
                               "tflops", "mfu_pct", "val_loss", "loss_last100", "loss_step0", "modules_per_step",
                               "device_ms", "busy_pct"], rows)


def losses(raw):
    """Loss curves for the plots: results/train_losses.json {run: [loss per step]}."""
    out = {}
    for f in sorted(glob.glob(os.path.join(raw, "train", "train_*.json"))):
        d = load(f)
        if d and "losses" in d:
            out[os.path.basename(f)[len("train_"):-5]] = [round(x, 4) for x in d["losses"]]
    if out:
        json.dump(out, open(os.path.join(RES, "train_losses.json"), "w"))


# ------------------------------------------------------------------------ allow_excess_precision
def excess(raw):
    """Default vs flipped XLA allow_excess_precision (torch: off -> on; JAX: on -> off)."""
    b, e = os.path.join(raw, "bench"), os.path.join(raw, "excess")
    rows = []
    def add(lab, flip, d0, d1, name, getc, getf, getb):
        for which, d in [("default", d0), (flip, d1)]:
            c, f, k = (load(os.path.join(d, f"{name}_{x}.json")) or {} for x in ("chain", "fusion", "block"))
            if not c:
                continue
            cl = c.get("tensor/large", {})
            rows.append([lab, which, tr(cl, getc[0]), tr(cl.get(getc[1]), "device_ms_per_step"),
                         tr(f, getf[0]), tr(f.get(getf[1]), "device_ms_per_step"),
                         tr(k, "step_ms_pipe"), tr(k.get("trace"), "device_ms_per_step")])
    add("JAX jit", "excess off", b, os.path.join(e, "jax_off"), "jax", ("jit_ms_pipe", "trace_jit"),
        ("jit_ms_pipe", "trace_jit"), None)
    for m in ["strict", "fuse", "compile"]:
        add(label("torch", m), "excess on", b, os.path.join(e, "torch_on"), f"torch_{m}", ("ms_pipe", "trace"),
            ("ms_pipe", "trace"), None)
    return write("excess_precision.tsv", ["framework", "allow_excess_precision", "chain_tensor_large_ms_pipe",
                                          "chain_device_ms", "mlp_fwd_ms_pipe", "mlp_fwd_device_ms",
                                          "block_step_ms_pipe", "block_device_ms"], rows)


# ------------------------------------------------------------------------ parity and probes
def parity(raw):
    d = load(os.path.join(raw, "parity", "parity_summary.json")) or {}
    rows = []
    for m, r in d.items():
        if not isinstance(r, dict) or m.startswith("_"):
            continue
        g, a, ta = r.get("grad") or {}, r.get("adamw") or {}, r.get("tpu_adamw") or {}
        rows.append([label("torch", m), f"{r['loss_abs_diff']:.2e}", f"{g.get('rel_max', float('nan')):.2e}",
                     f"{g.get('rel_median', float('nan')):.2e}", g.get("worst_param", ""),
                     f"{a.get('rel_max', float('nan')):.2e}", f"{ta['rel_max']:.2e}" if ta else ""])
    return write("parity.tsv", ["framework_vs_jax", "loss_abs_diff", "grad_rel_max", "grad_rel_median", "worst_grad_param",
                                "torch_adamw_rel_max", "tpu_adamw_rel_max"], rows)


def probes(raw):
    rows = []
    seen = set()
    # probe/ from run_all.sh, then the extra cases run_investigate.sh added (investigate/probe/)
    for f in sorted(glob.glob(os.path.join(raw, "probe", "probe_fanout_detect*.json"))) + \
             sorted(glob.glob(os.path.join(raw, "investigate", "probe", "probe_fanout_detect*.json"))):
        d = load(f) or {}
        det = os.path.basename(f)[len("probe_fanout_detect"):-5]
        for case, r in d.items():
            if case.startswith("_") or (case, det) in seen:
                continue
            seen.add((case, det))
            rows.append([case, det, r["modules"], round(r["ms"], 3), " | ".join(r["sequence"])])
    for f in sorted(glob.glob(os.path.join(raw, "probe", "probe_detect*.json"))):
        d = load(f) or {}
        det = os.path.basename(f)[len("probe_detect"):-5]
        for case, r in d.items():
            if "modules" in r:
                rows.append([f"block_{case.rsplit('_detect', 1)[0]}", det, r["modules"], round(r["ms"], 3),
                             " | ".join(s["module"].replace("tt_jit_", "") for s in r["module_sequence"])])
    return write("fuse_probe.tsv", ["case", "repeated_op_heuristic", "modules_per_call", "ms", "module_sequence"], rows)


# ------------------------------------------------------------------------ provenance
def env(raw):
    """results/env.tsv: for every raw JSON, the git SHA, time and non-default env vars it ran with."""
    rows = []
    for f in sorted(glob.glob(os.path.join(raw, "**", "*.json"), recursive=True)):
        d = load(f)
        m = d.get("_meta") if isinstance(d, dict) else None
        if not m and isinstance(d, dict) and isinstance(d.get("cfg"), dict):
            m = d.get("_meta")
        if not m:
            continue
        e = m.get("env", {})
        keep = {k: v for k, v in e.items() if k not in ("RUN_TAG", "TORCHINDUCTOR_CACHE_DIR")}
        v = m.get("versions") or {}
        h = m.get("host") or {}
        rows.append([os.path.relpath(f, raw), m.get("git_sha", ""), m.get("time", ""), m.get("python", ""),
                     " ".join(f"{k}={x}" for k, x in v.items() if x),
                     f"{h.get('cpu', '')} x{h.get('cores', '')}" if h else "",
                     " ".join(f"{k}={v}" for k, v in sorted(keep.items()))])
    # a partial run keeps the rows of the stages it didn't run (their tables were kept too)
    path = os.path.join(RES, "env.tsv")
    if os.path.exists(path):
        mine = {r[0].split("/", 1)[0] for r in rows}
        old = list(csv.reader(open(path), delimiter="\t"))[1:]
        rows += [r for r in old if r and r[0].split("/", 1)[0] not in mine]
        rows.sort(key=lambda r: r[0])
    return write("env.tsv", ["file", "git_sha", "time", "python", "versions", "host", "env"], rows)


# ------------------------------------------------------------------------ docs/results.md
def md_table(path, cols=None, where=None, fmt=None):
    rows = list(csv.reader(open(os.path.join(RES, path)), delimiter="\t"))
    head, body = rows[0], rows[1:]
    if where:
        body = [r for r in body if where(dict(zip(head, r)))]
    idx = [head.index(c) for c in cols] if cols else list(range(len(head)))
    lines = ["| " + " | ".join(head[i] for i in idx) + " |", "|" + "---|" * len(idx)]
    lines += ["| " + " | ".join(r[i] for i in idx) + " |" for r in body]
    return "\n".join(lines)


TABLES = {
    "chain": lambda: md_table("chain.tsv"),
    "matmul": lambda: md_table("matmul.tsv"),
    "precision": lambda: md_table("precision.tsv"),
    "fusion": lambda: md_table("fusion.tsv"),
    "layout": lambda: md_table("layout.tsv"),
    "recompile": lambda: md_table("recompile.tsv"),
    "block": lambda: md_table("block.tsv"),
    "sync": lambda: md_table("sync.tsv"),
    "fuse_probe": lambda: md_table("fuse_probe.tsv"),
    "mlp_train": lambda: md_table("mlp.tsv", ["framework", "tokens", "ms", "ms_pipe", "host_ms", "tflops", "pct_of_roofline",
                                              "modules_per_step", "device_ms", "busy_pct", "peak_mib"],
                                  where=lambda r: r["workload"] == "train"),
    "mlp_fwd": lambda: md_table("mlp.tsv", ["framework", "tokens", "ms", "ms_pipe", "host_ms", "tflops", "pct_of_roofline",
                                            "modules_per_step", "device_ms", "busy_pct", "peak_mib", "fwd_rel_err"],
                                where=lambda r: r["workload"] == "fwd"),
    "train": lambda: md_table("train.tsv"),
    "train_scale": lambda: md_table("train_scale.tsv"),
    "mlp_relu": lambda: md_table("mlp_relu.tsv", ["framework", "tokens", "ms", "ms_pipe", "modules_per_step", "device_ms"],
                                 where=lambda r: r["workload"] == "train"),
    "parity": lambda: md_table("parity.tsv"),
    "excess": lambda: md_table("excess_precision.tsv"),
}


def refresh_docs():
    p = os.path.join(ROOT, "docs", "results.md")
    if not os.path.exists(p):
        return
    s = open(p).read()
    for name, fn in TABLES.items():
        try:
            table = fn()
        except Exception as e:
            table = f"(table unavailable: {e!r})"
        s = re.sub(rf"(<!-- AUTO:{name} -->).*?(<!-- /AUTO:{name} -->)",
                   lambda m: m.group(1) + "\n" + table + "\n" + m.group(2), s, flags=re.S)
    open(p, "w").write(s)


if __name__ == "__main__":
    raw = sys.argv[1] if len(sys.argv) > 1 else ""
    if not any(os.path.isdir(os.path.join(raw, d)) for d in ("bench", "train", "mlp")):
        sys.exit(f"{raw!r} is not a run directory (no bench/, train/ or mlp/ in it): "
                 "pass results/raw/<run>")
    micro(raw); mlp(raw); train(raw); train(raw, "train_scale", "train_scale.tsv"); mlp(raw, "mlp_relu", "mlp_relu.tsv"); losses(raw); parity(raw); probes(raw); excess(raw); env(raw)
    refresh_docs()
    print("wrote", ", ".join(WROTE))
