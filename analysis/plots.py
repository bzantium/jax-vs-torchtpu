"""Figures for the README and the blog post, drawn with plotkit (github.com/bzantium/plotkit).

  uv run python analysis/plots.py      # docs/figures/<name>.png and <name>-dark.png

Inputs: results/mlp.tsv, results/train_losses.json, results/timeline_block.json (made by
analysis/timeline.py from the E6 profiles). Color roles are fixed across figures: JAX jit = indigo
(the story), TorchTPU SingleTraceTrainer = orange; other TorchTPU modes are the gray baseline role
and are always direct-labeled.
"""
import csv
import json
import os

import numpy as np
import plotkit as pk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "docs", "figures")
NAME = {"JAX jit": "JAX jit", "torch trainer": "TorchTPU SingleTraceTrainer", "torch.compile": "torch.compile",
        "torch fuse": "TorchTPU DeferAndFuse", "torch strict": "TorchTPU strict eager", "JAX eager": "JAX eager"}


def rows(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def role(fw, t):
    return {"JAX jit": t.blue, "torch trainer": t.orange}.get(fw, t.gray)


# ---------------------------------------------------------------- 1. programs per step
def programs_per_step(tokens=16384):
    t = pk.current()
    r = [x for x in rows("mlp.tsv") if x["workload"] == "train" and int(x["tokens"]) == tokens
         and x["framework"] in NAME and x["framework"] != "JAX eager"]
    r = [x for x in r if num(x["ms_pipe"]) is not None and num(x["modules_per_step"]) is not None]
    r.sort(key=lambda x: num(x["ms_pipe"]))
    fig, ax = pk.figure(
        (8, 3.6), title="One program per step is what wins",
        subtitle=f"MLP train step (fwd + bwd + SGD), bf16, {tokens:,} tokens on one TPU v5e chip. ms per step, calls queued",
        note="Programs: XLA modules per step on the device timeline of a profile. Source: results/mlp.tsv",
        left=2.5, right=0.3, bottom=0.15,
    )  # fmt: skip
    n = len(r)
    vmax = max(num(x["ms_pipe"]) for x in r)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, vmax * 1.45)
    pk.bare_axes(ax)
    ax.set_xticks([])
    ax.set_yticks(range(n), [NAME[x["framework"]] for x in r], color=t.ink, fontsize=9.5)
    h = pk.bar_width(ax, 22, "y")
    for i, x in enumerate(r):
        v, mods = num(x["ms_pipe"]), num(x["modules_per_step"])
        pk.bar(ax, i, v, h, role(x["framework"], t), horizontal=True)
        pk.value_label(ax, f"{v:.2f} ms, {mods:.0f} program{'s' if mods != 1 else ''}", (v, i), 8, 0,
                       ha="left", va="center", size=9.5)  # fmt: skip
    return fig


# ---------------------------------------------------------------- 2. MLP sweep
def mlp_sweep():
    t = pk.current()
    r = [x for x in rows("mlp.tsv") if x["workload"] == "train"]
    toks = sorted({int(x["tokens"]) for x in r})
    show = ["JAX jit", "torch trainer", "torch strict"]
    fig, ax = pk.figure(
        (8, 4.4), title="Small steps are host-bound; big steps show the compiler",
        subtitle="MLP train step, bf16, one TPU v5e chip: TFLOP/s by tokens per step, calls queued. Peak 197",
        note="torch.compile and DeferAndFuse fall between trainer and strict eager (results/mlp.tsv).",
        right=1.9,
    )  # fmt: skip
    pk.style_axes(ax, "TFLOP/s")
    pk.category_axis(ax, [f"{n:,}" for n in toks], "tokens per step")
    ax.set_ylim(0, 200)
    for fw in show:
        ys = []
        for n in toks:
            m = [x for x in r if x["framework"] == fw and int(x["tokens"]) == n]
            ys.append(num(m[0]["tflops_pipe"]) if m else None)
        last = next((y for y in reversed(ys) if y is not None), None)
        pk.line(ax, range(len(toks)), ys, role(fw, t), NAME[fw], f"{NAME[fw]}  {last:.0f}" if last else None)
    pk.legend(ax, [(NAME[f], role(f, t)) for f in show], kind="line", loc="lower right")
    return fig


# ---------------------------------------------------------------- 3. GPT loss band
def smooth(xs, w=25):
    c = np.cumsum(np.insert(np.asarray(xs, float), 0, 0.0))
    out = np.empty(len(xs))
    for i in range(len(xs)):
        lo = max(0, i + 1 - w)
        out[i] = (c[i + 1] - c[lo]) / (i + 1 - lo)
    return out


def loss_curves():
    t = pk.current()
    L = json.load(open(os.path.join(RES, "train_losses.json")))
    groups = [("JAX jit", "jax_seed", t.blue), ("TorchTPU SingleTraceTrainer", "torch_trainer_seed", t.orange)]
    fig, ax = pk.figure(
        (8, 4.4), title="Same model, same data: the curves overlap",
        subtitle="Char-level GPT, bf16, one TPU v5e chip. Loss (25-step mean): mean and range of 3 batch orders",
        note="Source: results/train_losses.json, results/train.tsv", right=0.8,
    )  # fmt: skip
    pk.style_axes(ax, "Training loss", "Step", yfmt="{:.1f}", xfmt="{:,.0f}")
    entries, ends = [], []
    for lab, key, c in groups:
        runs = [smooth(v) for k, v in sorted(L.items()) if k.startswith(key) and k[len(key):].isdigit()]
        if not runs:
            continue
        r = np.array(runs)
        x = np.arange(r.shape[1])
        pk.band(ax, x, r.min(0), r.max(0), c)
        pk.line(ax, x, r.mean(0), c, lab, markers=False)
        ends.append((r.mean(0)[-1], x[-1]))
        entries.append((f"{lab} ({len(runs)} runs)", c))
    # end values, nudged apart when they are close (text in ink; the legend carries identity)
    ends.sort()
    for j, (v, xe) in enumerate(ends):
        dy = 0 if len(ends) == 1 else (-7 if j == 0 else 7)
        pk.value_label(ax, f"{v:.2f}", (xe, v), 10, dy, ha="left", va="center", size=9.5)
    ax.set_xlim(0, 1000)
    ax.set_ylim(1.2, 3.6)
    pk.legend(ax, entries, kind="line", loc="upper right")
    return fig


# ---------------------------------------------------------------- 4. trace timeline
def timeline():
    t = pk.current()
    path = os.path.join(RES, "timeline_block.json")
    if not os.path.exists(path):
        return None
    T = json.load(open(path))
    order = [k for k in ["JAX jit", "torch.compile", "torch fuse", "torch strict"] if k in T]
    xmax = max(T[k]["programs"][-1][1] for k in order)
    fig, ax = pk.figure(
        (9, 3.9), title="What one train step launches on the TPU",
        subtitle="Transformer block train step (B=8, S=512, d=1024, bf16) on one TPU v5e chip: XLA programs over two steps",
        note="From torch.profiler / jax.profiler traces, one sync per step (gap between steps = host sync). Source: results/timeline_block.json",
        left=1.9, right=1.25, top=1.3, bottom=0.6,
    )  # fmt: skip
    n = len(order)
    ax.set_ylim(n - 0.45, -0.6)
    ax.set_xlim(0, xmax * 1.01)
    pk.style_axes(ax, None, "Time (ms)", grid=None, yfmt=None)
    ax.set_yticks(range(n), [NAME[k] for k in order])
    ax.tick_params(axis="y", labelfontfamily=pk.SANS, labelcolor=t.ink, labelsize=9.5, pad=10)
    for i, k in enumerate(order):
        d = T[k]
        c = t.blue if k == "JAX jit" else t.orange
        pk.boundaries(ax, d["step_starts"], [f"step {j + 1}" for j in range(len(d["step_starts"]))],
                      ymin=i - 0.42, ymax=i + 0.3)  # fmt: skip
        for a, b in d["programs"]:
            pk.span(ax, i, a, b, c, thick_px=18)
        ax.annotate(f"{d['programs_per_step']:.0f} / step", (1, i), xycoords=("axes fraction", "data"),
                    xytext=(10, 0), textcoords="offset points", ha="left", va="center",
                    fontsize=9, color=t.ink, fontfamily=pk.MONO)  # fmt: skip
    pk.legend(ax, [("JAX program", t.blue), ("TorchTPU program", t.orange)],
              loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=9)  # fmt: skip
    return fig


ALT = {
    "programs_per_step": "MLP train step at 16,384 tokens: JAX jit and SingleTraceTrainer run one XLA program "
                         "per step and are fastest; DeferAndFuse, torch.compile and strict eager run 12, 5 and "
                         "29 programs and are 1.3 to 2.2 times slower",
    "mlp_sweep": "MLP train throughput by tokens per step: JAX jit reaches 182 TFLOP/s and SingleTraceTrainer "
                 "167, strict eager stays under 90; at 256 tokens every mode is far below peak",
    "loss_curves": "bf16 GPT training loss over 1,000 steps: JAX jit and SingleTraceTrainer curves overlap "
                   "within the spread of three batch orders",
    "timeline_block": "Device timeline of a transformer-block train step: JAX jit launches one XLA program per "
                      "step, torch.compile 5, DeferAndFuse 22 and strict eager 65",
}

if __name__ == "__main__":
    for fn, name in [(programs_per_step, "programs_per_step"), (mlp_sweep, "mlp_sweep"),
                     (loss_curves, "loss_curves"), (timeline, "timeline_block")]:
        if fn is timeline and not os.path.exists(os.path.join(RES, "timeline_block.json")):
            print("skip", name, "(no results/timeline_block.json)")
            continue
        if fn is programs_per_step and not any(
                x["workload"] == "train" and x["tokens"] == "16384" and num(x["modules_per_step"]) is not None
                for x in rows("mlp.tsv")):  # fmt: skip
            print("skip", name, "(no MLP train rows with a trace at 16,384 tokens)")
            continue
        for p in pk.render_both(fn, name, OUT, alt=ALT[name]):
            print("wrote", p)
