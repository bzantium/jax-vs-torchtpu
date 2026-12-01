"""Figures for the README and the blog post, from results/*.tsv and results/train_losses.json.

  python analysis/plots.py                    # light set: docs/figures/<name>.png
  PLOTS_THEME=brand_dark PLOTS_SUFFIX=-dark python analysis/plots.py   # dark set
  (scripts/figures.sh runs both)

Color roles (validated with the dataviz palette checker, light and dark): JAX jit = slot 1 (the
story series), torch SingleTraceTrainer = slot 2, torch.compile = slot 3; strict and fuse are
neutral gray "baselines" and always carry a direct label, since gray is under 3:1 on the light
surface. At most three hues per figure.
"""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
import plot_style as S  # noqa: E402

RES = os.path.join(S.ROOT, "results")


def rows(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


COLOR = {"JAX jit": S.BLUE, "torch trainer": S.ORANGE, "torch.compile": S.AQUA,
         "torch fuse": S.GRAY, "torch strict": S.GRAY}
NAME = {"JAX jit": "JAX jit", "torch trainer": "TorchTPU SingleTraceTrainer", "torch.compile": "torch.compile",
        "torch fuse": "TorchTPU DeferAndFuse", "torch strict": "TorchTPU strict eager"}


# ---------------------------------------------------------------- 1. programs per step vs step time
def fig_programs(tokens=16384):
    """MLP train step at one size: horizontal bars of pipelined step time, labeled with the number
    of XLA programs per step. One measure, one axis; color only marks the two one-program modes."""
    r = [x for x in rows("mlp.tsv") if x["workload"] == "train" and int(x["tokens"]) == tokens and x["framework"] in NAME]
    r.sort(key=lambda x: num(x["ms_pipe"]) or 1e9)
    fig, ax = plt.subplots(figsize=(8, 3.9))
    fig.subplots_adjust(left=0.30, right=0.86, top=0.74, bottom=0.16)
    S.header(fig, "One program per step is what wins",
             f"MLP train step (fwd + bwd + SGD), bf16, {tokens:,} tokens, v5e-1. ms per step, calls queued back to back.")
    ys = list(range(len(r)))[::-1]
    vmax = max(num(x["ms_pipe"]) for x in r)
    ax.set_xlim(0, vmax * 1.12)
    ax.set_ylim(-0.6, len(r) - 0.4)
    for y, x in zip(ys, r):
        v = num(x["ms_pipe"])
        c = S.BLUE if x["framework"] == "JAX jit" else (S.ORANGE if x["framework"] == "torch trainer" else S.GRAY)
        ax.barh(y, v, height=0.56, color=c, zorder=3)
        mods = num(x["modules_per_step"])
        ax.annotate(f"{v:.2f} ms  ·  {mods:.0f} program{'s' if mods != 1 else ''}", (v, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=S.INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([NAME[x["framework"]] for x in r])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(S.AXIS)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.grid(axis="x", color=S.GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("ms per step (lower is better)", color=S.INK2)
    S.footer(fig, "Programs per step: XLA modules on the device timeline of a profile. Source: results/mlp.tsv")
    S.save(fig, "programs_per_step")


# ---------------------------------------------------------------- 2. MLP sweep
def fig_mlp_sweep():
    """Achieved TFLOP/s of the MLP train step over token counts (pipelined), three modes."""
    r = [x for x in rows("mlp.tsv") if x["workload"] == "train"]
    show = ["JAX jit", "torch trainer", "torch strict"]
    toks = sorted({int(x["tokens"]) for x in r})
    fig, ax = plt.subplots(figsize=(8, 4.3))
    fig.subplots_adjust(left=0.09, right=0.80, top=0.76, bottom=0.15)
    S.header(fig, "Small steps are host-bound, large steps compiler-bound",
             "MLP train step, bf16, v5e-1: achieved TFLOP/s by tokens per step (calls queued back to back). Peak 197.")
    for fw in show:
        ys = []
        for n in toks:
            m = [x for x in r if x["framework"] == fw and int(x["tokens"]) == n]
            ys.append(num(m[0]["tflops_pipe"]) if m else None)
        S.line(ax, ys, COLOR[fw], NAME[fw], end_label=f"{NAME[fw]}  {ys[-1]:.0f}" if ys and ys[-1] else None)
    ax.set_xticks(range(len(toks)))
    ax.set_xticklabels([f"{n:,}" for n in toks])
    ax.set_xlim(-0.3, len(toks) - 0.7)
    ax.set_ylim(0, 200)
    S.style_axes(ax, "TFLOP/s")
    ax.set_xlabel("tokens per step", color=S.INK2)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    S.footer(fig, "torch.compile and DeferAndFuse are in results/mlp.tsv; they fall between trainer and strict. Source: results/mlp.tsv")
    S.save(fig, "mlp_sweep")


# ---------------------------------------------------------------- 3. GPT loss curves
def smooth(xs, w=25):
    out, acc = [], 0.0
    for i, x in enumerate(xs):
        acc += x
        if i >= w:
            acc -= xs[i - w]
        out.append(acc / min(i + 1, w))
    return out


def fig_loss():
    """bf16 GPT training, JAX jit vs torch SingleTraceTrainer, three batch orders each."""
    L = json.load(open(os.path.join(RES, "train_losses.json")))
    fig, ax = plt.subplots(figsize=(8, 4.3))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.76, bottom=0.15)
    S.header(fig, "Same model, same data: the curves overlap",
             "Char-level GPT, bf16, 1000 steps on v5e-1. Training loss (25-step mean), three batch orders per framework.")
    for fw, key, c in [("JAX jit", "jax_seed", S.BLUE), ("TorchTPU SingleTraceTrainer", "torch_trainer_seed", S.ORANGE)]:
        first = True
        for name, ls in sorted(L.items()):
            if name.startswith(key) and name[len(key):].isdigit():
                ax.plot(range(len(ls)), smooth(ls), color=c, lw=2 if first else 1.3, alpha=1 if first else 0.55,
                        label=fw if first else None, zorder=3)
                first = False
    ax.set_ylim(1.2, 3.6)
    S.style_axes(ax, "training loss")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}"))
    ax.set_xlabel("step", color=S.INK2)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    S.footer(fig, "Thicker line: batch order 1; thinner: orders 11 and 12. Source: results/train_losses.json, results/train.tsv")
    S.save(fig, "loss_curves")


if __name__ == "__main__":
    fig_programs()
    fig_mlp_sweep()
    fig_loss()
