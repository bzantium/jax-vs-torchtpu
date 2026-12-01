"""Cover candidates for the post (1600 x 900), in the style of the Gemma 4 MoE post's cover:
dark surface with a soft glow, title on the left, an illustration of the post's one idea on the
right. The idea: the same training step as one program or as many.

  uv run python analysis/cover.py      # docs/figures/cover_a.png, cover_b.png
"""
import os

import numpy as np
import plotkit as pk
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
TITLE = ("Same Math,", "Different Programs")
SUB = "JAX and TorchTPU   |   one TPU v5e chip"


def _base():
    t = pk.current()
    fig = pk.new_figure((8, 4.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    # dark surface with a soft indigo glow behind the illustration
    yy, xx = np.mgrid[0:90:300j, 0:160:540j]
    glow = np.exp(-(((xx - 112) / 48) ** 2 + ((yy - 52) / 34) ** 2))
    base = np.array([0x0e, 0x10, 0x18]) / 255
    tint = np.array([0x2a, 0x2c, 0x5e]) / 255
    img = base + (tint - base) * glow[..., None]
    ax.imshow(img, extent=(0, 160, 0, 90), origin="lower", zorder=0)
    ax.text(10, 47.5, TITLE[0], fontsize=26, weight="bold", color="#f2f2f6", fontfamily=pk.SANS, va="bottom")
    ax.text(10, 40.3, TITLE[1], fontsize=26, weight="bold", color="#f2f2f6", fontfamily=pk.SANS, va="bottom")
    ax.text(10, 32.5, SUB, fontsize=10, color="#a9abbd", fontfamily=pk.MONO, va="center")
    return t, fig, ax


def _card(ax, x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2",
                                facecolor="#181a26", edgecolor="#2b2e42", linewidth=1.2, zorder=2))
    ax.text(x + 2.2, y + 2.4, label, fontsize=7.5, color="#8d90a6", fontfamily=pk.MONO, zorder=3)


def _blocks(ax, x0, x1, y, h, n, color, seed):
    """n programs on one step's track, with small host gaps between them."""
    rng = np.random.default_rng(seed)
    if n == 1:
        ax.add_patch(FancyBboxPatch((x0, y), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    facecolor=color, edgecolor="none", zorder=3))
        return
    widths = rng.uniform(0.4, 1.6, n)
    gap = (x1 - x0) * (0.30 if n > 20 else 0.12) / n
    if n > 200:   # too dense for gaps at this size: draw them as hairlines on a band
        gap = (x1 - x0) * 0.35 / n
    widths *= ((x1 - x0) - gap * (n - 1)) / widths.sum()
    x = x0
    for wd in widths:
        ax.add_patch(FancyBboxPatch((x, y), wd, h, boxstyle=f"round,pad=0,rounding_size={min(0.5, wd / 2)}",
                                    facecolor=color, edgecolor="none", zorder=3))
        x += wd + gap


def cover_a():
    t, fig, ax = _base()
    rows = [("jax.jit   1 program", 1, t.blue), ("torch.compile   5", 5, t.orange),
            ("DeferAndFuse   154", 154, t.orange), ("strict eager   438", 438, t.orange)]
    x, w, h = 92, 58, 12.5
    for i, (label, n, color) in enumerate(rows):
        y = 70 - i * 16.5
        _card(ax, x, y, w, h, label)
        _blocks(ax, x + 3, x + w - 3, y + 5.6, 4.2, n, color, seed=i)
    return fig


def cover_b():
    t, fig, ax = _base()
    _card(ax, 92, 50, 58, 22, "one step, one program")
    _blocks(ax, 96, 146, 58, 8, 1, t.blue, 0)
    _card(ax, 92, 22, 58, 22, "one step, 438 programs")
    _blocks(ax, 96, 146, 30, 8, 438, t.orange, 3)
    return fig


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn, name in [(cover_a, "cover_a"), (cover_b, "cover_b")]:
        with pk.theme("dark"):
            fig = fn()
            path = pk.save(fig, os.path.join(OUT, f"{name}.png"), dpi=200)
        print("wrote", path)
