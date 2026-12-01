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
    x, w, h, step = 92, 58, 12.5, 16.5
    top = 45 + (3 * step + h) / 2 - h          # the stack of four cards centered on the canvas
    for i, (label, n, color) in enumerate(rows):
        y = top - i * step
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


# ---------------------------------------------------------------- more varied candidates
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402


def _surface(ax, bg):
    ax.add_patch(Rectangle((0, 0), 160, 90, facecolor=bg, edgecolor="none", zorder=0))


def _blank():
    fig = pk.new_figure((8, 4.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    return fig, ax


def cover_c():
    """Shatter: one continuous program breaking into many fragments, on a diagonal."""
    t = pk.current()
    fig, ax = _blank()
    yy, xx = np.mgrid[0:90:300j, 0:160:540j]
    glow = np.exp(-(((xx - 70) / 60) ** 2 + ((yy - 34) / 26) ** 2))
    base, tint = np.array([0x0b, 0x0c, 0x13]) / 255, np.array([0x24, 0x26, 0x55]) / 255
    ax.imshow(base + (tint - base) * glow[..., None], extent=(0, 160, 0, 90), origin="lower", zorder=0)
    ax.text(10, 74, "Same Math, Different Programs", fontsize=22, weight="bold", color="#f2f2f6",
            fontfamily=pk.SANS, va="center")
    ax.text(10, 66, "JAX and TorchTPU on one TPU v5e chip", fontsize=10, color="#a9abbd",
            fontfamily=pk.MONO, va="center")
    # the beam: one program, slightly rising
    ang = 9
    tr = Affine2D().rotate_deg_around(10, 30, ang) + ax.transData
    ax.add_patch(FancyBboxPatch((10, 27.5), 66, 5, boxstyle="round,pad=0,rounding_size=2.5",
                                facecolor=t.blue, edgecolor="none", transform=tr, zorder=3))
    ax.add_patch(FancyBboxPatch((10, 25.5), 66, 9, boxstyle="round,pad=0,rounding_size=4.5",
                                facecolor=t.blue, alpha=0.18, edgecolor="none", transform=tr, zorder=2))
    # fragments flying off the end, smaller and more scattered the further they go
    rng = np.random.default_rng(7)
    x0 = 10 + 66 * np.cos(np.radians(ang))
    y0 = 30 + 66 * np.sin(np.radians(ang))
    for _ in range(260):
        d = rng.uniform(0, 1) ** 0.8
        x = x0 + 2 + d * 74
        spread = 2 + d * 26
        y = y0 + d * 10 + rng.normal(0, spread * 0.45)
        w = max(0.35, 4.2 * (1 - d) * rng.uniform(0.4, 1.0))
        h = max(0.35, 2.6 * (1 - d) * rng.uniform(0.5, 1.0))
        a = rng.uniform(-35, 35) * d
        if not (0 < y < 88 and x < 158):
            continue
        rt = Affine2D().rotate_deg_around(x, y, ang + a) + ax.transData
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor=t.orange,
                               alpha=float(np.clip(1.05 - d * 0.8, 0.25, 1)), edgecolor="none",
                               transform=rt, zorder=3))
    return fig


GRAPH = {  # a small train-step-like DAG: x -> h -> (gelu, *2) -> outputs, plus a shared branch
    "nodes": {"x": (0, 3), "h": (1, 3), "a": (2, 4.2), "b": (2, 1.8), "c": (3, 4.2), "d": (3, 1.8),
              "e": (3, 3), "r1": (4, 4.2), "r2": (4, 3), "r3": (4, 1.8)},
    "edges": [("x", "h"), ("h", "a"), ("h", "b"), ("a", "c"), ("b", "d"), ("h", "e"), ("a", "e"),
              ("c", "r1"), ("e", "r2"), ("d", "r3")],
}


def _graph(ax, ox, oy, sx, sy, colors, t, hull=None, cuts=()):
    pos = {k: (ox + x * sx, oy + y * sy) for k, (x, y) in GRAPH["nodes"].items()}
    if hull:
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        ax.add_patch(FancyBboxPatch((min(xs) - 4, min(ys) - 4), max(xs) - min(xs) + 8, max(ys) - min(ys) + 8,
                                    boxstyle="round,pad=0,rounding_size=5", facecolor=hull, alpha=0.14,
                                    edgecolor=hull, linewidth=1.6, zorder=1))
    for a, b in GRAPH["edges"]:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=t.ink2, lw=1.2, alpha=0.7, zorder=2)
        if (a, b) in cuts:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.plot([mx - 1.2, mx + 1.2], [my - 2.2, my + 2.2], color=t.ink, lw=1.6, zorder=4)
    for k, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 2.3, facecolor=colors.get(k, t.blue), edgecolor=t.bg, linewidth=2.2, zorder=3))


def cover_d():
    """The same graph twice: one program around it, or cut at the shared tensors into several."""
    with pk.theme("light"):
        t = pk.current()
        fig, ax = _blank()
        _surface(ax, "#f6f6f9")
        ax.text(80, 79, "Same Math, Different Programs", fontsize=24, weight="bold", color=t.ink,
                fontfamily=pk.SANS, ha="center", va="center")
        ax.text(80, 70.5, "JAX and TorchTPU on one TPU v5e chip", fontsize=10, color=t.ink2,
                fontfamily=pk.MONO, ha="center", va="center")
        _graph(ax, 14, 6, 13, 10.5, {}, t, hull=t.blue)
        ax.text(40, 4.5, "one program", fontsize=9, color=t.ink2, fontfamily=pk.MONO, ha="center")
        parts = {"x": t.gray, "h": t.gray, "a": t.orange, "c": t.orange, "r1": t.orange, "e": t.aqua, "r2": t.aqua,
                 "b": "#c9893f", "d": "#c9893f", "r3": "#c9893f"}
        parts["b"] = parts["d"] = parts["r3"] = t.orange
        parts["a"] = parts["c"] = parts["r1"] = t.aqua
        parts["e"] = parts["r2"] = t.gray
        _graph(ax, 94, 6, 13, 10.5, parts, t, cuts=[("h", "a"), ("h", "b"), ("h", "e"), ("a", "e")])
        ax.text(120, 4.5, "cut where results share a tensor", fontsize=9, color=t.ink2, fontfamily=pk.MONO,
                ha="center")
        ax.text(80, 33, "=", fontsize=30, color=t.ink2, ha="center", va="center", fontfamily=pk.SANS)
    return fig


def cover_e():
    """Typographic: 1 against 438, on two surfaces."""
    t = pk.current()
    fig, ax = _blank()
    ax.add_patch(Rectangle((0, 0), 80, 90, facecolor="#141633", edgecolor="none", zorder=0))
    ax.add_patch(Rectangle((80, 0), 80, 90, facecolor="#0c0d12", edgecolor="none", zorder=0))
    ax.text(40, 30, "1", fontsize=130, weight="bold", color=t.blue, fontfamily=pk.SANS, ha="center",
            va="baseline")
    ax.text(120, 30, "438", fontsize=130, weight="bold", color=t.orange, fontfamily=pk.SANS, ha="center",
            va="baseline")
    ax.text(40, 18, "XLA program per step   jax.jit", fontsize=9, color="#b4b6c8", fontfamily=pk.MONO, ha="center")
    ax.text(120, 18, "XLA programs per step   TorchTPU strict eager", fontsize=9, color="#b4b6c8", fontfamily=pk.MONO,
            ha="center")
    ax.text(8, 82, "Same Math, Different Programs", fontsize=15, weight="bold", color="#f2f2f6",
            fontfamily=pk.SANS, ha="left", va="center")
    return fig


if __name__ == "__main__" and os.environ.get("MORE", "1") == "1":
    for fn, name in [(cover_c, "cover_c"), (cover_d, "cover_d"), (cover_e, "cover_e")]:
        with pk.theme("dark"):
            fig = fn()
            path = pk.save(fig, os.path.join(OUT, f"{name}.png"), dpi=200)
        print("wrote", path)
